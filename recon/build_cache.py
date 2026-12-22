#!/usr/bin/env python3
"""Build a local face-crop cache from talkvid frames.lance for reconstruction training.

Pairs are formed at training time (reference and driving = two frames of one clip),
so the cache only stores frames grouped by clip.

Output (in --out):
    train_frames.npy  uint8 (N, S, S, 3)     train_clip_start.npy / train_clip_len.npy
    val_frames.npy    uint8 (M, S, S, 3)     val_clip_start.npy   / val_clip_len.npy
    video_frames.npy  uint8 (V, T, S, S, 3)  consecutive frames of held-out clips
    selection.json    which clips went where     meta.json  counts     DONE  marker
    status.json       progress, read by the UI

Train and val clips come from disjoint YouTube videos (held-out identities).
"""
import argparse, configparser, io, json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp

import numpy as np
from PIL import Image

RCLONE_CONF = os.path.expanduser("~/.config/rclone/rclone.conf")
ROOT = "s3://fullbodydataset/talkvid/lance/"


def storage_options():
    c = configparser.ConfigParser(); c.read(RCLONE_CONF); r = c["r2"]
    return {"aws_access_key_id": r["access_key_id"], "aws_secret_access_key": r["secret_access_key"],
            "aws_endpoint": r["endpoint"], "aws_region": "auto"}


def open_ds(name):
    import lance
    return lance.dataset(ROOT + name, storage_options=storage_options())


def write_status(out, **kw):
    kw["updated_at"] = time.time()
    tmp = os.path.join(out, "status.json.tmp")
    with open(tmp, "w") as f: json.dump(kw, f)
    os.replace(tmp, os.path.join(out, "status.json"))


# ---------------------------------------------------------------- selection
def scan_fragment(args):
    frags, fid = args
    for attempt in range(3):
        try:
            tb = frags[fid].to_table(columns=["clip_id", "frame_index"])
            break
        except Exception as e:  # transient S3 errors
            if attempt == 2:
                print(f"[scan] fragment {fid} failed: {e}", flush=True); return []
            time.sleep(2)
    ids = np.array(tb.column("clip_id").to_pylist()); fi = np.array(tb.column("frame_index").to_pylist())
    out = []
    for cid in dict.fromkeys(ids.tolist()):
        rows = np.nonzero(ids == cid)[0]
        rows = rows[np.argsort(fi[rows])]
        out.append({"clip_id": cid, "fragment": int(fid), "rows": rows.tolist(), "frame_index": fi[rows].tolist()})
    return out


def select(a):
    q = open_ds("quality.lance").to_table().to_pandas()
    cl = open_ds("clip.lance").to_table(columns=["id", "youtube_id"]).to_pandas()
    dover = dict(zip(q.id, q.dover)); yt = dict(zip(cl.id, cl.youtube_id))
    frames = open_ds("frames.lance"); frags = frames.get_fragments()
    rng = random.Random(a.seed)
    order = list(range(len(frags))); rng.shuffle(order)
    order = order[: a.scan_frags]
    write_status(a.out, phase="cache: scanning fragments", done=0, total=len(order))
    cands, done = {}, 0
    with ThreadPoolExecutor(64) as ex:
        for res in ex.map(scan_fragment, [(frags, f) for f in order]):
            done += 1
            for c in res:
                if len(c["rows"]) < a.min_len: continue
                d = dover.get(c["clip_id"])
                if d is None or not np.isfinite(d) or d < a.dover_min: continue
                if c["clip_id"] not in yt: continue
                prev = cands.get(c["clip_id"])
                if prev is None or len(c["rows"]) > len(prev["rows"]):
                    c["youtube_id"] = yt[c["clip_id"]]; c["dover"] = float(d); cands[c["clip_id"]] = c
            if done % 200 == 0:
                write_status(a.out, phase="cache: scanning fragments", done=done, total=len(order))
                print(f"[scan] {done}/{len(order)} fragments, {len(cands)} candidate clips", flush=True)
    by_yt = {}
    for c in cands.values(): by_yt.setdefault(c["youtube_id"], []).append(c)
    yts = sorted(by_yt); rng.shuffle(yts)
    for v in by_yt.values(): rng.shuffle(v)
    # Val: one clip per video, enough spare for failures. Train: the rest, <= cap per video.
    n_val_pool = int(a.n_val * 1.25) + a.n_video
    val_yt, train_yt = yts[:n_val_pool], yts[n_val_pool:]
    val = [by_yt[y][0] for y in val_yt]
    train = [c for y in train_yt for c in by_yt[y][: a.per_video_cap]]
    rng.shuffle(train)
    print(f"[select] candidates={len(cands)} videos={len(yts)} -> val pool {len(val)}, train pool {len(train)}", flush=True)
    if len(train) < a.n_train or len(val) < a.n_val + a.n_video:
        sys.exit(f"FAIL: not enough clips (train {len(train)}/{a.n_train}, val {len(val)}/{a.n_val + a.n_video}); raise --scan-frags")
    return train, val


# ---------------------------------------------------------------- extraction
_FRAGS = None


def _init_worker():
    global _FRAGS
    _FRAGS = open_ds("frames.lance").get_fragments()


def crop_box(lmks, frame_w, frame_h, scale, shift):
    """One square box per clip from the landmarks of all its sampled frames."""
    boxes = []
    for L in lmks:
        if not L.any(): continue
        x0, y0 = L.min(0); x1, y1 = L.max(0)
        if x1 - x0 < 8 or y1 - y0 < 8: continue
        boxes.append((x0, y0, x1, y1))
    if len(boxes) < max(4, len(lmks) // 2): return None
    b = np.median(np.array(boxes, dtype=np.float64), axis=0)
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    side = max(b[2] - b[0], b[3] - b[1]) * scale
    cy -= shift * side
    return cx - side / 2, cy - side / 2, side


def decode_crop(jpeg, box, frame_w, size):
    im = Image.open(io.BytesIO(jpeg))
    x, y, side = box
    # JPEG DCT-domain downscale: keep at least ~1.5x the output resolution in the crop.
    s = 1
    while s < 8 and side / (s * 2) >= size * 1.5: s *= 2
    if s > 1: im.draft("RGB", (im.width // s, im.height // s))
    im = im.convert("RGB")
    k = im.width / frame_w
    c = im.crop((round(x * k), round(y * k), round((x + side) * k), round((y + side) * k)))  # out-of-bounds -> black
    return np.asarray(c.resize((size, size), Image.BICUBIC), dtype=np.uint8)


def extract(job):
    c, n_frames, video_len, a_size, scale, shift = job
    frag = _FRAGS[c["fragment"]]
    rows = np.array(c["rows"])
    sample = np.linspace(0, len(rows) - 1, n_frames).round().astype(int)
    want = rows[sample].tolist()
    vid = []
    if video_len:
        st = (len(rows) - video_len) // 2
        vid = rows[st: st + video_len].tolist()
    take = sorted(set(want) | set(vid))
    for attempt in range(3):
        try:
            tb = frag.take(take, columns=["jpeg", "lmk", "frame_width", "frame_height"]); break
        except Exception as e:
            if attempt == 2: return c["clip_id"], None, None, f"take failed: {e}"
            time.sleep(2)
    pos = {r: i for i, r in enumerate(take)}
    jpegs = tb.column("jpeg").to_pylist(); lm = tb.column("lmk").to_pylist()
    fw = tb.column("frame_width")[0].as_py(); fh = tb.column("frame_height")[0].as_py()
    lmks = [np.frombuffer(lm[pos[r]], dtype=np.int32).reshape(68, 2) for r in want]
    box = crop_box(lmks, fw, fh, scale, shift)
    if box is None: return c["clip_id"], None, None, "too few valid landmarks"
    try:
        fr = np.stack([decode_crop(jpegs[pos[r]], box, fw, a_size) for r in want])
        vf = np.stack([decode_crop(jpegs[pos[r]], box, fw, a_size) for r in vid]) if vid else None
    except Exception as e:
        return c["clip_id"], None, None, f"decode failed: {e}"
    return c["clip_id"], fr, vf, None


def run_split(a, name, pool_clips, n_clips, video_clips=0):
    from numpy.lib.format import open_memmap
    S, F = a.size, a.frames_per_clip
    frames = open_memmap(os.path.join(a.out, f"{name}_frames.npy"), "w+", np.uint8, (n_clips * F, S, S, 3))
    video = open_memmap(os.path.join(a.out, "video_frames.npy"), "w+", np.uint8, (video_clips, a.video_len, S, S, 3)) if video_clips else None
    kept, vid_kept, fails = [], [], []
    jobs = [(c, F, a.video_len if (video_clips and i < video_clips * 2) else 0, S, a.crop_scale, a.crop_shift)
            for i, c in enumerate(pool_clips)]
    by_id = {c["clip_id"]: c for c in pool_clips}
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init_worker) as pool:  # lance is not fork-safe
        for cid, fr, vf, err in pool.imap_unordered(extract, jobs, chunksize=1):
            if err:
                fails.append((cid, err)); print(f"[{name}] skip {cid}: {err}", flush=True); continue
            if vf is not None and len(vid_kept) < video_clips:
                video[len(vid_kept)] = vf; vid_kept.append(cid)
                if len(vid_kept) == video_clips: video.flush()
                continue  # video clips are kept out of the per-frame val set
            if len(kept) < n_clips:
                frames[len(kept) * F:(len(kept) + 1) * F] = fr; kept.append(cid)
            if len(kept) % 100 == 0 or len(kept) == n_clips:
                el = time.time() - t0
                write_status(a.out, phase=f"cache: extracting {name}", done=len(kept), total=n_clips,
                             eta_s=el / max(1, len(kept)) * (n_clips - len(kept)))
                print(f"[{name}] {len(kept)}/{n_clips} clips, {el:.0f}s", flush=True)
            if len(kept) >= n_clips and len(vid_kept) >= video_clips:
                pool.terminate(); break
    frames.flush()
    if len(kept) < n_clips or len(vid_kept) < video_clips:
        sys.exit(f"FAIL: {name}: only {len(kept)}/{n_clips} clips and {len(vid_kept)}/{video_clips} video clips "
                 f"after {len(fails)} failures")
    np.save(os.path.join(a.out, f"{name}_clip_start.npy"), np.arange(n_clips, dtype=np.int64) * F)
    np.save(os.path.join(a.out, f"{name}_clip_len.npy"), np.full(n_clips, F, dtype=np.int64))
    sel = [{k: by_id[c][k] for k in ("clip_id", "youtube_id", "dover", "fragment")} for c in kept]
    vsel = [{k: by_id[c][k] for k in ("clip_id", "youtube_id", "dover", "fragment")} for c in vid_kept]
    return sel, vsel, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-video", type=int, default=8)
    ap.add_argument("--video-len", type=int, default=100)
    ap.add_argument("--frames-per-clip", type=int, default=48)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--dover-min", type=float, default=8.0)
    ap.add_argument("--min-len", type=int, default=150)
    ap.add_argument("--per-video-cap", type=int, default=2)
    ap.add_argument("--scan-frags", type=int, default=4000)
    ap.add_argument("--crop-scale", type=float, default=1.8)
    ap.add_argument("--crop-shift", type=float, default=0.08)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "DONE")):
        print("cache already complete:", a.out); return
    t0 = time.time()
    train, val = select(a)
    vsel_val, vsel_vid, vfails = run_split(a, "val", val, a.n_val, video_clips=a.n_video)
    tsel, _, tfails = run_split(a, "train", train, a.n_train)
    ids_t = {c["youtube_id"] for c in tsel}; ids_v = {c["youtube_id"] for c in vsel_val + vsel_vid}
    assert not ids_t & ids_v, "train/val YouTube overlap"
    meta = {"n_train_clips": a.n_train, "n_val_clips": a.n_val, "n_video_clips": a.n_video,
            "frames_per_clip": a.frames_per_clip, "video_len": a.video_len, "size": a.size,
            "n_train_frames": a.n_train * a.frames_per_clip, "n_val_frames": a.n_val * a.frames_per_clip,
            "args": vars(a), "failures": len(vfails) + len(tfails), "build_seconds": time.time() - t0}
    json.dump({"train": tsel, "val": vsel_val, "video": vsel_vid, "failures": vfails + tfails},
              open(os.path.join(a.out, "selection.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    open(os.path.join(a.out, "DONE"), "w").write("ok\n")
    write_status(a.out, phase="cache: done", done=a.n_train, total=a.n_train)
    print(f"[done] {json.dumps({k: v for k, v in meta.items() if k != 'args'})}", flush=True)


if __name__ == "__main__":
    main()
