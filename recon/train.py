#!/usr/bin/env python3
"""Self-reenactment reconstruction training for model/encoder.py:MotionTransfer.

reference (source) and driving are two frames of the same clip; the model must
reproduce the driving frame. Loss: L1 + LPIPS-VGG.

Run dir layout (read by ui.py):
    config.json  status.json  metrics.jsonl  quick.jsonl  milestones.jsonl
    quick/step_XXXXXXX.jpg                  fixed 16 held-out pairs every --quick-every steps
    milestones/epoch_XX/{metrics.json, gallery.jpg, cross_id.jpg, videos/*.mp4}
    ckpt/last.pt (resume), ckpt/epoch_XX.pt (weights at milestones)
"""
import argparse, json, math, os, subprocess, sys, time, traceback

os.environ.setdefault("CHECK_TYPES", "0")  # blocks' runtime type checks: no speed effect measured, off for training
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from encoder import MotionTransfer

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ------------------------------------------------------------------ io helpers
def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(obj, f)
    os.replace(tmp, path)


def append_jsonl(path, obj):
    with open(path, "a") as f: f.write(json.dumps(obj) + "\n")


def save_jpg(path, arr):
    tmp = path + ".tmp.jpg"
    Image.fromarray(arr).save(tmp, quality=90)
    os.replace(tmp, path)


def to_u8(x):  # (B,3,H,W) float [0,1] -> (B,H,W,3) uint8
    return (x.clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def err_u8(out, tgt):
    e = ((out - tgt).abs().mean(1, keepdim=True) * 4).clamp(0, 1).repeat(1, 3, 1, 1)
    return to_u8(e)


def tile(rows, tile_px=None):
    """rows: list of lists of (H,W,3) uint8 -> one image."""
    img = np.concatenate([np.concatenate(r, 1) for r in rows], 0)
    if tile_px:
        h = len(rows) * tile_px; w = len(rows[0]) * tile_px
        img = np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))
    return img


# ------------------------------------------------------------------ metrics
def _gauss(dev, size=11, sigma=1.5):
    g = torch.arange(size, dtype=torch.float32, device=dev) - size // 2
    g = torch.exp(-g ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, size, size).contiguous()


def ssim(x, y, win):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.conv2d(x, win, groups=3); mu_y = F.conv2d(y, win, groups=3)
    sxx = F.conv2d(x * x, win, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, win, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, win, groups=3) - mu_x * mu_y
    m = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))
    return m.flatten(1).mean(1)


def psnr(x, y):
    return -10 * torch.log10(((x - y) ** 2).flatten(1).mean(1).clamp_min(1e-10))


# ------------------------------------------------------------------ trainer
class Trainer:
    def __init__(self, a):
        self.a = a; self.dev = "cuda"
        self.run = a.run_dir
        for d in ("quick", "milestones", "ckpt"): os.makedirs(os.path.join(self.run, d), exist_ok=True)
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.manual_seed(a.seed); np.random.seed(a.seed)
        self.t_start = time.time()
        self.status(phase="loading cache to GPU")
        self.meta = json.load(open(os.path.join(a.cache, "meta.json")))
        self.train = self.load_frames("train_frames.npy")
        self.val = self.load_frames("val_frames.npy")
        self.video = torch.from_numpy(np.load(os.path.join(a.cache, "video_frames.npy")))  # CPU, small
        self.t_start_, self.t_len = [torch.from_numpy(np.load(os.path.join(a.cache, f"train_clip_{k}.npy"))).to(self.dev) for k in ("start", "len")]
        self.v_start, self.v_len = [torch.from_numpy(np.load(os.path.join(a.cache, f"val_clip_{k}.npy"))).to(self.dev) for k in ("start", "len")]
        self.t_clip = torch.repeat_interleave(torch.arange(len(self.t_len), device=self.dev), self.t_len)
        self.v_clip = torch.repeat_interleave(torch.arange(len(self.v_len), device=self.dev), self.v_len)
        self.mean, self.std = MEAN.to(self.dev), STD.to(self.dev)
        self.win = _gauss(self.dev)

        self.status(phase="building model")
        self.model = MotionTransfer().to(self.dev)
        import lpips
        self.lpips = lpips.LPIPS(net="vgg", verbose=False).to(self.dev).eval().requires_grad_(False)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=a.lr, betas=(0.9, 0.99), weight_decay=a.wd)
        self.steps_per_epoch = len(self.train) // a.bs
        self.total_steps = self.steps_per_epoch * a.epochs
        warm = a.warmup
        def lr_lambda(s):
            if s < warm: return (s + 1) / warm
            p = (s - warm) / max(1, self.total_steps - warm)
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda)
        self.step, self.epoch, self.step_in_epoch = 0, 0, 0
        self.fixed_eval_sets()
        self.resume()
        self.sync_proc = None
        cfg = {"args": vars(a), "cache_meta": self.meta, "steps_per_epoch": self.steps_per_epoch,
               "total_steps": self.total_steps, "params_total": sum(p.numel() for p in self.model.parameters()),
               "params_trainable": sum(p.numel() for p in self.params), "git": self.git_info(),
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
        atomic_json(os.path.join(self.run, "config.json"), cfg)

    def git_info(self):
        root = os.path.join(HERE, "..")
        def g(*c):
            try: return subprocess.check_output(["git", "-C", root, *c], text=True).strip()
            except Exception as e: return f"? {e}"
        return {"repo": g("rev-parse", "HEAD"), "blocks": g("-C", "model/blocks", "rev-parse", "HEAD"),
                "dirty": g("status", "--short", "--ignore-submodules=none")}

    def load_frames(self, name):
        arr = np.load(os.path.join(self.a.cache, name), mmap_mode="r")
        out = torch.empty(arr.shape, dtype=torch.uint8, device=self.dev)
        for i in range(0, len(arr), 8192):
            out[i:i + 8192] = torch.from_numpy(np.ascontiguousarray(arr[i:i + 8192])).to(self.dev, non_blocking=False)
        return out

    def status(self, **kw):
        s = getattr(self, "_status", {}); s.update(kw); s["updated_at"] = time.time()
        s.setdefault("started_at", self.t_start); self._status = s
        atomic_json(os.path.join(self.a.run_dir, "status.json"), s)

    # ---------------- fixed held-out pairs (same every evaluation)
    def fixed_eval_sets(self):
        g = torch.Generator(device="cpu").manual_seed(1234)
        n_v = len(self.v_len); F_ = int(self.v_len[0])
        # every val frame paired with a fixed, different frame of its clip
        idx = torch.arange(len(self.val))
        clip = self.v_clip.cpu(); st = self.v_start.cpu()[clip]; ln = self.v_len.cpu()[clip]
        off = (idx - st + torch.randint(1, 1 << 30, (len(idx),), generator=g) % (ln - 1) + 1) % ln
        self.val_drv, self.val_ref = idx, st + off
        def pairs(n, salt):
            cl = (torch.arange(n) * 7 + salt) % n_v
            d = self.v_start.cpu()[cl] + (torch.arange(n) * 5 + salt) % F_
            return self.val_ref[d], d
        self.q_ref, self.q_drv = pairs(16, 0)
        self.g_ref, self.g_drv = pairs(64, 3)
        cl = torch.arange(16) % n_v
        self.x_ref = self.v_start.cpu()[cl[:8]]                 # 8 identities as reference
        self.x_drv = self.v_start.cpu()[cl[8:]] + F_ // 2       # 8 other identities as driving

    # ---------------- checkpointing
    def trainable_state(self):
        return {k: v for k, v in self.model.state_dict().items() if not k.startswith("encoder.backbone.")}

    def save_ckpt(self, path, full):
        obj = {"model": self.trainable_state(), "step": self.step, "epoch": self.epoch}
        if full:
            obj.update(opt=self.opt.state_dict(), sched=self.sched.state_dict(),
                       rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
        torch.save(obj, path + ".tmp"); os.replace(path + ".tmp", path)

    def resume(self):
        p = os.path.join(self.run, "ckpt", "last.pt")
        if not os.path.exists(p): return
        ck = torch.load(p, map_location=self.dev, weights_only=False)
        missing, unexpected = self.model.load_state_dict(ck["model"], strict=False)
        bad = [k for k in missing if not k.startswith("encoder.backbone.")] + list(unexpected)
        if bad: raise RuntimeError(f"checkpoint mismatch: {bad[:10]}")
        self.opt.load_state_dict(ck["opt"]); self.sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng"].cpu()); torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        self.step, self.epoch = ck["step"], ck["epoch"]
        print(f"[resume] from epoch {self.epoch} step {self.step}", flush=True)
        append_jsonl(os.path.join(self.run, "events.jsonl"), {"t": time.time(), "event": "resumed", "epoch": self.epoch, "step": self.step})

    # ---------------- model call
    def prep(self, u8):  # (B,H,W,3) uint8 -> (B,3,H,W) float [0,1]
        return u8.permute(0, 3, 1, 2).float().div_(255)

    def forward(self, ref, drv):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model((ref - self.mean) / self.std, (drv - self.mean) / self.std)
        return out.float()

    @torch.no_grad()
    def infer(self, frames_ref, frames_drv, bs=128):
        self.model.eval(); outs = []
        for i in range(0, len(frames_ref), bs):
            outs.append(self.forward(frames_ref[i:i + bs], frames_drv[i:i + bs]))
        self.model.train(); self.model.encoder.backbone.eval()
        return torch.cat(outs)

    # ---------------- evaluation
    @torch.no_grad()
    def quick_check(self):
        ref = self.prep(self.val[self.q_ref.to(self.dev)]); drv = self.prep(self.val[self.q_drv.to(self.dev)])
        out = self.infer(ref, drv)
        lp = self.lpips(out * 2 - 1, drv * 2 - 1).flatten().mean().item()
        rec = {"step": self.step, "epoch": self.epoch + self.step_in_epoch / self.steps_per_epoch,
               "l1": (out - drv).abs().mean().item(), "lpips": lp, "psnr": psnr(out, drv).mean().item(), "t": time.time()}
        R, D, O, E = to_u8(ref), to_u8(drv), to_u8(out), err_u8(out, drv)
        rows = [[R[i], D[i], O[i], E[i], R[i + 8], D[i + 8], O[i + 8], E[i + 8]] for i in range(8)]
        save_jpg(os.path.join(self.run, "quick", f"step_{self.step:07d}.jpg"), tile(rows))
        append_jsonl(os.path.join(self.run, "quick.jsonl"), rec)
        return rec

    @torch.no_grad()
    def milestone(self, epoch):
        d = os.path.join(self.run, "milestones", f"epoch_{epoch:02d}"); os.makedirs(os.path.join(d, "videos"), exist_ok=True)
        t0 = time.time()
        self.status(phase=f"milestone inference (epoch {epoch})")
        # 1. full held-out set
        sums = {"l1": 0.0, "psnr": 0.0, "ssim": 0.0, "lpips": 0.0}; n = 0
        for i in range(0, len(self.val_drv), 128):
            rd, dd = self.val_ref[i:i + 128].to(self.dev), self.val_drv[i:i + 128].to(self.dev)
            ref, drv = self.prep(self.val[rd]), self.prep(self.val[dd])
            out = self.infer(ref, drv)
            sums["l1"] += (out - drv).abs().flatten(1).mean(1).sum().item()
            sums["psnr"] += psnr(out, drv).sum().item()
            sums["ssim"] += ssim(out, drv, self.win).sum().item()
            sums["lpips"] += self.lpips(out * 2 - 1, drv * 2 - 1).flatten().sum().item()
            n += len(out)
        m = {k: v / n for k, v in sums.items()}
        m.update(epoch=epoch, step=self.step, n_pairs=n, n_val_clips=len(self.v_len), t=time.time())
        # 2. gallery: 64 fixed pairs from different held-out clips (16 rows x 4 blocks)
        ref = self.prep(self.val[self.g_ref.to(self.dev)]); drv = self.prep(self.val[self.g_drv.to(self.dev)])
        out = self.infer(ref, drv); R, D, O, E = to_u8(ref), to_u8(drv), to_u8(out), err_u8(out, drv)
        rows = [sum([[R[i + 16 * b], D[i + 16 * b], O[i + 16 * b], E[i + 16 * b]] for b in range(4)], []) for i in range(16)]
        save_jpg(os.path.join(d, "gallery.jpg"), tile(rows, tile_px=160))
        # 3. cross-identity: row r = reference identity r, column c = driving identity c
        xr = self.prep(self.val[self.x_ref.to(self.dev)]); xd = self.prep(self.val[self.x_drv.to(self.dev)])
        rr = xr.repeat_interleave(8, 0); dd = xd.repeat(8, 1, 1, 1)
        out = to_u8(self.infer(rr, dd)); XR, XD = to_u8(xr), to_u8(xd)
        blank = np.full_like(XR[0], 255)
        rows = [[blank] + list(XD)] + [[XR[r]] + [out[r * 8 + c] for c in range(8)] for r in range(8)]
        save_jpg(os.path.join(d, "cross_id.jpg"), tile(rows, tile_px=192))
        # 4. videos: reconstruction (own first frame as reference) and reenactment (next clip's first frame)
        V = len(self.video); vids = []
        for v in range(V):
            drv = self.prep(self.video[v].to(self.dev))
            for kind, src in (("recon", v), ("reenact", (v + 1) % V)):
                ref = self.prep(self.video[src][:1].to(self.dev)).expand(len(drv), -1, -1, -1)
                out = self.infer(ref, drv)
                frames = np.concatenate([to_u8(ref), to_u8(drv), to_u8(out)], 2)  # (T,H,3W,3)
                name = f"{kind}_{v}.mp4"; self.write_mp4(os.path.join(d, "videos", name), frames)
                vids.append({"file": f"videos/{name}", "kind": kind, "clip": v, "ref_clip": src,
                             "l1": (out - drv).abs().mean().item() if kind == "recon" else None})
        m["videos"] = vids; m["eval_seconds"] = time.time() - t0
        atomic_json(os.path.join(d, "metrics.json"), m)
        append_jsonl(os.path.join(self.run, "milestones.jsonl"), {k: v for k, v in m.items() if k != "videos"})
        self.save_ckpt(os.path.join(self.run, "ckpt", f"epoch_{epoch:02d}.pt"), full=False)
        print(f"[milestone] epoch {epoch}: " + ", ".join(f"{k}={m[k]:.4f}" for k in ("l1", "psnr", "ssim", "lpips")) + f" ({m['eval_seconds']:.0f}s)", flush=True)

    def write_mp4(self, path, frames):
        T, H, W, _ = frames.shape
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "25",
               "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", path + ".tmp.mp4"]
        p = subprocess.run(cmd, input=frames.tobytes(), capture_output=True)
        if p.returncode != 0: raise RuntimeError(f"ffmpeg failed: {p.stderr.decode()[-500:]}")
        os.replace(path + ".tmp.mp4", path)

    # ---------------- R2 sync (background, never blocks training)
    def r2_dest(self):
        # --r2-dest, or a destination written later into <run>/r2_dest.txt (enables sync without restarting)
        f = os.path.join(self.run, "r2_dest.txt")
        if os.path.exists(f) and open(f).read().strip(): return open(f).read().strip()
        return self.a.r2_dest

    def sync(self, wait=False):
        dest = self.r2_dest()
        if not dest:
            self.status(r2_sync="disabled: no R2 destination (the R2 credentials on this machine are read-only)")
            return None
        if self.sync_proc is not None and self.sync_proc.poll() is None:
            if not wait: return
            self.sync_proc.wait()
        log = open(os.path.join(self.run, "sync.log"), "a")
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} epoch {self.epoch}\n"); log.flush()
        self.status(r2_sync=f"syncing to {dest} (result in sync.log)")
        self.sync_proc = subprocess.Popen(["rclone", "copy", self.run, dest, "--exclude", "*.tmp*", "--exclude", "sync.log",
                                           "--transfers", "8", "--stats-one-line", "--stats", "0"], stdout=log, stderr=log)
        if wait:
            rc = self.sync_proc.wait()
            if rc != 0: print(f"[sync] FAILED rc={rc}, see sync.log", flush=True)
            return rc

    # ---------------- main loop
    def fit(self):
        a = self.a
        self.model.train(); self.model.encoder.backbone.eval()
        if self.step == 0: self.step_in_epoch = 0; self.quick_check()
        ema_ips, win, bad = None, [], 0
        t_last = time.time()
        while self.epoch < a.epochs:
            ep = self.epoch
            g = torch.Generator(device=self.dev).manual_seed(a.seed * 1000 + ep)
            perm = torch.randperm(len(self.train), device=self.dev, generator=g)
            for self.step_in_epoch in range(self.steps_per_epoch):
                di = perm[self.step_in_epoch * a.bs:(self.step_in_epoch + 1) * a.bs]
                c = self.t_clip[di]; st = self.t_start_[c]; ln = self.t_len[c]
                ri = st + (di - st + torch.randint(1, 1 << 30, di.shape, device=self.dev, generator=g) % (ln - 1) + 1) % ln
                ref, drv = self.prep(self.train[ri]), self.prep(self.train[di])
                flip = torch.rand(len(di), device=self.dev, generator=g) < 0.5
                ref = torch.where(flip[:, None, None, None], ref.flip(-1), ref)
                drv = torch.where(flip[:, None, None, None], drv.flip(-1), drv)
                out = self.forward(ref, drv)
                l1 = (out - drv).abs().mean()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lp = self.lpips(out * 2 - 1, drv * 2 - 1).float().mean()
                loss = l1 * a.w_l1 + lp * a.w_lpips
                if not torch.isfinite(loss):
                    bad += 1
                    print(f"[warn] non-finite loss at step {self.step} ({bad} in a row)", flush=True)
                    if bad >= 20: raise RuntimeError("20 consecutive non-finite losses: training diverged")
                    self.opt.zero_grad(set_to_none=True); continue
                bad = 0
                self.opt.zero_grad(set_to_none=True); loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(self.params, a.clip)
                self.opt.step(); self.sched.step(); self.step += 1
                win.append(torch.stack([loss.detach(), l1.detach(), lp.detach(), gn.detach()]))
                if self.step % a.log_every == 0:
                    v = torch.stack(win).mean(0).tolist(); win = []
                    dt = time.time() - t_last; t_last = time.time()
                    ips = a.log_every * a.bs / dt; ema_ips = ips if ema_ips is None else 0.9 * ema_ips + 0.1 * ips
                    rec = {"step": self.step, "epoch": ep + (self.step_in_epoch + 1) / self.steps_per_epoch, "loss": v[0], "l1": v[1],
                           "lpips": v[2], "grad_norm": v[3], "lr": self.sched.get_last_lr()[0], "img_s": ips, "t": time.time()}
                    append_jsonl(os.path.join(self.run, "metrics.jsonl"), rec)
                    remaining = (self.total_steps - self.step) * a.bs / ema_ips
                    remaining += sum(1 for e in a.milestones if e > ep) * a.milestone_seconds_est
                    self.status(phase="training", epoch=ep + 1, epochs=a.epochs, step=self.step, total_steps=self.total_steps,
                                steps_per_epoch=self.steps_per_epoch, img_s=ema_ips, eta_s=remaining, last=rec)
                    if self.step % (a.log_every * 10) == 0:
                        print(f"[train] ep {ep + 1}/{a.epochs} step {self.step}/{self.total_steps} loss {v[0]:.4f} l1 {v[1]:.4f} "
                              f"lpips {v[2]:.4f} gn {v[3]:.2f} {ema_ips:.0f} img/s eta {remaining / 3600:.2f}h", flush=True)
                if self.step % a.quick_every == 0:
                    self.quick_check()
            self.epoch = ep + 1
            append_jsonl(os.path.join(self.run, "events.jsonl"), {"t": time.time(), "event": "epoch_end", "epoch": self.epoch, "step": self.step})
            if self.epoch in a.milestones: self.milestone(self.epoch)
            self.save_ckpt(os.path.join(self.run, "ckpt", "last.pt"), full=True)
            self.status(phase="training", epoch=min(self.epoch + 1, a.epochs), step=self.step)
            self.sync()
        if self.step % a.quick_every != 0: self.quick_check()
        self.status(phase="syncing to R2")
        rc = self.sync(wait=True)
        self.status(phase="done" if not rc else "done (R2 sync FAILED - see sync.log)", eta_s=0, finished_at=time.time())
        if rc: self.status(r2_sync=f"FAILED rc={rc} - see sync.log")
        elif rc == 0: self.status(r2_sync=f"synced to {self.r2_dest()}")
        print("[done]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--w-l1", type=float, default=1.0)
    ap.add_argument("--w-lpips", type=float, default=1.0)
    ap.add_argument("--quick-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--milestones", type=lambda s: [int(x) for x in s.split(",")], default=[1, 10, 20, 30])
    ap.add_argument("--milestone-seconds-est", type=float, default=120)
    ap.add_argument("--r2-dest", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.run_dir, exist_ok=True)
    try:
        Trainer(a).fit()
    except Exception as e:
        tb = traceback.format_exc(); print(tb, flush=True)
        st = os.path.join(a.run_dir, "status.json")
        s = json.load(open(st)) if os.path.exists(st) else {}
        s.update(phase="FAILED", error=f"{type(e).__name__}: {e}", traceback=tb[-3000:], updated_at=time.time())
        atomic_json(st, s)
        raise


if __name__ == "__main__":
    main()
