#!/usr/bin/env python3
"""Read-only training dashboard for recon runs. CPU only; never touches the GPU.

    python ui.py --run /workspace/runs/recon_v1 --cache /workspace/data/talkvid_recon_v1 --port 17100
"""
import argparse, json, os, time
from collections import deque

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--cache", required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=17100)
A = ap.parse_args()
RUN = os.path.realpath(A.run)
app = FastAPI(docs_url=None, redoc_url=None)


def read_json(p, default=None):
    try:
        with open(p) as f: return json.load(f)
    except Exception: return default


def read_jsonl(p):
    out = []
    try:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    try: out.append(json.loads(line))
                    except json.JSONDecodeError: pass  # partially written last line
    except FileNotFoundError: pass
    return out


def tail(p, n=60):
    try:
        with open(p, errors="replace") as f: return list(deque(f, n))
    except FileNotFoundError: return []


def downsample(rows, n=800):
    if len(rows) <= n: return rows
    k = len(rows) / n
    return [rows[int(i * k)] for i in range(n)] + [rows[-1]]


@app.get("/api/state")
def state():
    cfg = read_json(os.path.join(RUN, "config.json"), {}) or {}
    ms = []
    for m in read_jsonl(os.path.join(RUN, "milestones.jsonl")):
        d = f"milestones/epoch_{m['epoch']:02d}"
        full = read_json(os.path.join(RUN, d, "metrics.json"), {}) or {}
        m["dir"] = d; m["videos"] = full.get("videos", []); ms.append(m)
    quick = read_jsonl(os.path.join(RUN, "quick.jsonl"))
    for q in quick: q["img"] = f"quick/step_{q['step']:07d}.jpg"
    return JSONResponse({
        "now": time.time(),
        "status": read_json(os.path.join(RUN, "status.json"), {}),
        "cache_status": read_json(os.path.join(A.cache, "status.json"), {}),
        "cache_done": os.path.exists(os.path.join(A.cache, "DONE")),
        "cache_meta": read_json(os.path.join(A.cache, "meta.json"), None),
        "config": {k: cfg.get(k) for k in ("args", "steps_per_epoch", "total_steps", "params_total", "params_trainable", "gpu", "torch", "git")},
        "metrics": downsample(read_jsonl(os.path.join(RUN, "metrics.jsonl"))),
        "quick": quick,
        "milestones": ms,
        "events": read_jsonl(os.path.join(RUN, "events.jsonl"))[-20:],
        "log": tail(os.path.join(RUN, "pipeline.log")),
        "run": os.path.basename(RUN),
    }, headers={"Cache-Control": "no-store"})


@app.get("/files/{path:path}")
def files(path: str):
    p = os.path.realpath(os.path.join(RUN, path))
    if not p.startswith(RUN + os.sep) or not os.path.isfile(p) or "ckpt" in path.split("/"):
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "public, max-age=86400"})


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(PAGE, headers={"Cache-Control": "no-store"})


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reconstruction training</title>
<style>
.viz-root{color-scheme:dark;--surface-0:#111;--surface-1:#191919;--surface-2:#222;--border:#333;--grid:#2c2c2c;
 --text-primary:#efefef;--text-secondary:#9c9c9c;--series-1:#338ced;--series-2:#e76624;
 --good:#0aac23;--warn:#d28e05;--critical:#eb6263}
*{box-sizing:border-box}
body{margin:0;background:var(--surface-0);color:var(--text-primary);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:1500px;margin:0 auto;padding:20px}
h1{font-size:20px;margin:0}h2{font-size:16px;margin:28px 0 10px}h3{font-size:14px;margin:16px 0 8px;color:var(--text-secondary);font-weight:600}
.sub{color:var(--text-secondary);font-size:13px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:stretch}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:14px}
.tile .v{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}.tile .k{color:var(--text-secondary);font-size:12px}
.pill{display:inline-flex;gap:6px;align-items:center;padding:3px 10px;border-radius:99px;border:1px solid var(--border);font-size:13px}
.pill .dot{width:8px;height:8px;border-radius:50%;background:var(--text-secondary)}
.pill.good .dot{background:var(--good)}.pill.warn .dot{background:var(--warn)}.pill.crit .dot{background:var(--critical)}
.banner{margin-top:12px;padding:10px 14px;border-radius:8px;border:1px solid var(--critical);background:#2a1414}
.banner.warn{border-color:var(--warn);background:#2a2110}
.bar{height:8px;background:var(--surface-2);border-radius:99px;overflow:hidden;margin-top:8px}.bar>div{height:100%;background:var(--series-1);border-radius:99px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}
.legend{display:flex;gap:16px;font-size:12px;color:var(--text-secondary);margin-bottom:4px}
.key{display:inline-block;width:16px;height:2px;vertical-align:middle;margin-right:6px;border-radius:2px}
.chart{position:relative}.chart svg{display:block;width:100%;height:240px}
.tip{position:absolute;pointer-events:none;background:var(--surface-2);border:1px solid var(--border);border-radius:6px;padding:6px 9px;font-size:12px;display:none;white-space:nowrap;z-index:2}
.tip b{font-variant-numeric:tabular-nums}
.cols{display:flex;gap:6px;font-size:12px;color:var(--text-secondary);margin:6px 0}
.cols span{flex:1;text-align:center}
img.grid{width:100%;height:auto;border-radius:6px;display:block;background:#000}
input[type=range]{width:100%}
.tabs{display:flex;gap:6px;flex-wrap:wrap}.tabs button{background:var(--surface-2);color:var(--text-primary);border:1px solid var(--border);border-radius:6px;padding:5px 12px;cursor:pointer;font:inherit}
.tabs button.on{border-color:var(--series-1);background:#16263a}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}th,td{padding:6px 10px;border-bottom:1px solid var(--border);text-align:right}th:first-child,td:first-child{text-align:left}
th{color:var(--text-secondary);font-weight:600}
.videos{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:12px}
video{width:100%;border-radius:6px;background:#000;display:block}
pre{white-space:pre-wrap;word-break:break-all;font-size:12px;color:var(--text-secondary);max-height:360px;overflow:auto;margin:0}
details>summary{cursor:pointer;color:var(--text-secondary)}
.muted{color:var(--text-secondary)}
</style></head>
<body class="viz-root"><main>
<div class="row" style="justify-content:space-between;align-items:center">
 <div><h1>MotionTransfer: self-reenactment reconstruction</h1><div class="sub" id="sub"></div></div>
 <div><span class="pill" id="phase"><span class="dot"></span><span id="phaseText">loading…</span></span></div>
</div>
<div id="banners"></div>
<div class="tiles" id="tiles"></div>
<div id="cachebox"></div>

<h2>Training curves</h2>
<div class="sub" style="margin-bottom:8px">Train = mean over the last 50 steps. Held-out = the same 16 held-out pairs (people never seen in training), checked every 500 steps.</div>
<div class="charts">
 <div class="card"><h3 style="margin-top:0">LPIPS (lower is better)</h3><div class="legend" id="lg-lpips"></div><div class="chart" id="c-lpips"></div></div>
 <div class="card"><h3 style="margin-top:0">L1 (lower is better)</h3><div class="legend" id="lg-l1"></div><div class="chart" id="c-l1"></div></div>
</div>
<details class="card" style="margin-top:12px"><summary>Data table: held-out checks</summary><div id="qtable" style="margin-top:8px"></div></details>

<h2>Quick check: 16 fixed held-out pairs</h2>
<div class="card">
 <div class="row" style="justify-content:space-between"><div id="qlabel" class="muted"></div><label class="muted"><input type="checkbox" id="follow" checked> follow latest</label></div>
 <input type="range" id="qslider" min="0" max="0" value="0">
 <div class="cols"><span>reference</span><span>driving (target)</span><span>reconstruction</span><span>error ×4</span><span>reference</span><span>driving (target)</span><span>reconstruction</span><span>error ×4</span></div>
 <img class="grid" id="qimg" alt="quick check grid">
</div>

<h2>Milestone inference (after epochs 1, 10, 20, 30)</h2>
<div class="card">
 <div id="mtable"></div>
 <div class="tabs" id="mtabs" style="margin-top:12px"></div>
 <div id="mbody"></div>
</div>

<h2>Log</h2>
<details class="card" id="logbox"><summary>pipeline.log (last 60 lines)</summary><pre id="log"></pre></details>
<div class="sub" style="margin:16px 0" id="foot"></div>
</main>
<div class="tip" id="tip"></div>
<script>
"use strict";
const $ = s => document.querySelector(s);
const el = (tag, attrs = {}, text) => { const e = document.createElement(tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (text !== undefined) e.textContent = text; return e; };
const svgEl = (tag, attrs = {}) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };
const fmtDur = s => { if (s == null || !isFinite(s)) return "–"; s = Math.max(0, s); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60); return h ? `${h}h ${m}m` : `${m}m ${Math.floor(s % 60)}s`; };
const f = (x, d = 4) => (x == null || !isFinite(x)) ? "–" : Number(x).toFixed(d);
let S = null, qIndex = null, mSel = null, lastMilestoneCount = -1;

function niceTicks(lo, hi, n = 4) {
  const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= step0);
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toPrecision(10)); return out;
}

function lineChart(box, legendBox, series, fmtY) {
  box.replaceChildren(); legendBox.replaceChildren();
  series.forEach(s => { const sp = el("span"); const k = el("span", { class: "key", style: `background:${s.color}` }); sp.append(k, document.createTextNode(s.name)); legendBox.append(sp); });
  const pts = series.flatMap(s => s.points);
  if (!pts.length) { box.append(el("div", { class: "muted", style: "padding:40px 0;text-align:center" }, "No data yet")); return; }
  const W = box.clientWidth || 600, H = 240, m = { l: 52, r: 74, t: 10, b: 28 };
  let x0 = 0, x1 = Math.max(...pts.map(p => p[0]), 1);
  let ys = pts.map(p => p[1]).filter(isFinite), y0 = Math.min(...ys), y1 = Math.max(...ys); const pad = (y1 - y0) * 0.08 || 0.01; y0 -= pad; y1 += pad;
  const X = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r), Y = v => m.t + (1 - (v - y0) / (y1 - y0)) * (H - m.t - m.b);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  for (const t of niceTicks(y0, y1)) { svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), stroke: "var(--grid)", "stroke-width": 1 }));
    const tx = svgEl("text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end", fill: "var(--text-secondary)", "font-size": 11 }); tx.textContent = fmtY(t); svg.append(tx); }
  for (const t of niceTicks(x0, x1, 5)) { const tx = svgEl("text", { x: X(t), y: H - 8, "text-anchor": "middle", fill: "var(--text-secondary)", "font-size": 11 }); tx.textContent = t >= 1000 ? (t / 1000) + "k" : t; svg.append(tx); }
  const xl = svgEl("text", { x: W - m.r, y: H - 8, "text-anchor": "start", fill: "var(--text-secondary)", "font-size": 11, dx: 6 }); xl.textContent = "step"; svg.append(xl);
  const ends = [];
  series.forEach(s => {
    if (!s.points.length) return;
    const d = s.points.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join("");
    svg.append(svgEl("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    if (s.markers) s.points.forEach(p => svg.append(svgEl("circle", { cx: X(p[0]), cy: Y(p[1]), r: 4, fill: s.color, stroke: "var(--surface-1)", "stroke-width": 2 })));
    const lp = s.points[s.points.length - 1]; ends.push({ y: Y(lp[1]), x: X(lp[0]), s });
  });
  ends.sort((a, b) => a.y - b.y); for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
  ends.forEach(e => { const t = svgEl("text", { x: Math.min(e.x + 8, W - m.r + 8), y: e.y + 4, fill: "var(--text-primary)", "font-size": 11 }); t.textContent = e.s.name; svg.append(t); });
  const hair = svgEl("line", { y1: m.t, y2: H - m.b, stroke: "var(--text-secondary)", "stroke-width": 1, visibility: "hidden" }); svg.append(hair);
  const hit = svgEl("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: "transparent" }); svg.append(hit);
  const tip = $("#tip");
  const nearest = (arr, x) => { let lo = 0, hi = arr.length - 1; while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid][0] < x) lo = mid + 1; else hi = mid; } if (lo > 0 && Math.abs(arr[lo - 1][0] - x) < Math.abs(arr[lo][0] - x)) lo--; return arr[lo]; };
  hit.addEventListener("pointermove", ev => {
    const r = svg.getBoundingClientRect(), sx = (ev.clientX - r.left) * W / r.width, xv = x0 + (sx - m.l) / (W - m.l - m.r) * (x1 - x0);
    const base = series.find(s => s.points.length) ; const bp = nearest(base.points, xv); hair.setAttribute("x1", X(bp[0])); hair.setAttribute("x2", X(bp[0])); hair.setAttribute("visibility", "visible");
    tip.replaceChildren(el("div", { class: "muted" }, `step ${bp[0].toLocaleString()}`));
    series.forEach(s => { if (!s.points.length) return; const p = nearest(s.points, bp[0]); const row = el("div"); row.append(el("span", { class: "key", style: `background:${s.color}` }), el("b", {}, fmtY(p[1], true)), document.createTextNode(` ${s.name}` + (p[0] !== bp[0] ? ` (step ${p[0].toLocaleString()})` : ""))); tip.append(row); });
    tip.style.display = "block"; const tw = tip.offsetWidth; let left = ev.clientX + 14; if (left + tw > window.innerWidth - 8) left = ev.clientX - tw - 14;
    tip.style.left = left + window.scrollX + "px"; tip.style.top = ev.clientY + window.scrollY + 14 + "px";
  });
  hit.addEventListener("pointerleave", () => { tip.style.display = "none"; hair.setAttribute("visibility", "hidden"); });
  box.append(svg);
}

function tile(k, v, sub) { const t = el("div", { class: "card tile" }); t.append(el("div", { class: "k" }, k), el("div", { class: "v" }, v)); if (sub) t.append(el("div", { class: "k" }, sub)); return t; }

function renderHeader() {
  const st = S.status || {}, cs = S.cache_status || {}, cfg = S.config || {}, a = cfg.args || {};
  let phase = st.phase || (S.cache_done ? "waiting" : (cs.phase || "starting"));
  if (!S.cache_done && cs.phase && !String(st.phase || "").startsWith("FAILED")) phase = cs.phase;
  const failed = /FAIL/i.test(phase) || S.log.some(l => /GIVING UP|CACHE BUILD FAILED/.test(l));
  const done = /^done/.test(phase);
  const stale = st.updated_at && (S.now - st.updated_at > 900) && !done && !failed && S.cache_done;
  $("#phase").className = "pill " + (failed ? "crit" : done ? "good" : stale ? "warn" : "good");
  $("#phaseText").textContent = failed ? "FAILED: " + phase : stale ? phase + " (no update for " + fmtDur(S.now - st.updated_at) + ")" : phase;
  $("#sub").textContent = `run ${S.run} · talkvid frames.lance · ${cfg.gpu || ""}`;
  const B = $("#banners"); B.replaceChildren();
  if (failed) { const b = el("div", { class: "banner" }); b.append(el("b", {}, "Training failed. "), document.createTextNode(st.error || "See the log below.")); B.append(b); $("#logbox").open = true; }
  if (stale) B.append(el("div", { class: "banner warn" }, `Status has not updated for ${fmtDur(S.now - st.updated_at)}. The process may have stalled or been restarted.`));
  if (st.r2_sync && /disabled|FAIL/i.test(st.r2_sync)) B.append(el("div", { class: "banner warn" }, "R2 backup is OFF: " + st.r2_sync + ". Results live only on this Vast instance; they are lost if it is destroyed or recycled."));
  const T = $("#tiles"); T.replaceChildren();
  const ep = st.epoch ? `${Math.min(st.epoch, st.epochs || a.epochs || 30)} / ${st.epochs || a.epochs || 30}` : "–";
  T.append(tile("Epoch", ep), tile("Step", st.step != null ? `${st.step.toLocaleString()} / ${(st.total_steps || cfg.total_steps || 0).toLocaleString()}` : "–"),
    tile("Throughput", st.img_s ? `${Math.round(st.img_s)} img/s` : "–"), tile("ETA", done ? "finished" : fmtDur(st.eta_s)),
    tile("Elapsed", st.started_at ? fmtDur((st.finished_at || S.now) - st.started_at) : "–"));
  if (st.last) T.append(tile("Train loss (last 50 steps)", f(st.last.loss), `L1 ${f(st.last.l1)} · LPIPS ${f(st.last.lpips)}`));
  const C = $("#cachebox"); C.replaceChildren();
  if (!S.cache_done) {
    const c = el("div", { class: "card", style: "margin-top:12px" }); const pct = cs.total ? 100 * cs.done / cs.total : 0;
    c.append(el("div", {}, `Building the face-crop cache: ${cs.phase || "starting"} (${cs.done || 0} / ${cs.total || "?"})` + (cs.eta_s ? `, about ${fmtDur(cs.eta_s)} left` : "")));
    const bar = el("div", { class: "bar" }); bar.append(el("div", { style: `width:${pct.toFixed(1)}%` })); c.append(bar); C.append(c);
  }
}

function renderCharts() {
  const tr = S.metrics || [], q = S.quick || [];
  const mk = key => [{ name: "train", color: "var(--series-1)", points: tr.map(r => [r.step, r[key]]) },
                     { name: "held-out", color: "var(--series-2)", points: q.map(r => [r.step, r[key]]), markers: q.length < 120 }];
  const fy = (v, tipMode) => tipMode ? Number(v).toFixed(4) : Number(v).toFixed(3);
  lineChart($("#c-lpips"), $("#lg-lpips"), mk("lpips"), fy);
  lineChart($("#c-l1"), $("#lg-l1"), mk("l1"), fy);
  const t = el("table"); const hr = el("tr"); ["step", "epoch", "held-out L1", "held-out LPIPS", "held-out PSNR (dB)"].forEach(h => hr.append(el("th", {}, h))); t.append(hr);
  [...q].reverse().forEach(r => { const tr_ = el("tr"); [r.step.toLocaleString(), f(r.epoch, 2), f(r.l1), f(r.lpips), f(r.psnr, 2)].forEach(v => tr_.append(el("td", {}, v))); t.append(tr_); });
  $("#qtable").replaceChildren(t);
}

function renderQuick() {
  const q = S.quick || [], sl = $("#qslider");
  if (!q.length) { $("#qlabel").textContent = "No checks yet (the first one runs before step 1)."; return; }
  sl.max = q.length - 1; if (qIndex == null || $("#follow").checked) qIndex = q.length - 1; sl.value = qIndex;
  const r = q[qIndex]; $("#qlabel").textContent = `step ${r.step.toLocaleString()} · epoch ${f(r.epoch, 2)} · L1 ${f(r.l1)} · LPIPS ${f(r.lpips)} · PSNR ${f(r.psnr, 2)} dB  (${qIndex + 1} of ${q.length})`;
  const src = "files/" + r.img; if ($("#qimg").getAttribute("src") !== src) $("#qimg").setAttribute("src", src);
}

function renderMilestones() {
  const ms = S.milestones || [];
  const T = $("#mtable");
  if (!ms.length) { T.replaceChildren(el("div", { class: "muted" }, "No milestone yet. The first runs after epoch 1.")); $("#mtabs").replaceChildren(); $("#mbody").replaceChildren(); return; }
  const t = el("table"); const hr = el("tr"); ["epoch", "step", "L1 ↓", "PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓", "held-out pairs"].forEach(h => hr.append(el("th", {}, h))); t.append(hr);
  ms.forEach((m, i) => { const p = ms[i - 1]; const d = (k, dd, better) => { if (!p) return f(m[k], dd); const diff = m[k] - p[k]; const good = better === "low" ? diff < 0 : diff > 0; return `${f(m[k], dd)} (${diff >= 0 ? "+" : ""}${diff.toFixed(dd)} ${good ? "better" : "worse"})`; };
    const r = el("tr"); [String(m.epoch), m.step.toLocaleString(), d("l1", 4, "low"), d("psnr", 2, "high"), d("ssim", 4, "high"), d("lpips", 4, "low"), m.n_pairs.toLocaleString()].forEach(v => r.append(el("td", {}, v))); t.append(r); });
  T.replaceChildren(t);
  if (ms.length === lastMilestoneCount) return;   // don't reload videos on every poll
  lastMilestoneCount = ms.length;
  if (mSel == null || mSel >= ms.length || mSel === ms.length - 2) mSel = ms.length - 1;
  const tabs = $("#mtabs"); tabs.replaceChildren();
  ms.forEach((m, i) => { const b = el("button", { class: i === mSel ? "on" : "" }, `Epoch ${m.epoch}`); b.onclick = () => { mSel = i; lastMilestoneCount = -1; renderMilestones(); }; tabs.append(b); });
  const m = ms[mSel], body = $("#mbody"); body.replaceChildren();
  body.append(el("h3", {}, "Reconstruction videos: reference | driving (target) | reconstruction"));
  const vr = el("div", { class: "videos" });
  m.videos.filter(v => v.kind === "recon").forEach(v => { const c = el("div"); const vid = el("video", { src: `files/${m.dir}/${v.file}`, controls: "", muted: "", loop: "", playsinline: "", preload: "metadata" }); vid.muted = true; c.append(vid, el("div", { class: "sub" }, `held-out clip ${v.clip} · L1 ${f(v.l1)}`)); vr.append(c); });
  body.append(vr);
  body.append(el("h3", {}, "Cross-identity reenactment videos: reference is another person (no ground truth; checks that identity comes from the reference)"));
  const vx = el("div", { class: "videos" });
  m.videos.filter(v => v.kind === "reenact").forEach(v => { const c = el("div"); const vid = el("video", { src: `files/${m.dir}/${v.file}`, controls: "", muted: "", loop: "", playsinline: "", preload: "metadata" }); vid.muted = true; c.append(vid, el("div", { class: "sub" }, `driving clip ${v.clip}, reference from clip ${v.ref_clip}`)); vx.append(c); });
  body.append(vx);
  body.append(el("h3", {}, "Gallery: 64 held-out pairs (4 blocks of reference | driving | reconstruction | error ×4)"));
  body.append(el("img", { class: "grid", src: `files/${m.dir}/gallery.jpg`, alt: "gallery", loading: "lazy" }));
  body.append(el("h3", {}, "Cross-identity grid: row = reference person, column = driving person (top row = driving frames)"));
  body.append(el("img", { class: "grid", src: `files/${m.dir}/cross_id.jpg`, alt: "cross identity grid", loading: "lazy", style: "max-width:900px" }));
}

async function refresh() {
  try {
    const r = await fetch("api/state", { cache: "no-store" }); if (!r.ok) throw new Error("HTTP " + r.status);
    S = await r.json();
    renderHeader(); renderCharts(); renderQuick(); renderMilestones();
    $("#log").textContent = S.log.join("");
    $("#foot").textContent = "Updated " + new Date().toLocaleTimeString() + " · refreshes every 20 s · " + (S.config.params_trainable ? `${(S.config.params_trainable / 1e6).toFixed(1)}M trainable / ${(S.config.params_total / 1e6).toFixed(1)}M total params` : "");
  } catch (e) { $("#phaseText").textContent = "UI cannot reach the server: " + e.message; $("#phase").className = "pill crit"; }
}
$("#qslider").addEventListener("input", e => { qIndex = +e.target.value; $("#follow").checked = (qIndex === (S.quick.length - 1)); renderQuick(); });
let rt; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => S && renderCharts(), 150); });
refresh(); setInterval(refresh, 20000);
</script></body></html>
"""

if __name__ == "__main__":
    uvicorn.run(app, host=A.host, port=A.port, log_level="warning")
