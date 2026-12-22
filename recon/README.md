# recon: self-reenactment reconstruction training for `MotionTransfer`

Trains `model/encoder.py:MotionTransfer` to rebuild a **driving** frame from a
**reference** frame of the same clip (talkvid), and serves a dashboard with
training curves, periodic held-out checks and milestone inference.

## Pieces

| File | What it does |
|---|---|
| `build_cache.py` | Picks talkvid clips from `fullbodydataset/talkvid/lance/frames.lance` (R2), filters by `quality.lance` DOVER >= 8.0, splits train / held-out by **YouTube video** (no person overlap), crops one landmark-based face box per clip, writes 224x224 uint8 `.npy` caches. Defaults: 4,000 train clips + 200 held-out x 48 frames, plus 8 held-out clips x 100 consecutive frames for videos. About 5 min, 29 GB. |
| `train.py` | Loads the cache onto the GPU, samples a new reference per driving frame each epoch, trains with L1 + LPIPS-VGG (AdamW 2e-4, warmup + cosine, bf16, batch 64, 30 epochs). Quick check on 16 fixed held-out pairs every 500 steps; full milestone inference after epochs 1/10/20/30 (L1, PSNR, SSIM, LPIPS on all held-out pairs, gallery, cross-identity grid, reconstruction + reenactment MP4s). Checkpoints every epoch and resumes from `ckpt/last.pt`. |
| `ui.py` | Read-only FastAPI dashboard over a run directory. CPU only. Never serves `ckpt/`. |
| `contact_sheet.py` | Quick visual check of cache crops. |
| `recon_*.sh` / `recon_*.conf` | Supervisor wrappers + configs used on the Vast instance: `recon_pipeline` (cache build, then train; gives up after 5 attempts), `recon_ui`, `recon_public_tunnel` (token-free Cloudflare quick tunnel to the dashboard only). |

## Run

```bash
pip install -r recon/requirements.txt      # see the CUDA note inside
python recon/build_cache.py --out /workspace/data/talkvid_recon_v1
python recon/train.py --cache /workspace/data/talkvid_recon_v1 --run-dir /workspace/runs/recon_v1
python recon/ui.py --run /workspace/runs/recon_v1 --cache /workspace/data/talkvid_recon_v1 --port 17100
```

Optional R2 backup of the run directory: pass `--r2-dest r2:<bucket>/<path>`, or write that
destination into `<run-dir>/r2_dest.txt` while training runs (picked up at the next epoch end).
The R2 key used for the first run was read-only, so the first run has no R2 backup.

## Measured on one RTX PRO 6000 Blackwell (96 GB)

About 370 img/s training (LPIPS-VGG is ~60% of the step), 17.7 GB for the model at
batch 64 plus 29 GB for the cache on the GPU. 30 epochs = 90k steps, about 4.5 h.

## Requires

`model/blocks` at a commit whose `MultiHeadAttention` accepts `proj=` (used by
`model/encoder.py`).
