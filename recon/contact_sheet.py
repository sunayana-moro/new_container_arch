import sys, numpy as np; from PIL import Image
d = sys.argv[1]; out = sys.argv[2]
t = np.load(f"{d}/train_frames.npy", mmap_mode="r"); v = np.load(f"{d}/video_frames.npy", mmap_mode="r")
F = 48; rows = [np.concatenate([t[c*F + k] for k in (0, 12, 24, 36, 47)], 1) for c in range(min(6, len(t)//F))]
rows.append(np.concatenate([v[0][k] for k in (0, 1, 2, 50, 99)], 1))
Image.fromarray(np.concatenate(rows, 0)).resize((5*160, len(rows)*160)).save(out, quality=85)
print(t.shape, v.shape)
