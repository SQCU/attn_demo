"""Temporal sections of the spinner videos: x-t and y-t kymographs.

A kymograph is a section through the spatiotemporal volume (one spatial
line x full time axis) — a faithful object of the motion time series,
unlike any integrated still.
"""
import subprocess, sys
import numpy as np
from pathlib import Path
from PIL import Image

def frames(path, w=256, h=256):
    proc = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(path),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True)
    data = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = data.size // (w * h * 3)
    return data[: n * w * h * 3].reshape(n, h, w, 3)

out = Path.home() / "attn_demo-edm/figures/spinner_replication/kymographs"
out.mkdir(parents=True, exist_ok=True)
for path in sys.argv[1:]:
    v = frames(path)
    name = Path(path).stem + "_" + Path(path).parent.name
    xt = v[:, v.shape[1] // 2, :, :]   # [T, W, 3] row section
    yt = v[:, :, v.shape[2] // 2, :]   # [T, H, 3] column section
    both = np.concatenate([xt, np.ones((xt.shape[0], 4, 3), np.uint8) * 255, yt], axis=1)
    Image.fromarray(both.transpose(1, 0, 2)).save(out / f"{name}_kymo.png")
    print(name, "T=", v.shape[0])
