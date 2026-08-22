"""Temporal sections of the spinner videos: x-t and y-t kymographs.

A kymograph is a section through the spatiotemporal volume (one spatial
line x full time axis) — a faithful object of the motion time series,
unlike any integrated still.
"""
import sys
import numpy as np
import torch
from pathlib import Path
from PIL import Image

def frames(path, w=256, h=256):
    from src.data.video_export import read_video_frames

    return (read_video_frames(path, w, h) * 255.0).to(torch.uint8).numpy()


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
