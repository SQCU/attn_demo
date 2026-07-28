import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import dickbutt                                                          # noqa: E402
import dragonviews                                                       # noqa: E402
import wavelets                                                          # noqa: E402

dev = torch.device("cpu")
L = 4
sheets = dragonviews.sheet_pool(3, 700, dev)
imgs, _ = dragonviews.views(sheets, 4, 128, 128, seed=11, device=dev)

# 1. exact round trip: the known lossiness of the full store is zero, atom be damned
s, det = dickbutt.analyze(imgs, L)
back = dickbutt.synthesize(s, det)
print(f"  round trip, dickbutt basis, {L} levels: "
      f"max err {float((back - imgs).abs().max()):.2e}")

plane, bands = dickbutt.pack(s, det)
seq, idx = dickbutt.serialize(plane)
print(f"  packed plane {tuple(plane.shape[-2:])}, serialized {seq.shape[-1]} names/channel")

# 2. energy compaction vs CDF 9/7: the strictly-worse claim, measured
db_coarse = plane[..., :bands[2][0] * 2, :bands[2][1] * 2].pow(2).sum() / plane.pow(2).sum()
wv = wavelets.to_mallat(wavelets.wavedec2(imgs, levels=L))
hh = imgs.shape[-2] // 4
wv_coarse = wv[..., :hh, :hh].pow(2).sum() / wv.pow(2).sum()             # same corner area
print(f"  energy in the coarse corner: dickbutt {100 * float(db_coarse):.1f}%"
      f"  vs  CDF 9/7 {100 * float(wv_coarse):.1f}%")

# 3. characteristic distortion: zero / gaussian arbitrary levelspans
gen = torch.Generator().manual_seed(0)
cases = [("zero_fine_12", dickbutt.levelspan(plane, bands, {1, 2}, "zero")),
         ("zero_coarse_04", dickbutt.levelspan(plane, bands, {0, 4}, "zero")),
         ("gauss_mid_3", dickbutt.levelspan(plane, bands, {3}, "gauss", gen, 0.15))]
outs = {"orig": imgs, "recon": back}
for name, p in cases:
    s2, d2 = dickbutt.unpack(p, bands, L)
    r = dickbutt.synthesize(s2, d2)
    mse = float((r - imgs).pow(2).mean())
    print(f"  {name:>14}: psnr {10 * torch.log10(torch.tensor(1.0 / max(mse, 1e-12))):.2f} dB")
    outs[name] = r

from PIL import Image                                                    # noqa: E402

fig = os.path.join(ROOT, "figures", "dickbutt")
os.makedirs(fig, exist_ok=True)
g = dickbutt.glyph(64)
gn = ((g - g.min()) / (g.max() - g.min()) * 255).numpy().astype("uint8")
Image.fromarray(gn).save(os.path.join(fig, "atom.png"))
for v in range(3):
    strip = torch.cat([outs[k][v].clamp(0, 1) for k in
                       ("orig", "recon", "zero_fine_12", "zero_coarse_04",
                        "gauss_mid_3")], dim=2)
    arr = (strip.permute(1, 2, 0).numpy() * 255).astype("uint8")
    Image.fromarray(arr).save(os.path.join(fig, f"view{v}_orig_recon_zf_zc_gm.png"))
print("  renders -> figures/dickbutt/")
