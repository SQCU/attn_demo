"""energy compaction of the three wavelet families on the REAL corpus, per typeface.

This is the measurement the wavelet front end exists to justify.  The claim the design
document makes is that a wavelet basis concentrates a page's energy into few coefficients,
so that "recover a sparse subset such that the most energy survives at any imposed
sparsity" is a question with a good answer.  That claim is about OUR data, not about
natural images, so it is measured on our data, and it is measured PER TYPEFACE, because
the corpus is ~75% Computer Modern (cmr/cmss/cmtt) and ~25% a synthesized 5.6:1 ultra-tall
face, and a family that compacts one and not the other is a finding, not an average.

Reported per (family, typeface):
  * top-k energy fraction vs k -- the null baseline is the IDENTITY transform (raw pixels
    top-k), which is what "no pre-transformation" means and is exactly what shipped.
  * per-round energy share -- round 0 = LL_n, round r = the detail triple at scale r.
    This is the quantity whose absence made srvq's rounds 4-9 dead: if the shares are not
    monotone-ish in r there is no importance gradient for a depth curriculum to ride.
  * round-trip error at full support, per family, in float32 and float64.

usage:
    python tools/measure_wavelet_compaction.py [--npz PATH] [--n 4096] [--levels 2]
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import wavelets as W  # noqa: E402
from srvq import unpack_image_tokens  # noqa: E402   (read-only use: the bit unpack)

DEFAULT_NPZ = [
    pathlib.Path("data/tinystories_img/pairs_200k_v2.npz"),
    pathlib.Path("/mnt/dash-crystal-fs/attn_demo-data/pairs_200k_v2.npz"),
]
KS = (8, 16, 32, 64, 128, 256, 512, 1024, 1920, 3840)


def topk_energy_fraction(coeffs: torch.Tensor, ks) -> np.ndarray:
    """[N, H, W] -> [len(ks)] mean over N of (energy in the k largest |coeff|) / total.

    Per-image normalisation, then averaged, so a blank-ish page and a dense page count
    equally; a total-energy-weighted average would be a report about the densest pages."""
    flat = coeffs.reshape(coeffs.shape[0], -1).double() ** 2
    srt, _ = torch.sort(flat, dim=-1, descending=True)
    cum = torch.cumsum(srt, dim=-1)
    tot = cum[:, -1:].clamp_min(1e-30)
    return np.array([float((cum[:, min(k, cum.shape[1]) - 1:min(k, cum.shape[1])] / tot).mean())
                     for k in ks])


def round_energy_shares(bands: W.Subbands) -> np.ndarray:
    """mean over images of (energy in round r) / (total energy), r = 0..levels."""
    tot = sum(float((t.double() ** 2).sum()) for t in bands.tensors())
    return np.array([sum(float((t.double() ** 2).sum()) for t in bands.round_tensors(r)) / tot
                     for r in range(bands.n_rounds)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=pathlib.Path, default=None)
    ap.add_argument("--n", type=int, default=4096, help="pages per typeface")
    ap.add_argument("--levels", type=int, default=2)
    ap.add_argument("--json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    path = args.npz or next((p for p in DEFAULT_NPZ if p.exists()), None)
    if path is None or not path.exists():
        raise SystemExit(f"no corpus; pass --npz (looked at {DEFAULT_NPZ})")
    d = np.load(path)
    fam_names = [str(s) for s in d["font_family_names"]]
    fam_id = d["font_family"]
    print(f"corpus {path}  N={len(fam_id)}  typefaces={fam_names}  levels={args.levels}")

    report = {"npz": str(path), "levels": args.levels, "n_per_typeface": args.n,
              "typefaces": fam_names, "compaction": {}, "round_shares": {},
              "roundtrip": {}, "ks": list(KS)}

    # ---- round-trip at full support, on the real rasters ------------------------------
    idx = np.arange(min(4096, len(fam_id)))
    bits_i = unpack_image_tokens(torch.from_numpy(d["img_tokens"][idx].astype(np.int64)))
    raster_int = bits_i.to(torch.int64)
    for fam in W.FAMILIES:
        row = {}
        if fam != "cdf97":
            b = W.wavedec2(raster_int, fam, args.levels)
            row["int64_exact"] = bool(torch.equal(W.waverec2(b), raster_int))
        for dt, nm in ((torch.float32, "float32"), (torch.float64, "float64")):
            x = raster_int.to(dt)
            b = W.wavedec2(x, fam, args.levels)
            e = (W.waverec2(b) - x).abs()
            row[nm + "_max_abs"] = float(e.max())
            row[nm + "_rms"] = float((e.double() ** 2).mean().sqrt())
        report["roundtrip"][fam] = row
        print(f"  round-trip {fam:6s} {row}")

    # ---- compaction + round shares, per typeface --------------------------------------
    groups = {nm: np.flatnonzero(fam_id == i)[: args.n] for i, nm in enumerate(fam_names)}
    groups["ALL"] = np.concatenate([v for v in groups.values()])
    groups["computer_modern"] = np.concatenate(
        [np.flatnonzero(fam_id == i)[: args.n] for i, nm in enumerate(fam_names)
         if nm != "tall"])

    for gname, gidx in groups.items():
        bits = unpack_image_tokens(
            torch.from_numpy(d["img_tokens"][np.sort(gidx)].astype(np.int64))).double()
        print(f"\n== {gname}  (n={len(gidx)}, mean ink {float(bits.mean()):.4f})")
        report["compaction"].setdefault(gname, {})
        report["round_shares"].setdefault(gname, {})
        ident = topk_energy_fraction(bits, KS)
        report["compaction"][gname]["identity"] = ident.tolist()
        print("   %-10s" % "identity", " ".join("%.4f" % v for v in ident))
        for fam in W.FAMILIES:
            b = W.wavedec2(bits, fam, args.levels)
            c = W.to_mallat(b)
            f = topk_energy_fraction(c, KS)
            report["compaction"][gname][fam] = f.tolist()
            sh = round_energy_shares(b)
            report["round_shares"][gname][fam] = sh.tolist()
            print("   %-10s" % fam, " ".join("%.4f" % v for v in f),
                  "| round shares", " ".join("%.4f" % v for v in sh))

    print("\nk =", KS, " (3840 = every coefficient)")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
        print("wrote", args.json)


if __name__ == "__main__":
    main()
