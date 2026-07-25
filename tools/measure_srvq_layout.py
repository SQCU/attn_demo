"""measure the raster/glyph statistics that CHOOSE the srvq code layout.

    uv run python tools/measure_srvq_layout.py --npz /path/to/pairs_200k_v2.npz

This is the provenance of the tiling claim in srvq.py's header. Nothing here trains
anything; it is arithmetic over the corpus, so it is exact and portable, and the claim it
supports is falsifiable by rerunning it.

THE QUESTION.  The raster is 128x30, 1 bit per pixel, and a tiling has to be chosen for the
support tokens and the reconstruction targets. Roughly a quarter of the corpus is a
synthesized `tall` typeface whose glyphs are long and thin; the other three quarters are
Computer Modern at about 1:1. A tiling fitted to either family's glyph geometry is exactly
the assumption this corpus exists to break, so the choice has to be made on a measurement
rather than on habit.

THE CONFOUND, AND WHY THE OBVIOUS MEASUREMENT IS THE WRONG ONE.  The first thing one
reaches for is per-tile entropy by family, and it does not answer the question: `tall` pages
carry ~3x the ink of the Computer Modern pages and are 90% clipped, so tall tiles are denser
under EVERY tiling. That is a property of the corpus, not a defect of a tiling, and it makes
every tiling look family-biased in the same direction. `--entropy` prints that table anyway,
because knowing it is confounded is worth more than not having seen it.

THE MEASUREMENT THAT DOES ANSWER IT.  The tiling-specific defect is purely geometric: a tile
whose ASPECT matches one family's glyph aspect swallows that family's glyphs whole while
shredding the other family's across tile boundaries. That is measurable directly and it does
not depend on how much ink a page happens to have:

    tiles_per_cc   mean number of tiles a connected component's bounding box touches

A tiling is family-neutral when the RATIO of that between `tall` and the Computer Modern
mean is near 1. See the module header of srvq.py for the resulting table and the choice.
"""
import argparse
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from srvq import IMG_TOKEN_OFFSET, PAGE_H, PAGE_W, ROW_BYTES

# 4-connected, i.e. diagonal touches are separate components. A glyph stem and its serif
# meet edge-on in these rasters; 8-connectivity would merge unrelated ink across a diagonal
# and understate the shredding this script is trying to measure.
STRUCT = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])

# every tiling that divides 30x128, plus the ones a reader will want to see refuted.
CANDIDATES = [(30, 1), (30, 2), (30, 4), (30, 8), (15, 2), (15, 4), (15, 8), (15, 16),
              (10, 2), (10, 4), (10, 8), (10, 16), (6, 2), (6, 4), (6, 8), (6, 16),
              (5, 1), (5, 2), (5, 4), (5, 8), (5, 16), (3, 1), (3, 2), (3, 4), (3, 8),
              (2, 1), (2, 2), (2, 4), (2, 8), (2, 16), (1, 4), (1, 8)]


def unpack(img):
    """[N, >=480] token rows -> [N, 30, 128] uint8 bits. the analytic packing srvq replaces."""
    b = np.asarray(img)[:, :PAGE_H * ROW_BYTES].astype(np.int32) - IMG_TOKEN_OFFSET
    assert b.min() >= 0 and b.max() <= 255, (b.min(), b.max())
    return np.unpackbits(b.astype(np.uint8).reshape(-1, PAGE_H, ROW_BYTES), axis=2)


def component_boxes(bits):
    """[N,30,128] -> [M,4] int (r0, r1, c0, c1) bounding boxes of every component."""
    boxes = []
    for b in bits:
        lab, n = ndimage.label(b, structure=STRUCT)
        if n == 0:
            continue
        for sl in ndimage.find_objects(lab):
            boxes.append((sl[0].start, sl[0].stop, sl[1].start, sl[1].stop))
    return np.array(boxes, dtype=np.int64).reshape(-1, 4)


def tiles_touched(boxes, th, tw):
    r0, r1, c0, c1 = boxes.T
    return (((r1 - 1) // th - r0 // th + 1) * ((c1 - 1) // tw - c0 // tw + 1))


def tile_entropy(bits, th, tw):
    """(H_tile bits, bits/pixel, distinct patterns seen). CONFOUNDED by ink density -- see
    the module docstring. Saturates when the tile is large: with n*ntok samples and more
    distinct patterns than that, the estimate is a floor, not the entropy."""
    n = bits.shape[0]
    t = bits.reshape(n, PAGE_H // th, th, PAGE_W // tw, tw).transpose(0, 1, 3, 2, 4)
    t = t.reshape(-1, th * tw)
    npix = th * tw
    if npix <= 24:
        keys = (t.astype(np.uint64) * (1 << np.arange(npix, dtype=np.uint64))).sum(1)
    else:
        keys = np.zeros(len(t), dtype=np.uint64)
        for j in range(npix):
            keys = keys * np.uint64(1000003) + t[:, j].astype(np.uint64)
    _, counts = np.unique(keys, return_counts=True)
    p = counts / counts.sum()
    h = float(-(p * np.log2(p)).sum())
    return h, h / npix, int(len(counts)), int(t.shape[0] // n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="/mnt/dash-crystal-fs/attn_demo-data/pairs_200k_v2.npz")
    ap.add_argument("--per-family", type=int, default=3000,
                    help="rasters sampled per family for the component statistics")
    ap.add_argument("--entropy", action="store_true",
                    help="also print the confounded per-tile entropy table")
    args = ap.parse_args()

    d = np.load(args.npz)
    fam = d["font_family"]
    names = [str(x) for x in d["font_family_names"]]
    img = d["img_tokens"]
    cm = [n for n in names if n != "tall"]
    rng = np.random.default_rng(1)

    # --- corpus-level facts, from the recorded per-document measurements -----------------
    print(f"{args.npz}: {len(img)} pages, families {names}")
    ink, nl, nir, lir = (d["ink_fraction"], d["n_lines"], d["n_ink_rows"], d["last_ink_row"])
    print(f"\n{'family':6s} {'pages':>7s} {'ink_frac':>9s} {'n_lines':>8s} "
          f"{'n_ink_rows':>11s} {'clipped':>8s}")
    for i, nm in enumerate(names):
        m = fam == i
        print(f"{nm:6s} {int(m.sum()):7d} {ink[m].mean():9.4f} {nl[m].mean():8.2f} "
              f"{nir[m].mean():11.1f} {float((lir[m] == 29).mean()):8.3f}")

    # --- glyph geometry -------------------------------------------------------------------
    boxes, sub = {}, {}
    for i, nm in enumerate(names):
        idx = rng.choice(np.flatnonzero(fam == i), args.per_family, replace=False)
        sub[nm] = unpack(img[idx])
        boxes[nm] = component_boxes(sub[nm])
    print(f"\nconnected components (4-connected), {args.per_family} rasters/family:")
    print(f"{'family':6s} {'ncc':>8s} {'per_page':>9s} {'h_med':>6s} {'w_med':>6s} "
          f"{'ar_med':>7s} {'ar_p90':>7s} {'ar_max':>7s}")
    for nm in names:
        h = boxes[nm][:, 1] - boxes[nm][:, 0]
        w = boxes[nm][:, 3] - boxes[nm][:, 2]
        ar = h / np.maximum(w, 1)
        print(f"{nm:6s} {len(h):8d} {len(h)/args.per_family:9.1f} {np.median(h):6.0f} "
              f"{np.median(w):6.0f} {np.median(ar):7.2f} {np.percentile(ar, 90):7.2f} "
              f"{ar.max():7.1f}")

    # --- THE measurement --------------------------------------------------------------------
    print("\ngeometric family-neutrality: mean tiles touched per connected component.")
    print("ratio = tall / mean(" + ",".join(cm) + ").  1.00 = neutral; >1 = the tiling "
          "shreds tall glyphs more.")
    print(f"\n{'tile':>8s} {'ntok':>5s} {'bits/tok':>9s} "
          + " ".join(f"{nm:>7s}" for nm in names) + f" {'ratio':>7s}")
    rows = []
    for th, tw in CANDIDATES:
        if PAGE_H % th or PAGE_W % tw:
            continue
        tpc = [float(tiles_touched(boxes[nm], th, tw).mean()) for nm in names]
        cm_mean = float(np.mean([v for v, nm in zip(tpc, names) if nm != "tall"]))
        tall = [v for v, nm in zip(tpc, names) if nm == "tall"][0]
        ratio = tall / cm_mean
        ntok = (PAGE_H // th) * (PAGE_W // tw)
        rows.append(((th, tw), ntok, th * tw, cm_mean, tall, ratio))
        print(f"{th:3d}x{tw:<4d} {ntok:5d} {th*tw:9d} "
              + " ".join(f"{v:7.2f}" for v in tpc) + f" {ratio:7.2f}")

    print("\nranked by |log(ratio)| -- the family-neutral tilings, best first:")
    for t, ntok, bpt, cm_mean, tall, ratio in sorted(rows, key=lambda r: abs(np.log(r[5]))):
        print(f"  {t[0]:3d}x{t[1]:<3d} ntok={ntok:4d} bits/tok={bpt:3d} "
              f"cm={cm_mean:5.2f} tall={tall:5.2f} ratio={ratio:5.2f}")

    if args.entropy:
        print("\n[CONFOUNDED -- see the module docstring] per-tile entropy by family:")
        print(f"{'tile':>8s} {'ntok':>5s} " + " ".join(f"{nm:>22s}" for nm in names))
        for th, tw in CANDIDATES:
            if PAGE_H % th or PAGE_W % tw:
                continue
            cells, ntok = [], None
            for nm in names:
                h, bpp, ndist, ntok = tile_entropy(sub[nm], th, tw)
                cells.append((h, bpp, ndist))
            print(f"{th:3d}x{tw:<4d} {ntok:5d} "
                  + " ".join(f"{c[0]:7.3f} {c[1]:5.3f} {c[2]:7d}" for c in cells))
        print("\nsum of per-tile marginal entropies (an UPPER bound on the raster's joint "
              "entropy; trust only the rows whose distinct-pattern count is well below "
              "rasters*ntok):")
        for th, tw in CANDIDATES:
            if PAGE_H % th or PAGE_W % tw:
                continue
            tot, ntok = [], None
            for nm in names:
                h, _bpp, _nd, ntok = tile_entropy(sub[nm], th, tw)
                tot.append(ntok * h)
            print(f"  {th:3d}x{tw:<3d} ntok={ntok:5d}  "
                  + " ".join(f"{nm}={v:7.0f}b" for nm, v in zip(names, tot)))


if __name__ == "__main__":
    main()
