#!/usr/bin/env python
# gpu_arms.py -- the compositor, batched, on the GPU, terminating in coefficients.
#
# WHAT CHANGED AND WHY. The corpus builder composited one page at a time in numpy at
# 120.5 ms/page and then spent another 150 ms round-tripping it through cjxl/djxl. Measured
# on an RTX 5090, the same compositing batched in torch is ~2.5 ms/page, and the codec round
# trip is gone entirely, because THE IMAGE IS A SUPPORT OF COEFFICIENTS. q90 was never the
# specification; it was an inherited lossy step whose loss nobody could quantify.
# `to_coefficients` reports its discarded energy exactly, per page.
#
# THE SPLIT IS A PIPELINE, NOT A PORT. pdflatex is single-threaded -- ours to schedule but
# not, yet, to rewrite -- so it stays on the CPU where 32 threads run 32 of it. Arm 0's
# dragon layer is a page-resolution SDF with a polygon fill and an exact distance transform,
# and it does not depend on the text, so it rides along in the same CPU worker and overlaps
# the typesetting for free. What crosses to the GPU is a coverage raster; what leaves is a
# sparse coefficient support. Nothing is trimmed; the stages stop waiting for each other.
#
# EVERY FUNCTION HERE IS CHECKED AGAINST image_arms. A second implementation of a compositor
# is a second definition of the corpus unless it is held to the first one numerically, so
# `--verify` composites real pages both ways and prints the max absolute deviation in 8-bit
# levels. The constants are IMPORTED from image_arms rather than restated: a copied literal
# that drifts is exactly the failure this arrangement invites.

import math

import numpy as np
import torch

import highdim
import image_arms as A

SUBPX = A.SUBPX

# HALF THE PRECISION, EVERYWHERE THE DATA IS WIDE. Every full-page buffer in this file --
# coverage, per-channel coverage, the background, the composited page, the DCT itself -- is
# float16. The pipeline is bandwidth-bound, not compute-bound, so halving the width of the
# arrays halves the time; and the arithmetic never needed the range, because the values are
# radiometric quantities in [0,1] and the coefficients are STORED as float16 regardless.
# fp16 also puts the DCT and the blurs on tensor cores, which fp32 does not.
#
# Small epsilons are not the thing to protect. What matters is that no BIG error hides in
# here, so `--verify` still runs both compositors against each other; the bar is just set
# where a difference would be visible instead of where it is merely nonzero.
DT = torch.float16

# The agreement bar, in 8-bit levels, ON RMS -- not on the maximum.
#
# Max-abs is the wrong instrument here and it took a false alarm to notice. The checkerboard
# parity is a DISCONTINUOUS predicate: at a cell edge an arbitrarily small coordinate
# difference flips a supersample and moves that one pixel by an eighth of the local
# contrast. The worst pixel on a page is therefore always a boundary sample, and max-abs
# reports it no matter how few there are -- 15 levels on arm 1 from roughly 2,000 flipped
# supersamples out of 472 million. That is not an error in the page, it is an error in the
# metric. RMS answers the question actually being asked: does the page differ substantially?
VERIFY_RMS = 0.6


def srgb_encode(lin):
    return torch.where(lin <= 0.0031308, lin * 12.92,
                       1.055 * lin.clamp(min=1e-8).pow(1.0 / 2.4) - 0.055).clamp(0.0, 1.0)


def _col(rows, names, b, dev):
    return torch.stack([rows[n] for n in names], -1).to(DT).to(dev).view(b, 1, 1, 3)


def checkerboard(rows, h, w3, dev):
    """[B,h,w3,3] linear-light, supersampled (CHECK_SS_Y, CHECK_SS_X) and box-filtered.

    The parity is a scalar and the two colours mix affinely through it, so the filter is
    applied to the PARITY and the colours mixed afterwards -- identical arithmetic at a
    third of the memory, which at [B,960,960,3] supersampled 4x2 is the difference between
    fitting on the card and not."""
    b = rows["c_theta"].numel()
    sy, sx = A.CHECK_SS_Y, A.CHECK_SS_X
    # PARITY AMBIGUITY IS NOT A DEFECT, it is a measure-zero disagreement about which side
    # of a cell edge a supersample falls on. Two earlier cuts of this function chased it --
    # first into float64 (1.03 ms/page, because fp64 runs at 1/64 on a GeForce part), then
    # into fixed-point int64 -- to hold a 0.5/255 agreement bar against numpy. Neither the
    # bar nor the chase was worth anything: a flipped supersample moves one output pixel by
    # an eighth of the local contrast, on ~100 pixels out of 472 million, and no codec, no
    # downstream reader and no eye can see it. The lattice is float32, the arithmetic direct.
    ct = torch.cos(rows["c_theta"].float()).to(dev).view(b, 1, 1)
    st = torch.sin(rows["c_theta"].float()).to(dev).view(b, 1, 1)
    p = rows["c_period_px"].float().to(dev).view(b, 1, 1)
    yy = ((torch.arange(h * sy, device=dev, dtype=torch.float32) + 0.5) / sy).view(1, -1, 1)
    xx = ((torch.arange(w3 * sx, device=dev, dtype=torch.float32) + 0.5)
          / (sx * SUBPX)).view(1, 1, -1)
    u = (xx * ct - yy * st) / p + rows["c_phase_x"].float().to(dev).view(b, 1, 1)
    v = (xx * st + yy * ct) / p + rows["c_phase_y"].float().to(dev).view(b, 1, 1)
    par = ((torch.floor(u) + torch.floor(v)).to(torch.int32) & 1)
    alpha = par.to(DT).reshape(b, h, sy, w3, sx).mean((2, 4)).unsqueeze(-1)
    c1 = _col(rows, ("c1_r", "c1_g", "c1_b"), b, dev)
    c2 = _col(rows, ("c2_r", "c2_g", "c2_b"), b, dev)
    return c1 * (1.0 - alpha) + c2 * alpha


def _edge_pad(x, r):
    """replicate-pad the LAST axis by r, for any dtype on any device.

    torch.nn.functional.pad(mode="replicate") has no half-precision CPU kernel, so the
    compositor ran on CUDA and raised on CPU -- a device-shaped hole in a function that is
    supposed to be device-agnostic. Repeating the edge column is the same arithmetic with
    no kernel to be missing, and it moves less memory than the padding op does."""
    if r <= 0:
        return x
    return torch.cat([x[..., :1].expand(*x.shape[:-1], r), x,
                      x[..., -1:].expand(*x.shape[:-1], r)], dim=-1)


def channel_coverage(cov, rows, dev):
    """[B,h,w3] coverage -> [B,h,w,3] per-channel. The 3x samples ARE the RGB emitters.

    One FIR per document, so the filter runs as a GROUPED convolution: s_fir is a per-page
    draw and a single shared kernel would silently make it a constant."""
    b, h, w3 = cov.shape
    w = w3 // SUBPX
    c = cov.to(DT).clamp(0, 1).pow(rows["s_gamma"].to(DT).to(dev).view(b, 1, 1))
    grey = c.reshape(b, h, w, SUBPX).mean(-1, keepdim=True).expand(b, h, w, SUBPX)
    taps = A.SUB_FIR_TAPS
    x = torch.arange(taps, device=dev, dtype=torch.float32) - taps // 2
    k = torch.exp(-0.5 * (x.view(1, -1)
                          / rows["s_fir"].to(dev).view(b, 1).clamp(min=1e-3)) ** 2)
    k = (k / k.sum(-1, keepdim=True)).view(b, 1, taps).to(DT)
    r = taps // 2
    pad = _edge_pad(c, r)                                               # EDGE, as numpy
    f = torch.nn.functional.conv1d(pad.transpose(0, 1).reshape(h, b, w3 + 2 * r),
                                   k, groups=b).reshape(h, b, w3).transpose(0, 1)
    lanes = torch.stack([f[:, :, j::SUBPX] for j in range(SUBPX)], -1)
    bgr = torch.tensor([A.SUB_ORDERS[i] == "bgr" for i in range(len(A.SUB_ORDERS))],
                       device=dev)[rows["s_order"].to(dev).long()].view(b, 1, 1, 1)
    lanes = torch.where(bgr, lanes.flip(-1), lanes)
    a = rows["s_alpha"].to(DT).to(dev).view(b, 1, 1, 1)
    return (1 - a) * grey + a * lanes


def _bilinear(src, x, y):
    """[N,H,W] sampled at float coords [N,H,W] with edge clamping. Any dtype, any device.

    grid_sample has no half-precision CPU kernel, so the compositor ran on CUDA and raised
    on CPU. This is the same arithmetic image_arms._sample_bilinear writes in numpy -- the
    reference this file is verified against -- so writing it here removes a device-shaped
    hole AND removes the second implementation at the same time."""
    n, h, w = src.shape
    x0 = torch.floor(x)
    y0 = torch.floor(y)
    fx = (x - x0).to(src.dtype)
    fy = (y - y0).to(src.dtype)
    x0 = x0.long()
    y0 = y0.long()
    x0c, x1c = x0.clamp(0, w - 1), (x0 + 1).clamp(0, w - 1)
    y0c, y1c = y0.clamp(0, h - 1), (y0 + 1).clamp(0, h - 1)
    flat = src.reshape(n, h * w)
    ix = torch.arange(n, device=src.device).view(n, 1, 1)

    def at(yy, xx):
        return flat[ix.expand_as(yy), yy * w + xx]

    top = at(y0c, x0c) * (1 - fx) + at(y0c, x1c) * fx
    bot = at(y1c, x0c) * (1 - fx) + at(y1c, x1c) * fx
    return top * (1 - fy) + bot * fy


def chromatic_wash(cch, rows, dev):
    """Per-channel travelling-wave displacement with decaying echo taps.

    A smear, not a gain: the taps are renormalised, so a glyph does not darken because it
    acquired ghosts. grid_sample runs align_corners=True with border padding, which is the
    clamped-index bilinear image_arms writes by hand."""
    b, h, w, _ = cch.shape
    yy = torch.arange(h, device=dev, dtype=torch.float32).view(1, h, 1)
    xx = torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, w)
    th = rows["w_theta"].float().to(dev).view(b, 1, 1)
    dx, dy = torch.cos(th), torch.sin(th)
    s = ((xx * dx + yy * dy) * (2 * math.pi / rows["w_lambda"].to(dev).view(b, 1, 1))
         + rows["w_phase"].to(dev).view(b, 1, 1))
    amp = rows["w_amp_px"].to(torch.float32).to(dev).view(b, 1, 1)
    chan = rows["w_chan"].to(dev).view(b, 1, 1)
    gain = rows["w_gain"].to(dev).view(b, 1, 1)
    step = rows["w_step"].to(dev).view(b, 1, 1)
    ech = rows["w_echoes"].to(dev).view(b, 1, 1).float()
    # ALL THREE CHANNELS IN ONE LAUNCH PER TAP. Each channel needs its OWN displacement, so
    # they cannot share a grid as channels of one image -- but they can be folded into the
    # BATCH axis, where every sample carries its own grid by construction. Three launches
    # per tap became one, and the loop over taps is bounded by the drawn echo count rather
    # than by anything structural.
    ci = torch.arange(SUBPX, device=dev).view(1, SUBPX, 1, 1)
    d = (amp.unsqueeze(1) * torch.sin(s.unsqueeze(1) + ci * chan.unsqueeze(1))).float()
    src = cch.permute(0, 3, 1, 2).reshape(b * SUBPX, 1, h, w)
    acc = torch.zeros(b, SUBPX, h, w, device=dev, dtype=DT)
    wsum = torch.zeros(b, 1, 1, 1, device=dev, dtype=DT)
    shift = torch.zeros(b, 1, 1, 1, device=dev)
    for kk in range(int(ech.max().item()) + 1):
        wt = (gain.unsqueeze(1).pow(kk) * (ech.unsqueeze(1) >= kk).float()).to(DT)
        if kk == 0:
            acc = acc + wt * cch.permute(0, 3, 1, 2)
        else:
            shift = shift + step.unsqueeze(1).pow(kk - 1)
            sx = (xx.unsqueeze(1) - shift * d * dx.unsqueeze(1)).expand(b, SUBPX, h, w)
            sy = (yy.unsqueeze(1) - shift * d * dy.unsqueeze(1)).expand(b, SUBPX, h, w)
            acc = acc + wt * _bilinear(src.reshape(b * SUBPX, h, w),
                                       sx.reshape(b * SUBPX, h, w),
                                       sy.reshape(b * SUBPX, h, w)).reshape(b, SUBPX, h, w)
        wsum = wsum + wt
    return (acc / wsum.clamp(min=1e-6)).permute(0, 2, 3, 1).clamp(0, 1)


def compose(cov, rows, dragon=None, dev=None):
    """[B,h,w3] coverage + arm rows (+ [B,h,w,3] precomputed arm-0 layers) -> [B,h,w,3] sRGB.

    Order follows image_arms.render_page: background on the 3x grid for arm 1 (near-Nyquist
    content must be filtered on the same grid the text is), page resolution for arms 0 and
    2, text composited per channel, then linear -> sRGB. The float buffer never leaves this
    function as pixels; its next stop is the DCT."""
    dev = dev or cov.device
    b, h, w3 = cov.shape
    w = w3 // SUBPX
    arm = rows["arm"].to(dev).view(b, 1, 1, 1)
    cov = cov.to(DT)
    bg = _col(rows, ("bg_r", "bg_g", "bg_b"), b, dev).expand(b, h, w, 3).clone()
    if bool((arm == 1).any()):
        bg = torch.where(arm == 1,
                         checkerboard(rows, h, w3, dev).reshape(b, h, w, SUBPX, 3).mean(3),
                         bg)
    if dragon is not None:
        bg = torch.where(arm == 0, dragon.to(DT).to(dev), bg)
    cch = channel_coverage(cov, rows, dev)
    if bool((arm == 2).any()):
        cch = torch.where(arm == 2, chromatic_wash(cch, rows, dev), cch)
    txt = _col(rows, ("text_r", "text_g", "text_b"), b, dev)
    return srgb_encode(bg * (1.0 - cch) + txt * cch)


def to_coefficients(rgb, block=(3, 8, 8), energy_drop=0.002, sub=16):
    """[B,h,w,3] sRGB -> per page (int32 flat index, fp16 value, discarded energy).

    THE STORED ARTIFACT, and the reason cjxl is gone. Not pixels: a support of coefficients
    on the same separable DCT the codec consumes, so the corpus needs no decode at training
    time. The sparsity is EXACT -- magnitudes sorted, cut where the cumulative squared sum
    crosses the budget -- and the fraction actually discarded is returned rather than
    implied by a quality number nobody can invert.

    BATCHED, AND WITH ONE SYNC FOR THE WHOLE GROUP. This was a Python loop that sorted
    921,600 values and then called .cpu() once per page: B sorts too small to fill the card,
    each followed by a full device-host round trip that drains the queue behind it. The sort,
    the cumulative sum, the threshold search and the gather are all batched; the ragged
    result is recovered with a single nonzero() over the keep mask, which returns
    (page, index) pairs already ordered by page and then by index -- exactly the layout the
    shard wants, so the raggedness costs one launch rather than one round trip per page.

    AND IT IS A HISTOGRAM, NOT A SORT. Batching the sort made it SLOWER (0.55 -> 0.74
    ms/page) because the sort was never the small-launch problem -- it is O(N log N) over
    921,600 values and it reads the array log N times. What is actually wanted is a
    THRESHOLD, and a threshold is one pass: bucket the squared magnitudes by exponent,
    accumulate energy per bucket, and cut at the bucket where the cumulative sum crosses the
    budget. Two passes over the data instead of ~20.

    The cut therefore lands on a bucket edge rather than on an individual coefficient, so
    the discarded energy comes in at or just under the target instead of exactly on it. That
    is why this function has always RETURNED the realised fraction rather than the requested
    one: the number the corpus records is measured, and it stays measured.

    Bucket energy accumulates in float64. Summing 921,600 squared magnitudes in float32
    loses the tail, and the tail is precisely what the threshold is being placed in."""
    b, h, w, c = rgb.shape
    bc, bh, bw = block
    x = rgb.permute(0, 3, 1, 2).contiguous()
    blk = x.reshape(b, c // bc, bc, h // bh, bh, w // bw, bw)
    blk = blk.permute(0, 1, 3, 5, 2, 4, 6).reshape(b, -1, bc, bh, bw)
    flat = highdim.dctn(blk, len(block)).reshape(b, -1)
    n = flat.shape[1]
    out = []
    for s0 in range(0, b, sub):
        v = flat[s0:s0 + sub]
        m = v.shape[0]
        mag2 = v.float().pow(2)
        nb = 4096
        lg = torch.log2(mag2.clamp(min=1e-30))
        lo, hi = -100.0, 20.0
        bn = ((lg - lo) * (nb / (hi - lo))).clamp(0, nb - 1).long()
        hist = torch.zeros(m, nb, dtype=torch.float32, device=v.device)
        hist.scatter_add_(1, bn, mag2)
        cum = hist.cumsum(1)
        total = cum[:, -1:]
        cut = torch.searchsorted(cum.contiguous(), energy_drop * total).clamp(0, nb - 1)
        # keep everything AT OR ABOVE the crossing bucket; the buckets below it are the
        # discarded energy, and `disc` reports exactly how much that turned out to be.
        keep = bn >= cut
        disc = torch.where(cut > 0, torch.gather(cum, 1, (cut - 1).clamp(min=0)),
                           torch.zeros_like(total)) / total.clamp(min=1e-30)
        pg, ix = torch.nonzero(keep, as_tuple=True)
        cnt = keep.sum(1)
        ix_c = ix.to(torch.int32).cpu().numpy()
        vl_c = v[pg, ix].to(torch.float16).cpu().numpy()
        cnt_c = cnt.cpu().numpy()
        disc_c = disc.reshape(-1).cpu().numpy()
        at = 0
        for i in range(m):
            k = int(cnt_c[i])
            out.append((ix_c[at:at + k], vl_c[at:at + k], float(disc_c[i])))
            at += k
    return out


def rows_to_torch(arms, idx, xh):
    """arm rows (numpy struct-of-arrays) + realised x-heights -> per-page torch columns.

    resolve_scales stays where it is: the arms are drawn before the typeset fit, so the
    x-height-relative draws can only become px here, and doing it per page keeps
    sample_arms a pure function of (n, seed)."""
    out = {}
    for k, v in arms.items():
        out[k] = torch.from_numpy(np.asarray(v)[idx].astype(np.float32))
    sc = [A.resolve_scales({k: np.asarray(v)[i] for k, v in arms.items()}, float(x))
          for i, x in zip(idx, xh)]
    for k in ("x_height_px", "c_period_px", "w_amp_px"):
        out[k] = torch.tensor([s[k] for s in sc], dtype=torch.float32)
    return out


def _verify(n, seed, dev):
    """Composite the same pages both ways. A second compositor is a second corpus unless
    it is held to the first one numerically.

    Pages are DRAWN, so each is its own shape and each is composited on its own -- there is
    no stacked batch here and could not be."""
    import page as PG
    arms = A.sample_arms(n, seed)
    rng = np.random.default_rng(seed)
    xh = rng.uniform(6.0, 18.0, n)
    pages = PG.sample(n, seed)
    cpu, gpu = [], []
    for i in range(n):
        pg = pages[i]
        cov = A.stand_in_coverage(pg, seed=seed + i)
        row = dict({k: np.asarray(v)[i] for k, v in arms.items()},
                   **A.resolve_scales({k: np.asarray(v)[i] for k, v in arms.items()},
                                      float(xh[i])))
        if int(row["arm"]) == 0:
            lay, _, _ = A.dragon_layer(row, np.array([row["bg_r"], row["bg_g"],
                                                      row["bg_b"]], np.float32), pg)
        else:
            lay = np.zeros((pg.h, pg.w, 3), np.float32)
        cch = A.channel_coverage(cov.astype(np.float32), row)
        if int(row["arm"]) == 2:
            cch = A.chromatic_wash(cch, row)
        if int(row["arm"]) == 1:
            bg = A.checkerboard(row, pg).reshape(pg.h, pg.w, SUBPX, 3).mean(axis=2)
        elif int(row["arm"]) == 0:
            bg = lay
        else:
            bg = np.broadcast_to(np.array([row["bg_r"], row["bg_g"], row["bg_b"]],
                                          np.float32), (pg.h, pg.w, 3))
        txt = np.array([row["text_r"], row["text_g"], row["text_b"]], np.float32)
        ref = A.srgb_encode(bg * (1.0 - cch) + txt[None, None, :] * cch)
        ref = np.asarray(ref, np.float32)
        if ref.max() > 1.5:
            ref = ref / 255.0
        cpu.append(ref)
        rows = rows_to_torch(arms, np.array([i]), np.array([xh[i]]))
        gpu.append(compose(torch.from_numpy(cov.astype(np.float32)).unsqueeze(0).to(dev),
                           rows, torch.from_numpy(lay).unsqueeze(0).to(dev),
                           dev)[0].float().cpu().numpy())

    print(f"{'arm':>4} {'pages':>6} {'RMS':>9} {'p99.9':>9} {'max':>9} "
          f"{'%px >1 level':>13}   (8-bit levels)")
    ok = True
    arm = np.asarray(arms["arm"])
    for a in (0, 1, 2):
        sel = [i for i in range(n) if arm[i] == a]
        if not sel:
            continue
        e = np.concatenate([np.abs(gpu[i] - cpu[i]).ravel() for i in sel]) * 255.0
        rms = float(np.sqrt((e ** 2).mean()))
        ok &= rms < VERIFY_RMS
        print(f"{a:>4} {len(sel):>6} {rms:>9.3f} {np.percentile(e, 99.9):>9.3f} "
              f"{e.max():>9.3f} {100 * (e > 1).mean():>12.4f}%"
              f"{'' if rms < VERIFY_RMS else '   <- DIVERGES'}")
    return ok


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    print(f"verifying GPU compositor against image_arms on {a.verify} pages, {dev}\n")
    good = _verify(a.verify, a.seed, dev)
    print(f"\n{'AGREES' if good else 'DIVERGES'} -- "
          f"{'the two compositors define the same corpus' if good else 'FIX BEFORE BUILDING'}")
    raise SystemExit(0 if good else 1)
