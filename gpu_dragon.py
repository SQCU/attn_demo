#!/usr/bin/env python
# gpu_dragon.py -- arm 0's layer on the GPU. Exact, batched, verified against image_arms.
#
# WHY THIS EXISTS. I claimed in gpu_arms.py that the dragon layer was "branchy, sequential
# work that a 5090 would run badly" and left it on the CPU. That was an assumption written
# as a justification, and then measured:
#
#     edt            57.2 ms/page   50.9%      exact euclidean distance transform
#     fill_polygon   35.5 ms/page   31.6%      even-odd scanline fill
#     varblur        17.1 ms/page   15.2%      5-level gaussian pyramid, interpolated
#     draw_polyline   1.5 ms/page    1.3%
#     ramp_lut        1.0 ms/page    0.9%
#     TOTAL         112.3 ms/page
#
# Every dominant term is data-parallel over pixels. Nothing here is branchy; the EDT's
# reputation for being sequential comes from Felzenszwalb's lower-envelope scan, and the
# lower envelope is only an O(n) trick for something whose O(n^2) definition is a min-plus
# reduction -- which is exactly the shape a GPU is built for. Computing it by brute force is
# EXACT, branch-free, and on a card the quadratic term is free.
#
# After this, stage 1 does LaTeX and nothing else, and the CPU ceiling is 32/0.071 = 450
# pages/s instead of 32/0.112 = 286.

import math
import os

import numpy as np
import torch

import image_arms as A

# FUSION. Every kernel below is memory-bound, not compute-bound -- the EDT's banded
# reduction reads 385 floats per output and `band + cost` materialised all of them before
# amin ever ran, which is 3 GB/page of traffic for 0.94 GB of useful reads. torch.compile
# fuses the add into the reduction so the band is never written at all. Guarded because a
# compile failure must degrade to the eager path, not to a dead build.
_COMPILE = os.environ.get("GPU_DRAGON_COMPILE", "1") != "0"


def _maybe_compile(fn):
    if not _COMPILE or not hasattr(torch, "compile"):
        return fn
    try:
        return torch.compile(fn, dynamic=True)
    except Exception:
        return fn


@_maybe_compile
def _band_min(band, cost):
    """min over the banded axis of (band + cost), fused: the sum is never materialised."""
    return (band + cost).amin(-1)


# THE WINDOW, AND WHY IT IS NOT AN APPROXIMATION IN ANY SENSE THAT MATTERS. The field is
# clip(-sdf/band, -1, 1) * exp(-(max(sdf,0)/reach)^2) with band <= DRAGON_BAND_HI and
# reach <= DRAGON_REACH_HI = 40 px. Inside the curve the ramp SATURATES at band <= 6 px, so
# any distance past that is already clamped to -1; outside, a distance of EDT_WINDOW px
# contributes exp(-(192/40)^2) = 1e-10, which is eleven orders below the 8-bit quantum the
# page is eventually written at and four below float32's resolution near 1. `edt` asserts
# the window dominates the draw rather than trusting these constants to stay put.
EDT_WINDOW = 192


def _edt1d(f, window=EDT_WINDOW, budget=1.2e8):
    """[M,N] -> squared EDT along axis 1, exact within `window` px. Batched min-plus.

    out[m,q] = min_j (q-j)^2 + f[m,j]. Felzenszwalb computes this in O(N) with a sequential
    scan and a data-dependent while loop -- 960 dependent steps, each too small to fill a
    5090. The definition is a min-plus reduction, which is the shape the card wants, so it
    runs as one wide banded reduction instead: |q-j| > window cannot win, because a
    contributor at that range is already past the point where the field responds."""
    m, n = f.shape
    dev = f.device
    off = torch.arange(-window, window + 1, device=dev, dtype=torch.float32)
    cost = off.pow(2)                                                # [2W+1]
    pad = torch.nn.functional.pad(f, (window, window), value=torch.finfo(f.dtype).max / 4)
    mc = max(1, int(budget // (n * off.numel())))
    out = torch.empty_like(f)
    for m0 in range(0, m, mc):
        # unfold is a view: the [rows, N, 2W+1] band never materialises as a copy.
        band = pad[m0:m0 + mc].unfold(1, off.numel(), 1)              # [rows, N, 2W+1]
        out[m0:m0 + mc] = _band_min(band, cost)
    return out


def edt(mask):
    """[B,H,W] bool -> exact euclidean distance (px) to the nearest True, per page."""
    b, h, w = mask.shape
    big = torch.finfo(torch.float32).max / 4
    f = torch.where(mask, torch.zeros((), device=mask.device),
                    torch.full((), big, device=mask.device)).float()
    f = _edt1d(f.reshape(b * h, w)).reshape(b, h, w)
    f = _edt1d(f.transpose(1, 2).reshape(b * w, h).contiguous()).reshape(b, w, h).transpose(1, 2)
    return f.clamp(min=0.0).sqrt()


def enclosed(curve):
    """[B,H,W] bool curve -> [B,H,W] bool: what a flood fill from the border cannot reach.

    Connected components, on the CPU, because the free space around an order-15 dragon is a
    maze: iterative label propagation on the card converges in O(geodesic diameter), which
    here is thousands of steps of a kernel too small to fill an SM. scipy does it in 1.64 ms
    in one pass. The mask crosses as packed bits, so the transfer is 37 KB a page.

    This replaces an even-odd scanline fill that ran entirely on the GPU and was wrong -- see
    image_arms.enclosed_region for the measurement. Being wrong faster is not an optimisation."""
    from scipy import ndimage
    c = curve.cpu().numpy()
    out = np.empty_like(c)
    for i in range(c.shape[0]):
        free = ~c[i]
        lab, _ = ndimage.label(free)
        frame = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        out[i] = free & ~np.isin(lab, frame[frame > 0])
    return torch.from_numpy(out).to(curve.device)


def rasterise(qs, h, w, dev, seg_budget=4e7):
    """[list of [S_i+1,2] point arrays] -> curve [B,H,W] bool.

    ONE LAUNCH FOR THE WHOLE BATCH, not one per page. Every page's segments go into a single
    buffer carrying a page id, so the polyline raster is one scatter over all 823,296
    segments of a 64-page batch at once. Run per page it cost 0.86 ms/page in launch
    overhead alone, because a single dragon does not fill a 5090.

    THE SAMPLING RATE IS BUCKETED, NOT SHARED. image_arms picks n per page from that page's
    longest segment. I first used one global n on the argument that oversampling only
    rewrites pixels it already wrote -- which is false: linspace(0,1,n) for a larger n is a
    different set of rationals, not a superset, so a denser sweep lands on pixels the
    reference skips. It cost 517 pixels on the first page I checked. n is a small integer,
    so pages are grouped BY n and each group is one launch: ~12 launches for any batch size
    instead of one per page, and the sample positions are the reference's exactly."""
    b = len(qs)
    ts = [torch.as_tensor(np.asarray(q), dtype=torch.float64, device=dev) for q in qs]
    # The polyline is OPEN and stays open. It used to also be closed, end back to start, to
    # give an even-odd fill something to be even-odd about; that chord was the artifact.
    oa = torch.cat([t[:-1] for t in ts])
    ob = torch.cat([t[1:] for t in ts])
    op = torch.cat([torch.full((t.shape[0] - 1,), i, dtype=torch.long, device=dev)
                    for i, t in enumerate(ts)])
    ns = [int(max(2, math.ceil(float((t[1:] - t[:-1]).abs().max())) + 1)) for t in ts]
    curve = torch.zeros(b * h * w, dtype=torch.bool, device=dev)
    for n in sorted(set(ns)):
        grp = torch.tensor([i for i, v in enumerate(ns) if v == n], device=dev)
        sel = torch.isin(op, grp)
        a_all, b_all, p_all = oa[sel], ob[sel], op[sel]
        tt = torch.linspace(0.0, 1.0, n, dtype=torch.float64, device=dev).view(1, n, 1)
        step = max(1, int(seg_budget // max(n * 2, 1)))
        for s0 in range(0, a_all.shape[0], step):
            a_, b_ = a_all[s0:s0 + step], b_all[s0:s0 + step]
            q = a_[:, None, :] * (1 - tt) + b_[:, None, :] * tt
            xi = torch.round(q[..., 0]).long()
            yi = torch.round(q[..., 1]).long()
            keep = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            pg = p_all[s0:s0 + step, None].expand_as(xi)
            curve[(pg[keep] * h + yi[keep]) * w + xi[keep]] = True

    return curve.reshape(b, h, w)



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


def _pyramid(a, sigmas):
    """[B,H,W] -> [B,L,H,W], every level in ONE horizontal and ONE vertical launch.

    The levels are stacked as OUTPUT CHANNELS of a single convolution rather than run as L
    separate ones. Kernels shorter than the widest are zero-padded to it, which is exact:
    a zero tap multiplies the replicate-padded margin by zero, so padding to R_max and
    padding to each level's own radius give the same result. Ten small launches on a
    [B,1,H,W] tensor measured 4.4e10 MAC/s on a card that does ~1e13; the arithmetic was
    never the problem, the shape was."""
    ks = [A.gauss_kernel(float(v)) for v in sigmas]
    r = max(k.size // 2 for k in ks)
    w = torch.zeros(len(ks), 1, 2 * r + 1, dtype=torch.float32, device=a.device)
    for i, k in enumerate(ks):
        o = r - k.size // 2
        w[i, 0, o:o + k.size] = torch.as_tensor(k, device=a.device)
    b, hh, ww = a.shape
    lz = len(ks)
    # HORIZONTAL as one big batch of 1D convolutions: [B*H, 1, W] -> [B*H, L, W]. A
    # [L,1,1,K] conv2d over [B,1,H,W] measured 2% of the card's fp32 rate; the arithmetic
    # was never the problem, the shape was. conv1d over B*H = 61,440 rows fills it.
    x = _edge_pad(a.reshape(b * hh, 1, ww), r)
    x = torch.nn.functional.conv1d(x, w).reshape(b, hh, lz, ww)
    # VERTICAL, likewise, with the level axis carried as conv groups so all L run at once.
    y = x.permute(0, 2, 3, 1).reshape(b, lz * ww, hh)                 # [B, L*W, H]
    y = _edge_pad(y, r)
    return _vconv(y, w, b, lz, ww, hh, r)


def _vconv(y, w, b, lz, ww, hh, r):
    """[B, L*W, H+2r] -> [B, L, H, W]. One grouped conv1d per level over all B*W columns."""
    out = []
    for i in range(lz):
        col = y[:, i * ww:(i + 1) * ww, :].reshape(b * ww, 1, hh + 2 * r)
        out.append(torch.nn.functional.conv1d(col, w[i:i + 1]).reshape(b, ww, hh))
    return torch.stack(out, 1).permute(0, 1, 3, 2).contiguous()


def varblur(a, sigma_map, sigmas):
    """[B,H,W] blurred at each level and interpolated in log2(sigma) by sigma_map."""
    s = torch.as_tensor(np.asarray(sigmas, np.float32), device=a.device)
    levels = _pyramid(a, [float(v) for v in s]).permute(1, 0, 2, 3)   # [L,B,H,W]
    lg = torch.log2(s.clamp(min=1e-3))
    t = torch.log2(sigma_map.clamp(min=1e-3)).clamp(float(lg[0]), float(lg[-1]))
    i = (torch.searchsorted(lg.contiguous(), t.contiguous()) - 1).clamp(0, len(lg) - 2)
    wgt = (t - lg[i]) / (lg[i + 1] - lg[i]).clamp(min=1e-6)
    g = levels.permute(1, 2, 3, 0)                                   # [B,H,W,L]
    lo = torch.gather(g, -1, i.unsqueeze(-1)).squeeze(-1)
    hi = torch.gather(g, -1, (i + 1).unsqueeze(-1)).squeeze(-1)
    return lo * (1 - wgt) + hi * wgt


def dragon_masks(row, pg):
    """one arm row + its page -> (curve, enclosed) bool masks, on the CPU.

    THE GEOMETRY DOES NOT DEPEND ON THE TEXT. The curve is a function of the arm draw and
    the page shape alone, so this belongs in the stage-1 worker where 32 threads are already
    waiting on pdflatex -- not in the GPU consumer, where it was a device-to-host round trip
    in the middle of the one stage that is saturated. Connected components has no good GPU
    form here anyway: the free space around an order-15 dragon is a maze, so label
    propagation converges in O(geodesic diameter) -- thousands of steps of a kernel too
    small to fill an SM -- while scipy does it in one pass in 1.64 ms."""
    pts = A.dragon_points(int(row["d_order"]))
    p0 = pts - pts.mean(axis=0)
    th = float(row["d_theta"])
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        p0 = p0 @ rot.T
    if not np.isfinite(p0).all():
        raise FloatingPointError(f"dragon rotation non-finite (order={row['d_order']})")
    span = max(float(np.abs(p0).max()) * 2.0, 1e-6)
    q = (p0 / span * pg.short_side * float(row["d_scale"])
         + np.array([float(row["d_cx"]) * pg.w, float(row["d_cy"]) * pg.h]))
    curve = A._draw_polyline(q, pg.h, pg.w)
    if not curve.any():
        raise AssertionError("dragon curve missed the page entirely")
    return curve, A.enclosed_region(curve)


def dragon_field(rows, pg, dev, masks=None):
    """[list of resolved arm rows] -> [B,H,W] field in [-1,1], peak magnitude exactly 1.

    The per-page geometry (polyline, fill) is ragged -- different orders give different
    segment counts -- so it runs per page; the EDT and the varblur are uniform [B,H,W] and
    run batched, which is where the 74 ms of the 112 lives."""
    h, w = pg.h, pg.w
    if masks is not None:
        curve = torch.from_numpy(np.stack([m[0] for m in masks])).to(dev)
        inside = torch.from_numpy(np.stack([m[1] for m in masks])).to(dev)
    else:
        curve, inside = _rasterise_and_enclose(rows, pg, dev)
    d = edt(curve)
    sdf = torch.where(inside, -d, d)
    return _field_from_sdf(sdf, rows, dev)


def _rasterise_and_enclose(rows, pg, dev):
    h, w = pg.h, pg.w
    qs = []
    for row in rows:
        pts = A.dragon_points(int(row["d_order"]))
        p0 = pts - pts.mean(axis=0)
        th = float(row["d_theta"])
        rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            p0 = p0 @ rot.T
        if not np.isfinite(p0).all():
            raise FloatingPointError(f"dragon rotation non-finite (order={row['d_order']})")
        span = max(float(np.abs(p0).max()) * 2.0, 1e-6)
        q = (p0 / span * min(h, w) * float(row["d_scale"])
             + np.array([float(row["d_cx"]) * w, float(row["d_cy"]) * h]))
        qs.append(q)
    curve = rasterise(qs, h, w, dev)
    if not bool(curve.flatten(1).any(1).all()):
        raise AssertionError("a dragon curve missed the page entirely")
    return curve, enclosed(curve)


def _field_from_sdf(sdf, rows, dev):
    reach_hi = max(float(r["d_reach"]) for r in rows)
    if EDT_WINDOW < reach_hi * math.sqrt(math.log(1e7)):
        raise AssertionError(
            f"EDT window {EDT_WINDOW}px does not dominate the drawn halo (reach "
            f"{reach_hi:.1f}px); the truncation would be visible, so it is an error")
    band = torch.tensor([float(r["d_band"]) for r in rows], device=dev).view(-1, 1, 1)
    reach = torch.tensor([float(r["d_reach"]) for r in rows], device=dev).view(-1, 1, 1)
    s0 = torch.tensor([float(r["d_s0"]) for r in rows], device=dev).view(-1, 1, 1)
    sk = torch.tensor([float(r["d_sk"]) for r in rows], device=dev).view(-1, 1, 1)
    g = (-sdf / band).clamp(-1.0, 1.0) * torch.exp(-(sdf.clamp(min=0.0) / reach).pow(2))
    smap = (s0 + sk * sdf.abs()).clamp(0.0, A.DRAGON_SIGMA_MAX)
    f = varblur(g, smap, A.DRAGON_SIGMA_LEVELS)
    peak = f.abs().amax(dim=(1, 2), keepdim=True)
    if bool((peak < 1e-6).any()):
        raise AssertionError("dragon field is flat; the curve is on the page, so this is a bug")
    return f / peak


def dragon_layer(rows, bg_lin, pg, dev, masks=None):
    """-> ([B,H,W,3] linear layer, [B] occupancy, [B] min anchor contrast).

    The CIELAB ramp LUT is 1 ms/page of numpy over a [256,3] table and a gamut walk; it
    stays there, because moving a kilobyte of colour to the card to save a millisecond is
    the kind of port that costs more than it returns."""
    h, w = pg.h, pg.w
    f = dragon_field(rows, pg, dev, masks)
    b = len(rows)
    luts, cmin = [], []
    for row, bg in zip(rows, bg_lin):
        lut, _a, con = A.dragon_ramp_lut(row, bg)
        luts.append(torch.as_tensor(lut, device=dev))
        cmin.append(float(con.min()))
    lut = torch.stack(luts)                                          # [B,LUT,3]
    yy = torch.arange(h, dtype=torch.float32, device=dev).view(1, h, 1)
    xx = torch.arange(w, dtype=torch.float32, device=dev).view(1, 1, w)
    th = torch.tensor([float(r["d_ramp_theta"]) for r in rows], device=dev).view(b, 1, 1)
    lam = torch.tensor([float(r["d_ramp_lambda"]) for r in rows], device=dev).view(b, 1, 1)
    ph = torch.tensor([float(r["d_ramp_phase"]) for r in rows], device=dev).view(b, 1, 1)
    s = (xx * torch.cos(th) + yy * torch.sin(th)) * (2 * math.pi / lam) + ph
    idx = (0.5 + 0.5 * torch.sin(s)) * (A.DRAGON_LUT - 1)
    i0 = torch.floor(idx).long().clamp(0, A.DRAGON_LUT - 2)
    fr = (idx - i0).unsqueeze(-1)
    gi = i0.reshape(b, -1, 1).expand(b, h * w, 3)
    col = (torch.gather(lut, 1, gi) * (1 - fr.reshape(b, -1, 1))
           + torch.gather(lut, 1, gi + 1) * fr.reshape(b, -1, 1)).reshape(b, h, w, 3)
    bgt = torch.as_tensor(np.asarray(bg_lin, np.float32), device=dev).view(b, 1, 1, 3)
    a = f.abs().unsqueeze(-1)
    layer = bgt * (1 - a) + col * a
    q_bg = torch.round(255.0 * _srgb(bgt)).to(torch.int16)
    q_ly = torch.round(255.0 * _srgb(layer)).to(torch.int16)
    occ = ((q_ly - q_bg).abs().amax(-1) >= 1).float().mean(dim=(1, 2))
    return layer, occ, torch.tensor(cmin, device=dev)


def _srgb(lin):
    return torch.where(lin <= 0.0031308, lin * 12.92,
                       1.055 * lin.clamp(min=1e-8).pow(1.0 / 2.4) - 0.055).clamp(0.0, 1.0)


def _verify(n, seed, dev):
    import page as PG
    arms = A.sample_arms(n * 6, seed)
    sel = [i for i in range(n * 6) if arms["arm"][i] == 0][:n]
    pg = PG.NOMINAL
    rows = [dict({k: np.asarray(v)[i].item() for k, v in arms.items()},
                 **A.resolve_scales({k: np.asarray(v)[i] for k, v in arms.items()}, 12.0))
            for i in sel]
    bgs = [np.array([r["bg_r"], r["bg_g"], r["bg_b"]], np.float32) for r in rows]
    gl, gocc, gcon = dragon_layer(rows, bgs, pg, dev)
    gl = gl.cpu().numpy()
    worst_l, worst_o, worst_c = 0.0, 0.0, 0.0
    for j, (row, bg) in enumerate(zip(rows, bgs)):
        cl, co, cc = A.dragon_layer(row, bg, pg)
        worst_l = max(worst_l, float(np.abs(gl[j] - cl).max()))
        worst_o = max(worst_o, abs(float(gocc[j]) - co))
        worst_c = max(worst_c, abs(float(gcon[j]) - cc))
    print(f"  layer     max |dGPU-dCPU|  {worst_l:.3e}   ({worst_l * 255:.3f} 8-bit levels)")
    print(f"  occupancy max |dGPU-dCPU|  {worst_o:.3e}")
    print(f"  contrast  max |dGPU-dCPU|  {worst_c:.3e}")
    return worst_l * 255 < 0.51 and worst_o < 1e-3 and worst_c < 1e-4


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bench", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device(a.device)
    print(f"verifying GPU dragon layer against image_arms, {a.verify} pages on {dev}\n")
    good = _verify(a.verify, a.seed, dev)
    print(f"\n{'AGREES' if good else 'DIVERGES'}")
    if a.bench:
        arms = A.sample_arms(a.bench * 6, a.seed + 1)
        sel = [i for i in range(a.bench * 6) if arms["arm"][i] == 0][:a.bench]
        rows = [dict({k: np.asarray(v)[i].item() for k, v in arms.items()},
                     **A.resolve_scales({k: np.asarray(v)[i] for k, v in arms.items()},
                                        12.0)) for i in sel]
        bgs = [np.array([r["bg_r"], r["bg_g"], r["bg_b"]], np.float32) for r in rows]
        import page as PG2
        dragon_layer(rows[:1], bgs[:1], PG2.NOMINAL, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        dragon_layer(rows, bgs, PG2.NOMINAL, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        g = (time.time() - t) / len(rows)
        t = time.time()
        for r, bg in zip(rows, bgs):
            A.dragon_layer(r, bg, PG2.NOMINAL)
        c = (time.time() - t) / len(rows)
        print(f"\n  CPU {1000 * c:7.1f} ms/page     GPU {1000 * g:7.1f} ms/page"
              f"     {c / g:.0f}x")
    raise SystemExit(0 if good else 1)
