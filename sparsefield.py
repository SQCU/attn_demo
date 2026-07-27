#!/usr/bin/env python
# sparsefield.py -- THE DATA STRUCTURE: a Morton-indexed sparse brick field of k-D wavelet
# coefficients, for k in {2, 3, 4}.
#
# ============================================================================================
# WHAT IT IS
# ============================================================================================
#
#   A field over a k-D box is cut into BRICKS of a fixed extent. Each brick carries its own
#   separable CDF 9/7 transform and its own sparsified coefficient support. Bricks are
#   addressed by ONE Morton ordinal, and a brick with no significant content IS NOT STORED.
#
#   store = { morton_ordinal -> sparse coefficient block }
#
# The full grid is a coordinate system, not an array. It is never allocated, at any point,
# in authoring or in rendering. `decode_bricks` materialises only the bricks it is asked
# for, which is how a sparse volume renderer actually works.
#
# ============================================================================================
# WHY IT HAS TO BE THIS AND NOT A RASTER
# ============================================================================================
#
# A tube of radius r around a curve, in a box of side N: a dense grid costs N**k regardless
# of what is in it. But a wavelet's significant FINE-scale coefficients live where the field
# is not smooth, and for a tube that is its BOUNDARY -- a (k-1)-manifold. So the support
# grows like N**(k-1) while the grid grows like N**k, and the ratio is N.
#
#   k=3:  dense N**3     content ~ N**2      the gap is N
#   k=4:  dense N**4     content ~ N**3      the gap is N, on a base that is already N**3
#
# That is the entire argument for not assuming a raster: the thing being represented is
# low-dimensional content sitting in a high-dimensional ambient space, and a raster charges
# for the ambient space. `scaling()` measures the exponent instead of asserting it.
#
# THE BRICK IS WHY THE TRANSFORM IS LOCAL. A single global k-D transform couples every
# coefficient to the whole field, so nothing can be decoded without decoding all of it.
# Per-brick transforms are what make "decode only what the rays touch" a thing you can do,
# and they are why Morton order matters: bricks a ray passes through are adjacent in space,
# therefore adjacent in the ordinal, therefore a contiguous run to fetch.

import math

import torch

import mortcoder
import wavelets

K_SUPPORTED = mortcoder.K_SUPPORTED


# ---- separable k-D transform, composed from the 1-D lifting steps ---------------------
def dwtn(x, levels, k):
    """k-D separable CDF 9/7 analysis -> a coefficient array of the SAME shape.

    Mallat layout generalised: after each level the lowpass corner is transformed again.
    Composed from wavelets.dwt1 by rotating each axis into last position, so there is
    exactly one implementation of the lifting steps in this repo and it is the tested one."""
    out = x.clone()
    ext = list(x.shape[-k:])
    for _ in range(levels):
        cur = out[(Ellipsis, *(slice(0, e) for e in ext))]
        for ax in range(k):
            cur = cur.movedim(-k + ax, -1)
            s, d = wavelets.dwt1(cur)
            cur = torch.cat([s, d], dim=-1).movedim(-1, -k + ax)
        out[(Ellipsis, *(slice(0, e) for e in ext))] = cur
        ext = [(e + 1) // 2 for e in ext]
    return out


def idwtn(a, levels, k):
    """exact inverse of dwtn."""
    out = a.clone()
    exts = []
    ext = list(a.shape[-k:])
    for _ in range(levels):
        exts.append(list(ext))
        ext = [(e + 1) // 2 for e in ext]
    for ext in reversed(exts):
        cur = out[(Ellipsis, *(slice(0, e) for e in ext))]
        for ax in reversed(range(k)):
            cur = cur.movedim(-k + ax, -1)
            n = cur.size(-1)
            ns = (n + 1) // 2
            cur = wavelets.idwt1(cur[..., :ns], cur[..., ns:], n=n).movedim(-1, -k + ax)
        out[(Ellipsis, *(slice(0, e) for e in ext))] = cur
    return out


# ---- the store ------------------------------------------------------------------------
class SparseField:
    """the k-D field. `bricks` is [m, *brick] for m OCCUPIED bricks; `ordinals` is [m]."""

    def __init__(self, k, grid, brick, levels, ordinals, bricks, total_bricks):
        self.k, self.grid, self.brick = k, tuple(grid), tuple(brick)
        self.levels, self.ordinals, self.bricks = levels, ordinals, bricks
        self.total_bricks = total_bricks

    @property
    def stored_values(self):
        return int((self.bricks != 0).sum())

    def dense_values(self):
        return int(math.prod(self.grid))

    def summary(self):
        return {
            "k": self.k, "grid": list(self.grid), "brick": list(self.brick),
            "dense_values": self.dense_values(),
            "bricks_total": self.total_bricks,
            "bricks_stored": int(self.bricks.shape[0]),
            "coefficients_stored": self.stored_values,
            "fraction_of_dense": self.stored_values / max(self.dense_values(), 1),
        }

    def decode_bricks(self, which):
        """[j] ordinals -> [j, *brick] reconstructed field values.

        THE ONLY SYNTHESIS. Ordinals not present in the store decode to zero without ever
        being allocated as part of a grid -- they simply are not in the gather."""
        want = torch.as_tensor(which, dtype=torch.int64)
        pos = torch.searchsorted(self.ordinals, want)
        pos = pos.clamp(max=self.ordinals.numel() - 1)
        present = self.ordinals[pos] == want
        out = torch.zeros(want.numel(), *self.brick)
        if present.any():
            coef = self.bricks[pos[present]]
            out[present] = idwtn(coef, self.levels, self.k)
        return out


def encode(sampler, grid, brick, levels, keep_ratio=None, threshold=None, chunk=64):
    """build a SparseField by asking `sampler` for one brick of values at a time.

    `sampler(origin, extent) -> [*extent] float32` is the field's definition. It is called
    once per brick and never for the whole grid, so the dense array this structure exists to
    avoid is not allocated even while the structure is being built."""
    k = len(brick)
    if k not in K_SUPPORTED:
        raise ValueError(f"k={k} unsupported; mortcoder handles {K_SUPPORTED}")
    for g, b in zip(grid, brick):
        if g % b:
            raise ValueError(f"grid {grid} is not a whole number of {brick} bricks")
    gshape = tuple(g // b for g, b in zip(grid, brick))
    order, _ = mortcoder.grid_order(gshape)
    coords = mortcoder.grid_coords(gshape)[order]          # brick coords, in Morton order

    kept_ord, kept_blk = [], []
    for lo in range(0, coords.shape[0], chunk):
        cc = coords[lo:lo + chunk]
        vals = torch.stack([
            sampler([int(c[d]) * brick[d] for d in range(k)], brick) for c in cc])
        coef = dwtn(vals, levels, k)
        if threshold is None:
            flat = coef.abs().reshape(-1)
            n = max(1, int(round(keep_ratio * flat.numel())))
            thr = torch.topk(flat, n).values.min()
        else:
            thr = threshold
        coef = torch.where(coef.abs() >= thr, coef, torch.zeros_like(coef))
        occupied = coef.reshape(coef.shape[0], -1).abs().sum(dim=1) > 0
        if occupied.any():
            kept_ord.append(torch.arange(lo, lo + cc.shape[0])[occupied])
            kept_blk.append(coef[occupied])

    if kept_ord:
        ordinals = torch.cat(kept_ord)
        bricks = torch.cat(kept_blk)
    else:
        ordinals = torch.zeros(0, dtype=torch.int64)
        bricks = torch.zeros(0, *brick)
    return SparseField(k, grid, brick, levels, ordinals, bricks, coords.shape[0])


# ---- the three coefficient imagespaces -------------------------------------------------
# One sampler, three targets. `budgetpresparsified` (encode, above) zeroes sub-threshold
# coefficients and leaves unoccupied bricks absent; `fullcoeffs` discards nothing;
# `lowfloornoise` discards nothing and floods every coefficient with a declared noise
# floor. A codec is trained and measured against all three, so an implementation that keys
# on zeros, on absence, or on a pre-sparsified target shows up as a discontinuity across
# imagespaces of the SAME field rather than as a silent win on one of them.


def fullcoeffs(sampler, grid, brick, levels, chunk=64):
    """every brick and every coefficient, nothing thresholded, nothing dropped:
    bricks_stored == bricks_total and the store's only loss is the transform's own float
    roundtrip. exact zeros keep their ordinary L2 weight, so matching them earns nothing."""
    k = len(brick)
    if k not in K_SUPPORTED:
        raise ValueError(f"k={k} unsupported; mortcoder handles {K_SUPPORTED}")
    for g, b in zip(grid, brick):
        if g % b:
            raise ValueError(f"grid {grid} is not a whole number of {brick} bricks")
    gshape = tuple(g // b for g, b in zip(grid, brick))
    order, _ = mortcoder.grid_order(gshape)
    coords = mortcoder.grid_coords(gshape)[order]
    blocks = []
    for lo in range(0, coords.shape[0], chunk):
        cc = coords[lo:lo + chunk]
        vals = torch.stack([
            sampler([int(c[d]) * brick[d] for d in range(k)], brick) for c in cc])
        blocks.append(dwtn(vals, levels, k))
    bricks = torch.cat(blocks) if blocks else torch.zeros(0, *brick)
    return SparseField(k, grid, brick, levels,
                       torch.arange(bricks.shape[0], dtype=torch.int64), bricks,
                       coords.shape[0])


def lowfloornoise(sampler, grid, brick, levels, floor, seed, chunk=64):
    """fullcoeffs plus zero-mean gaussian noise of std `floor` on every coefficient of
    every brick -- every channel the sampler emits, the entire grid. Nothing is exactly
    zero afterward, so nothing downstream can key on zeros or on absence. A content-free
    position reads as a draw from N(0, floor^2) and a content-bearing one as its
    coefficient plus the same draw, so the coordinate projection -- the value itself --
    separates the two populations against the declared floor. The added lossiness of the
    target is known exactly: floor^2 per coefficient. Pure function of (sampler, seed)."""
    field = fullcoeffs(sampler, grid, brick, levels, chunk)
    g = torch.Generator().manual_seed(int(seed))
    noise = torch.randn(field.bricks.shape, generator=g) * float(floor)
    return SparseField(field.k, field.grid, field.brick, field.levels, field.ordinals,
                       field.bricks + noise, field.total_bricks)


# the third imagespace is the encoder above, under its imagespace name: sub-threshold
# coefficients zeroed, unoccupied bricks absent, lossiness measured rather than declared.
budgetpresparsified = encode


def brick_of(points, grid, brick):
    """[n, k] continuous coordinates in [0,1)^k -> (morton ordinal [n], index within [n,k])."""
    k = len(brick)
    gshape = [g // b for g, b in zip(grid, brick)]
    cell = (points * torch.tensor(grid, dtype=points.dtype)).floor().to(torch.int64)
    cell = torch.stack([cell[:, d].clamp(0, grid[d] - 1) for d in range(k)], dim=1)
    bc = torch.stack([cell[:, d] // brick[d] for d in range(k)], dim=1)
    inner = torch.stack([cell[:, d] % brick[d] for d in range(k)], dim=1)
    _, inverse = mortcoder.grid_order(gshape)
    flat = torch.zeros(points.shape[0], dtype=torch.int64)
    for d in range(k):
        flat = flat * gshape[d] + bc[:, d]
    return inverse[flat], inner
