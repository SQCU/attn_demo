#!/usr/bin/env python
# highdim.py -- a k-dimensional sparse coefficient field: an OCTREE OVER LOCAL CODE BLOCKS.
#
# ============================================================================================
# THE DATA STRUCTURE
# ============================================================================================
#
#   A field over a k-D box is cut into BLOCKS. Each block carries its own separable
#   orthonormal DCT-II and its own sparsified coefficient list. Blocks are addressed by ONE
#   MORTON ORDINAL -- which is the octree, because Morton order IS depth-first octree
#   traversal (mortcoder proves that at k=2,3,4 against an independent recursive
#   subdivision). A block with no significant content IS NOT STORED AT ALL.
#
#       field = { morton_ordinal -> block of coefficients }
#
#   k=2 quadtree, k=3 octree, k=4 16-tree. The full grid is a COORDINATE SYSTEM, never an
#   array: it is not allocated while encoding, not allocated while decoding, and there is no
#   function in this file that returns one.
#
# ============================================================================================
# WHY A RASTER CANNOT DO THIS
# ============================================================================================
#
# The content this exists for is low-dimensional structure sitting in a high-dimensional
# ambient space -- a 2-D sheet spiralling through a 3-D volume, or that volume over time. A
# dense grid charges N**k for the ambient space no matter what is in it. But an orthonormal
# transform's significant coefficients concentrate where the field is NOT smooth, and for a
# sheet that is a (k-1)-manifold, so the support grows like N**(k-1).
#
#       k=3    dense N**3     support ~ N**2     the ratio is N
#       k=4    dense N**4     support ~ N**3     the ratio is N, on a far bigger base
#
# `scaling()` MEASURES that exponent by fitting a log-log slope at several resolutions with
# quality held constant. It is not asserted anywhere in this file.
#
# HOLDING QUALITY CONSTANT IS EXACT HERE, and that is worth having. The transform is
# ORTHONORMAL, so by Parseval the energy of the coefficients discarded IS the energy of the
# reconstruction error. A threshold chosen to discard a fixed fraction of coefficient energy
# therefore fixes the relative L2 error exactly, without reconstructing anything to check.
#
# ============================================================================================
# WHY THE TRANSFORM IS PER BLOCK
# ============================================================================================
#
# One global k-D transform couples every coefficient to the whole field, so nothing can be
# decoded without decoding all of it -- which would make the structure useless for the thing
# it exists to do. Per-block transforms are what make `sample()` able to touch only the
# blocks a set of rays actually passes through, and they are why Morton matters: blocks
# adjacent in space are adjacent in the ordinal, so the fetch is a short run rather than a
# scatter. This is the same reason JPEG is per-block and not per-image.


# ##########################################################################################
# ##########################################################################################
# ##
# ##      G R A V E S T O N E   --   T H I S   I S   N O T   T H E   C O N T R A C T
# ##
# ##      YOU ARE NOT RUNNING THIS. DO NOT IMPORT IT. DO NOT CALL IT. DO NOT COPY IT.
# ##
# ##########################################################################################
# ##########################################################################################
#
# ONE contract encodes fields into coefficients, and it is NOT this one:
#
#       sparsefield.SparseField    Morton-indexed sparse BRICKS, separable CDF 9/7
#       sparsefield.encode(sampler, grid, brick, levels, keep_ratio=..., threshold=...)
#
# This file is the DCT-II variant of the same idea. Both are sparse {ordinal -> block}
# stores with absence first-class; they differ only in basis, and the corpus, wavelets.py
# and arbfield.py are all CDF 9/7. Two encoders for one job is how two definitions of the
# corpus get built, and this is the one that loses.
#
# Everything above this banner is retained as the record of what it was and why. Nothing
# below it will execute. Port your call site to sparsefield and delete the import.

import sys as _sys

_sys.stderr.write(
    "\n"
    "################################################################################\n"
    "##  highdim.py IS RETIRED. YOU ARE NOT RUNNING THIS.                          ##\n"
    "##                                                                            ##\n"
    "##  The field -> coefficient contract is sparsefield.SparseField:              ##\n"
    "##      Morton-indexed sparse bricks, separable CDF 9/7, absence first-class.  ##\n"
    "##                                                                            ##\n"
    "##  This module is the DCT-II variant. It is kept ONLY as a written record.    ##\n"
    "##  Port the call site. Do not revive it, do not copy out of it.               ##\n"
    "################################################################################\n"
    "\n")

_YOU_ARE_NOT_RUNNING_THIS = 1 / 0

import math

import torch

import mortcoder

K_SUPPORTED = mortcoder.K_SUPPORTED
_DCT_CACHE = {}


# ---- the block transform -------------------------------------------------------------
def dct_matrix(n, dtype=torch.float32, device=None):
    """orthonormal DCT-II basis [n, n]: rows are the basis vectors, so C @ C.T == I.

    Cached per (n, dtype, device). The basis is tiny and the transform is a matmul, so
    keeping it resident on whichever device the field lives on is the difference between a
    batched GPU DCT and a host-to-device copy per axis per call."""
    device = torch.device(device or "cpu")
    key = (n, dtype, device.type, device.index)
    if key not in _DCT_CACHE:
        i = torch.arange(n, dtype=torch.float64)
        c = torch.cos(math.pi * (2 * i[None, :] + 1) * i[:, None] / (2 * n))
        c *= math.sqrt(2.0 / n)
        c[0] *= math.sqrt(0.5)
        _DCT_CACHE[key] = c.to(dtype).to(device)
    return _DCT_CACHE[key]


def dctn(x, k):
    """separable orthonormal DCT-II over the LAST k axes. Shape is preserved."""
    for ax in range(k):
        x = x.movedim(-k + ax, -1)
        x = x @ dct_matrix(x.shape[-1], x.dtype, x.device).T
        x = x.movedim(-1, -k + ax)
    return x


def idctn(x, k):
    """exact inverse of dctn: the transpose, because the basis is orthonormal."""
    for ax in range(k):
        x = x.movedim(-k + ax, -1)
        x = x @ dct_matrix(x.shape[-1], x.dtype, x.device)
        x = x.movedim(-1, -k + ax)
    return x


# ---- the store ------------------------------------------------------------------------
class CodeField:
    """the k-D field. `ordinals` [m] sorted Morton indices; `blocks` [m, *block] coefficients."""

    def __init__(self, k, grid, block, ordinals, blocks, total_blocks, energy_kept):
        # THE PRECONDITION, CHECKED AT THE BOUNDARY THAT MUST ESTABLISH IT.
        # decode(), sample() and every CodeField -> CodeField operator rest on
        # `searchsorted`, whose contract is a sorted key sequence. Previously that was a
        # theorem about each PRODUCER -- true of all of them, established by none of them --
        # so a future producer (a merge of two fields, say) would break decode with no error
        # message and only wrong pixels. One comparison converts four separate obligations
        # into one checked invariant.
        if ordinals.numel() and not bool((ordinals[1:] > ordinals[:-1]).all()):
            raise ValueError("CodeField ordinals must be strictly increasing; decode() and "
                             "every operator here index them with searchsorted")
        if ordinals.numel() != blocks.shape[0]:
            raise ValueError(f"{ordinals.numel()} ordinals against {blocks.shape[0]} blocks")
        self.k = k
        self.grid = tuple(grid)
        self.block = tuple(block)
        self.ordinals = ordinals
        self.blocks = blocks
        self.total_blocks = total_blocks
        self.energy_kept = energy_kept
        self.gshape = tuple(g // b for g, b in zip(self.grid, self.block))
        self._order, self._inverse = mortcoder.grid_order(self.gshape)

    # -- accounting ---------------------------------------------------------------------
    def dense_values(self):
        return math.prod(self.grid)

    def stored_values(self):
        return int((self.blocks != 0).sum())

    def summary(self):
        dense = self.dense_values()
        return {"k": self.k, "grid": list(self.grid), "block": list(self.block),
                "dense_values": dense,
                "blocks_total": self.total_blocks,
                "blocks_stored": int(self.blocks.shape[0]),
                "coefficients_stored": self.stored_values(),
                "fraction_of_dense": self.stored_values() / max(dense, 1),
                "energy_kept": self.energy_kept}

    # -- the only synthesis -------------------------------------------------------------
    def decode(self, want):
        """[j] Morton ordinals -> [j, *block] field values.

        An ordinal that is not in the store decodes to zero WITHOUT being allocated as part
        of any grid: it is simply absent from the gather. That is the difference between a
        sparse structure and a dense one with zeros in it."""
        want = torch.as_tensor(want, dtype=torch.int64)
        out = torch.zeros(want.numel(), *self.block, dtype=self.blocks.dtype)
        if self.ordinals.numel():
            pos = torch.searchsorted(self.ordinals, want).clamp(
                max=self.ordinals.numel() - 1)
            hit = self.ordinals[pos] == want
            if hit.any():
                out[hit] = idctn(self.blocks[pos[hit]], self.k)
        return out

    def locate(self, points):
        """[n,k] continuous coordinates in [0,1)^k -> (ordinal [n], inner index [n,k])."""
        g = torch.tensor(self.grid, dtype=points.dtype)
        cell = (points.clamp(0.0, 1.0 - 1e-7) * g).floor().to(torch.int64)
        bc = torch.stack([cell[:, d] // self.block[d] for d in range(self.k)], dim=1)
        inner = torch.stack([cell[:, d] % self.block[d] for d in range(self.k)], dim=1)
        flat = torch.zeros(points.shape[0], dtype=torch.int64)
        for d in range(self.k):
            flat = flat * self.gshape[d] + bc[:, d]
        return self._inverse[flat], inner

    def sample(self, points):
        """[n,k] coordinates -> [n] values, decoding ONLY the blocks the points fall in.

        Returns (values, blocks_touched) so a caller can report how much of the structure it
        had to materialise -- which for a set of camera rays is the number that matters."""
        ordinal, inner = self.locate(points)
        uniq, back = torch.unique(ordinal, return_inverse=True)
        decoded = self.decode(uniq)                       # [u, *block]
        idx = [inner[:, d] for d in range(self.k)]
        return decoded[(back, *idx)], int(uniq.numel())


# ---- encoding: a change of basis, and nothing else ---------------------------------
def encode(sampler, grid, block, chunk=256, dtype=torch.float32):
    """build a CodeField by asking `sampler` for ONE BLOCK AT A TIME. LOSSLESS.

    `sampler(origin, extent) -> [*extent]` is the field's definition -- typically an SDF
    evaluated at the block's own coordinates. It is never called for the whole grid, so the
    dense array this structure exists to avoid is not allocated even while building it.

    THIS FUNCTION DISCARDS NOTHING. Earlier it also applied an energy threshold, chosen from
    a log-magnitude histogram, and dropped whatever fell below -- so there was no way to
    obtain the memoisation without also being silently sparsified, `encode` had a lossy
    default, and the histogram's overflow bin under-counted exactly the largest coefficients
    the threshold was being computed against. Two operations wearing one name.

    Memoisation and sparsification are now separate, and each states what it guarantees:
    this one is a change of basis (exact up to float rounding, invertible by `idctn`),
    `compact` is lossless by the store's own semantics, and `sparsify` is lossy by an amount
    it reports exactly."""
    k = len(block)
    if k not in K_SUPPORTED:
        raise ValueError(f"k={k} unsupported; mortcoder handles {K_SUPPORTED}")
    for g, b in zip(grid, block):
        if g % b:
            raise ValueError(f"grid {tuple(grid)} is not a whole number of {tuple(block)}")
    gshape = tuple(g // b for g, b in zip(grid, block))
    order, _ = mortcoder.grid_order(gshape)
    coords = mortcoder.grid_coords(gshape)[order]

    out = []
    for lo in range(0, coords.shape[0], chunk):
        cc = coords[lo:lo + chunk]
        vals = torch.stack([
            sampler([int(c[d]) * block[d] for d in range(k)], block) for c in cc])
        out.append(dctn(vals.to(dtype), k))
    blocks = torch.cat(out) if out else torch.zeros(0, *block, dtype=dtype)
    ordinals = torch.arange(blocks.shape[0], dtype=torch.int64)
    return CodeField(k, grid, block, ordinals, blocks, coords.shape[0], 1.0)


def compact(field):
    """drop blocks that are EXACTLY zero. LOSSLESS, by the store's own semantics.

    An absent ordinal decodes to the zero block by definition, so removing a block that is
    already exactly zero cannot change any reconstruction. This is the one form of dropping
    that needs no justification beyond the type."""
    live = field.blocks.reshape(field.blocks.shape[0], -1).abs().sum(dim=1) > 0
    return CodeField(field.k, field.grid, field.block,
                     field.ordinals[live].contiguous(), field.blocks[live].contiguous(),
                     field.total_blocks, field.energy_kept)


def sparsify(field, energy_drop):
    """discard the smallest coefficients carrying at most `energy_drop` of the total energy.

    EXACT, not estimated. The coefficients are already in memory, so the threshold is found
    by sorting rather than by binning: sort the magnitudes ascending, take the longest
    prefix whose squared sum stays within the budget, and cut there. The previous histogram
    version quantised the threshold to a log bin and charged its overflow bin at the top
    edge, which under-counted the largest coefficients in the very sum it was normalising by.

    Parseval does the rest: the transform is orthonormal, so the energy discarded here IS
    the energy of the reconstruction error. The returned fraction is therefore the exact
    relative squared error introduced, not a bound on it."""
    if not field.blocks.numel():
        return field, 0.0
    flat = field.blocks.reshape(-1)
    mag2 = flat.double().pow(2)
    total = float(mag2.sum())
    if total <= 0:
        return field, 0.0
    order = torch.argsort(mag2)
    keep_from = int(torch.searchsorted(torch.cumsum(mag2[order], dim=0),
                                       torch.tensor(energy_drop * total, dtype=torch.float64)))
    dropped = order[:keep_from]
    kept = flat.clone()
    kept[dropped] = 0.0
    discarded = float(mag2[dropped].sum()) / total
    out = CodeField(field.k, field.grid, field.block, field.ordinals,
                    kept.reshape(field.blocks.shape).contiguous(), field.total_blocks,
                    1.0 - discarded)
    return out, discarded


def encode_sparse(sampler, grid, block, energy_drop=0.0, chunk=256, dtype=torch.float32):
    """the common composition, written out so it is obvious it IS one."""
    f = encode(sampler, grid, block, chunk=chunk, dtype=dtype)
    if energy_drop > 0.0:
        f, _ = sparsify(f, energy_drop)
    return compact(f)


# ---- the scaling claim, measured ------------------------------------------------------
def scaling(make_sampler, k, sides, block, energy_drop=0.02, chunk=256):
    """fit the exponent of stored coefficients vs resolution, quality held constant.

    Returns the per-side rows and the fitted slope. A slope near k means the content is
    volumetric and a raster is the right shape for it; a slope near k-1 means the content
    is a boundary and every raster cell that is not on it is being paid for."""
    rows = []
    for n in sides:
        grid = (n,) * k
        f = encode_sparse(make_sampler(n), grid, block, energy_drop=energy_drop,
                          chunk=chunk)
        s = f.summary()
        s["side"] = n
        rows.append(s)
    x = torch.tensor([math.log(r["side"]) for r in rows], dtype=torch.float64)
    y = torch.tensor([math.log(max(r["coefficients_stored"], 1)) for r in rows],
                     dtype=torch.float64)
    xm, ym = x.mean(), y.mean()
    slope = float(((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum().clamp(min=1e-12))
    return rows, slope
