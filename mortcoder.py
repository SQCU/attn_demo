#!/usr/bin/env python
# mortcoder.py -- Z-order (Morton) serialization of a k-treeable field, for k in {2, 3, 4}.
#
# WHAT IT IS FOR. A position addressed as (row, column) inside a band of known extent is
# bound to one raster shape: it cannot survive sampled aspect ratios, and it cannot survive
# a ragged document. Morton order replaces that pair with a SINGLE ORDINAL, and the ordinal
# is shape-independent -- the same rule serializes a 1:4 field and a 4:1 one and a
# non-integer ratio between them, with no per-shape tables anywhere.
#
# WHY MORTON AND NOT SOME OTHER CURVE. Morton order is a depth-first traversal of the
# k-tree: quadtree for k=2, octree for k=3, 16-tree for k=4. Interleaving coordinate bits
# and walking the tree depth-first produce the same sequence. A coefficient at wavelet
# level n has exactly four children at level n-1, so parent and children remain local in
# the serialization.
#
# WHAT IT DOES NOT KNOW. Nothing about block size, block shape, dtype, or what the numbers
# in a block mean. It orders BLOCKS; the block interior is a local list and is left exactly
# as handed in. That is deliberate: "the natural blocksize of codes" is not a property of
# the serialization, so the serialization must not have an opinion about it.

import functools

import torch

# k=2 quadtree, k=3 octree, k=4 16-tree. The tree's branching factor is 2**k, which is also
# how many coordinates share each group of k interleaved bits.
K_SUPPORTED = (2, 3, 4)


def bits_per_axis(k):
    # int64 has 63 usable bits; each level of the tree consumes one bit from every axis.
    return 63 // k


# ---- the curve -----------------------------------------------------------------------
def morton_encode(coords):
    """[n, k] non-negative int64 coordinates -> [n] int64 Morton codes.

    Axis 0 takes the MOST significant bit within each k-bit group, so the last axis varies
    fastest and the order matches row-major intuition at the leaves: for k=2 the first four
    codes are (0,0), (0,1), (1,0), (1,1) -- the Z."""
    coords = torch.as_tensor(coords, dtype=torch.int64)
    if coords.ndim != 2:
        raise ValueError(f"coords must be [n, k], got {tuple(coords.shape)}")
    k = coords.shape[1]
    if k not in K_SUPPORTED:
        raise ValueError(f"k={k} unsupported; this file handles {K_SUPPORTED}")
    if (coords < 0).any():
        raise ValueError("Morton codes are defined for non-negative coordinates")
    nbits = bits_per_axis(k)
    if int(coords.max()) >= (1 << nbits):
        raise ValueError(f"coordinate exceeds {nbits} bits, the int64 budget for k={k}")
    code = torch.zeros(coords.shape[0], dtype=torch.int64)
    for b in range(nbits):
        for d in range(k):
            bit = (coords[:, d] >> b) & 1
            code |= bit << (b * k + (k - 1 - d))
    return code


def morton_decode(codes, k):
    """[n] int64 -> [n, k]. Exact inverse of morton_encode."""
    codes = torch.as_tensor(codes, dtype=torch.int64)
    nbits = bits_per_axis(k)
    out = torch.zeros(codes.shape[0], k, dtype=torch.int64)
    for b in range(nbits):
        for d in range(k):
            bit = (codes >> (b * k + (k - 1 - d))) & 1
            out[:, d] |= bit << b
    return out


def grid_coords(grid_shape):
    """every cell of a k-d grid, in row-major order -> [n, k]."""
    axes = [torch.arange(g, dtype=torch.int64) for g in grid_shape]
    mesh = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([m.reshape(-1) for m in mesh], dim=1)


@functools.lru_cache(maxsize=64)
def _grid_order_cached(grid_shape):
    """-> (order, inverse). `order` maps Morton position -> row-major flat index.

    The grid does NOT have to be a power of two or a cube. Morton order on a non-power-of-two
    extent is the full-cube order restricted to the cells that exist, which is what sorting
    by code gives: the missing cells simply are not there to be visited."""
    codes = morton_encode(grid_coords(grid_shape))
    order = torch.argsort(codes, stable=True)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), dtype=torch.int64)
    return order, inverse


# ---- blocks --------------------------------------------------------------------------
def tile(field, block_shape):
    """[*(G_i * B_i)] field -> ([n_blocks, *block_shape] in Morton order, grid_shape).

    The field's k leading axes are the tiled ones. Anything the caller keeps beyond them is
    its own business and is carried through untouched."""
    block_shape = tuple(block_shape)
    k = len(block_shape)
    if k not in K_SUPPORTED:
        raise ValueError(f"k={k} unsupported; this file handles {K_SUPPORTED}")
    spatial = tuple(field.shape[:k])
    for i, (s, b) in enumerate(zip(spatial, block_shape)):
        if s % b:
            raise ValueError(
                f"axis {i} of length {s} is not divisible by block extent {b}; this file "
                f"does not pad, because padding is a decision about the DATA and belongs to "
                f"whoever owns it")
    grid_shape = tuple(s // b for s, b in zip(spatial, block_shape))
    tail = tuple(field.shape[k:])

    # (G0, B0, G1, B1, ...) -> (G0, G1, ..., B0, B1, ...)
    interleaved = []
    for g, b in zip(grid_shape, block_shape):
        interleaved += [g, b]
    x = field.reshape(*interleaved, *tail)
    perm = [2 * i for i in range(k)] + [2 * i + 1 for i in range(k)]
    perm += list(range(2 * k, 2 * k + len(tail)))
    x = x.permute(*perm).contiguous()
    x = x.reshape(-1, *block_shape, *tail)

    order, _ = grid_order(grid_shape)
    return x[order], grid_shape


def untile(blocks, grid_shape, block_shape):
    """exact inverse of tile(). A permutation is lossless and this is the proof of it."""
    block_shape, grid_shape = tuple(block_shape), tuple(grid_shape)
    k = len(block_shape)
    tail = tuple(blocks.shape[1 + k:])
    _, inverse = grid_order(grid_shape)
    x = blocks[inverse]
    x = x.reshape(*grid_shape, *block_shape, *tail)

    # (G0, G1, ..., B0, B1, ...) -> (G0, B0, G1, B1, ...)
    perm = []
    for i in range(k):
        perm += [i, k + i]
    perm += list(range(2 * k, 2 * k + len(tail)))
    x = x.permute(*perm).contiguous()
    return x.reshape(*[g * b for g, b in zip(grid_shape, block_shape)], *tail)


def grid_order(grid_shape):
    """cached: a pure function of the shape, recomputed per call before -- measured as a
    real cost when a generator tiles thousands of same-shape fields."""
    return _grid_order_cached(tuple(int(g) for g in grid_shape))
