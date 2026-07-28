#!/usr/bin/env python
# mortcoder.py -- Z-order (Morton) serialization of a k-treeable field, for k in {2, 3, 4}.
#
# WHAT IT IS FOR. A position addressed as (row, column) inside a band of known extent is
# bound to one raster shape: it cannot survive sampled aspect ratios, and it cannot survive
# a ragged document. Morton order replaces that pair with a SINGLE ORDINAL, and the ordinal
# is shape-independent -- the same rule serializes a 1:4 field and a 4:1 one and a
# non-integer ratio between them, with no per-shape tables anywhere.
#
# WHY MORTON AND NOT SOME OTHER CURVE. Morton order IS a depth-first traversal of the
# k-tree: quadtree for k=2, octree for k=3, 16-tree for k=4. Interleaving the coordinate
# bits and walking the tree depth-first produce the same sequence, and `selftest` proves it
# rather than asserting it. That equivalence is the whole point here, because a coefficient
# at wavelet level n has exactly four children at level n-1 -- the same relation. Parent and
# children land adjacent in the serialization, so a sliding window over the order is a
# window over the scale tree.
#
# WHAT IT DOES NOT KNOW. Nothing about block size, block shape, dtype, or what the numbers
# in a block mean. It orders BLOCKS; the block interior is a local list and is left exactly
# as handed in. That is deliberate: "the natural blocksize of codes" is not a property of
# the serialization, so the serialization must not have an opinion about it. The three cases
# in `selftest` use 4x4, 3x12x2 and 2x5x2x3 blocks in three different dtypes for precisely
# this reason -- if any of them needed a change here, this file would be wrong.
#
# DTYPES ARE RESOLVED, NOT EMULATED. fp4 is native on the tailnet grid (ws-1 / ws-2). A
# local torch that lacks it does not get a hand-rolled E2M1 lattice standing in silently --
# `resolve_dtype` says the dtype is unavailable and the case reports itself as unrun.
#
# usage:
#   uv run python mortcoder.py            # the three cases
#   uv run python mortcoder.py --json

import argparse
import json
import functools
import math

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


# ---- the k-tree claim, checked rather than asserted -----------------------------------
def ktree_dfs(side, k):
    """depth-first traversal of the k-tree over a side**k cube -> [n] row-major flat indices.

    Written independently of morton_encode so that agreeing with it means something."""
    if side & (side - 1):
        raise ValueError("the DFS reference is defined on a power-of-two side")

    def walk(origin, extent):
        if extent == 1:
            flat = 0
            for d in range(k):
                flat = flat * side + origin[d]
            return [flat]
        half = extent // 2
        out = []
        for child in range(1 << k):
            off = [(child >> (k - 1 - d)) & 1 for d in range(k)]
            out += walk([origin[d] + off[d] * half for d in range(k)], half)
        return out

    return torch.tensor(walk([0] * k, side), dtype=torch.int64)


# ---- the patchifier ------------------------------------------------------------------
class RandomProjectionPatchifier:
    """blocks <-> codes by a fixed random orthonormal projection.

    `code_dim == prod(block_shape)` makes the map orthogonal and the round trip exact.
    Below that the rows are an orthonormal basis of a random subspace, `unpatchify` is the
    exact pseudo-inverse, and what comes back is the block's projection onto that subspace --
    lossy by exactly the component that was outside it, which the cases measure."""

    def __init__(self, block_shape, code_dim, seed):
        self.block_shape = tuple(block_shape)
        self.n = math.prod(self.block_shape)
        if not 1 <= code_dim <= self.n:
            raise ValueError(f"code_dim {code_dim} outside [1, {self.n}]")
        self.code_dim = code_dim
        g = torch.Generator().manual_seed(seed)
        q, _ = torch.linalg.qr(torch.randn(self.n, self.n, generator=g))
        self.basis = q[:code_dim].contiguous()          # [code_dim, n], orthonormal rows

    def patchify(self, blocks):
        # the projection is computed in float32 whatever the blocks are stored as: fp4 and
        # fp8 are STORAGE, and a matmul in them is a different question from this one.
        flat = blocks.reshape(blocks.shape[0], -1).to(torch.float32)
        return flat @ self.basis.T

    def unpatchify(self, codes, dtype=torch.float32):
        flat = codes.to(torch.float32) @ self.basis
        return flat.reshape(-1, *self.block_shape).to(dtype)


# ---- storage resolution --------------------------------------------------------------
# A dtype and a STORAGE FORMAT are not the same thing, and fp4 is where that stops being
# pedantry. torch.float4_e2m1fn_x2 exists in torch 2.11 as a BIT CONTAINER only: it can be
# allocated and a byte tensor can be view()ed as it, but `.to()` raises -- there is no
# arithmetic cast, on CPU or on CUDA. Native fp4 on Blackwell means NVFP4: E2M1 elements
# plus a per-16-element E4M3 block scale, which is what _scaled_mm consumes. So the encoder
# is a quantizer, not a cast, and asking for "fp4" has to resolve to that quantizer.
#
# NOTHING IS EVER SUBSTITUTED. a format that cannot be produced here reports itself unrun.
def resolve_storage(name):
    """-> (encode, decode, note). encode/decode are None when the format is unavailable."""
    if name == "nvfp4":
        if not torch.cuda.is_available():
            return None, None, ("NVFP4 needs a CUDA device (Blackwell); UNRUN here rather "
                                "than emulated -- run it on the tailnet grid")
        try:
            from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
        except ImportError:
            return None, None, "torchao absent; UNRUN here rather than emulated"

        def encode(flat):
            # NVFP4 scales in groups of 16 along the last axis, so the flattened block
            # length must be a multiple of 16 -- a property of the FORMAT, not of the
            # mortcoder, which is exactly why it is checked here and not there.
            if flat.shape[-1] % 16:
                raise ValueError(
                    f"NVFP4 groups 16 elements per scale; flattened block length "
                    f"{flat.shape[-1]} is not a multiple of 16")
            return NVFP4Tensor.to_nvfp4(flat.cuda().to(torch.bfloat16))

        def decode(q):
            return q.dequantize(torch.float32).cpu()

        return encode, decode, ("native NVFP4: E2M1 values, per-16 E4M3 block scale, "
                                "2 nibbles/byte, qdata view()s as float4_e2m1fn_x2")

    dt = getattr(torch, name, None)
    if dt is None or not isinstance(dt, torch.dtype):
        return None, None, (f"torch {torch.__version__} has no {name}; UNRUN here rather "
                            f"than emulated")
    try:
        torch.zeros(2, dtype=dt)
    except Exception as exc:
        return None, None, f"{name} exists but cannot be allocated here: {exc}"
    return (lambda flat: flat.to(dt)), (lambda q: q.to(torch.float32)), "native"


# ---- the three cases -----------------------------------------------------------------
def _case(name, k, grid, block, dtype_name, code_dim, seed):
    out = {"case": name, "k": k, "grid": list(grid), "block": list(block),
           "dtype": dtype_name, "code_dim": code_dim,
           "block_elems": math.prod(block)}
    encode, decode, note = resolve_storage(dtype_name)
    out["dtype_note"] = note

    field_shape = tuple(g * b for g, b in zip(grid, block))
    out["field"] = list(field_shape)
    gen = torch.Generator().manual_seed(seed)
    ref = torch.randn(*field_shape, generator=gen)

    # 1. the serialization is a permutation, so it is lossless. always checkable.
    blocks, grid_shape = tile(ref, block)
    back = untile(blocks, grid_shape, block)
    out["n_blocks"] = int(blocks.shape[0])
    out["roundtrip_exact"] = bool(torch.equal(back, ref))

    # 2. Morton order IS the k-tree depth-first traversal. checked on the largest
    #    power-of-two cube that fits inside this case's grid.
    side = 1 << int(math.log2(min(grid))) if min(grid) >= 2 else 1
    if side >= 2:
        order, _ = grid_order((side,) * k)
        out["ktree_side"] = side
        out["ktree_dfs_matches"] = bool(torch.equal(order, ktree_dfs(side, k)))
    else:
        out["ktree_dfs_matches"] = None

    # 3. the patchifier, over the blocks the mortcoder just produced.
    patch = RandomProjectionPatchifier(block, code_dim, seed)
    flat = blocks.reshape(blocks.shape[0], -1)
    if encode is not None:
        held = encode(flat)
        stored = decode(held)
        out["stored_dtype_ran"] = True
        out["storage_bytes"] = int(getattr(held, "qdata", held).element_size()
                                   * getattr(held, "qdata", held).numel())
        out["quantization_rel_rmse"] = float(
            (stored - flat).pow(2).mean().sqrt() / flat.pow(2).mean().sqrt())
    else:
        held, stored = None, flat
        out["stored_dtype_ran"] = False
        out["storage_bytes"] = None
        out["quantization_rel_rmse"] = None
    codes = patch.patchify(stored.reshape(-1, *block))
    rec = patch.unpatchify(codes)
    err = (rec.reshape(stored.shape) - stored)
    out["code_shape"] = list(codes.shape)
    out["max_abs_err"] = float(err.abs().max())
    out["rel_energy_kept"] = float(rec.pow(2).sum() / stored.pow(2).sum())
    out["lossless_projection"] = code_dim == math.prod(block)
    return out


def cases():
    return [
        # 2-D field, quadtree. block 4x4 of fp4.
        _case("2d/quadtree", 2, grid=(6, 10), block=(4, 4),
              dtype_name="nvfp4", code_dim=16, seed=11),
        # 3-D field, octree. block 3x12x2 of fp8. deliberately not a cube and not a
        # power of two on any axis.
        _case("3d/octree", 3, grid=(3, 2, 5), block=(3, 12, 2),
              dtype_name="float8_e4m3fn", code_dim=72, seed=22),
        # 4-D field, 16-tree. free choice: 2x5x2x3 of bfloat16, and COMPRESSIVE --
        # code_dim 24 against 60 elements, so the round trip is lossy on purpose and the
        # residual is the component outside the random subspace.
        _case("4d/16-tree", 4, grid=(2, 3, 2, 2), block=(2, 5, 2, 3),
              dtype_name="bfloat16", code_dim=24, seed=33),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rows = cases()
    if a.json:
        print(json.dumps(rows, indent=2))
        return 0
    for r in rows:
        print(f"\n=== {r['case']}  k={r['k']} ===")
        print(f"  field {r['field']}  = grid {r['grid']} x block {r['block']}  "
              f"-> {r['n_blocks']} blocks of {r['block_elems']} elements")
        print(f"  dtype {r['dtype']}: {r['dtype_note']}")
        print(f"  tile -> untile exact (a permutation is lossless) : {r['roundtrip_exact']}")
        print(f"  Morton order == {2 ** r['k']}-tree DFS on side {r.get('ktree_side')}    "
              f": {r['ktree_dfs_matches']}")
        kind = "orthogonal, exact" if r["lossless_projection"] else "compressive, lossy"
        print(f"  patchify {r['block_elems']} -> {r['code_dim']} ({kind}), "
              f"codes {r['code_shape']}")
        if r["stored_dtype_ran"]:
            print(f"  stored: {r['storage_bytes']} bytes for "
                  f"{r['n_blocks'] * r['block_elems']} values; quantization rel rmse "
                  f"{r['quantization_rel_rmse']:.4f}")
        print(f"    max |err| {r['max_abs_err']:.3e}   energy kept "
              f"{r['rel_energy_kept']:.4f}   (projection only, on the stored values)")
        if not r["stored_dtype_ran"]:
            print(f"    NOTE: stored-dtype path did NOT run here; numbers above are the "
                  f"float32 structural check only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def grid_order(grid_shape):
    """cached: a pure function of the shape, recomputed per call before -- measured as a
    real cost when a generator tiles thousands of same-shape fields."""
    return _grid_order_cached(tuple(int(g) for g in grid_shape))
