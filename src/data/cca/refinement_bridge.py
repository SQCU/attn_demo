"""One coarse-to-fine causal refinement bridge for all modalities -> CCA2.

Zero modality branches: every source is a pure-data FieldGeometry declaring
total support rank R > 0, temporal rank 0 <= T <= R (axes [0, T) are causal
temporal arrival keys; axes [T, R) are non-temporal support), channel count C
(value lanes, never axes), and fixed-point quantization scale.

  - Haar image:  R=2, T=0, C=3  -> 1 AoT release, coarse-to-fine 2D dyadic shells
  - Audio:       R=2, T=1, C=2  -> 1 release per temporal frame (0x01 0x00 header inherit)
  - Motion:      R=3, T=1, C=3  -> 1 release per temporal frame, 2D spatial dyadic shells
  - Pulse-echo:  R=4, T=2, C=C  -> 1 release per (pulse, time) key, 2D spatial dyadic shells

Supports both scale-stage CCA2 and in-wire progressive bit-plane CCA2
(literal tail-byte slicing wire[:cut] coarsens scale & precision directly).
"""
from __future__ import annotations

import itertools
import math
import struct
from typing import NamedTuple

import numpy as np

from ..header import detokenize, encode_stream, tokenize_bitplanes

_FGD_HDR = struct.Struct("<4sBBBHd")  # magic="FGD1", R, T, flags, C, quant_scale
_PRI_HDR = struct.Struct("<4sBBHIIId") # magic="PRI1", flags, pad, max_width, num_stages, num_keys, total_rows, quant_scale
_CHP_HDR = struct.Struct("<4sBBBBIff")
_FOURCC_FGD1 = int.from_bytes(b"FGD1", "little")
_FOURCC_PRI1 = int.from_bytes(b"PRI1", "little")
_FOURCC_CHP1 = int.from_bytes(b"CHP1", "little")


class FieldGeometry(NamedTuple):
    """Pure-data support geometry shared across all modalities (zero modality tags)."""
    axis_extents: tuple[int, ...]
    temporal_rank: int
    channels: int
    quant_scale: float = 256.0


class RefinementHierarchy(NamedTuple):
    """Coarse-to-fine dyadic decomposition of one non-temporal slice (*S, C)."""
    spatial_shape: tuple[int, ...]
    channels: int
    stages: tuple[np.ndarray, ...]          # stage 0 = coarsest LL..L, 1..L = fine detail shells (flat int64)
    stage_shapes: tuple[tuple[int, ...], ...]  # logical (*band_grid, subbands, C) per stage
    node_parents: np.ndarray                # int64 parent node index (-1 for root stage 0), length = sum(nodes)
    stage_node_offsets: tuple[int, ...]     # cumulative spatial node offsets per stage


def pack_field_meta(geom: FieldGeometry, *, progressive_bitplanes: bool = False,
                    epsilon: float = 0.0) -> bytes:
    flags = (1 if progressive_bitplanes else 0) | (2 if epsilon > 0.0 else 0)
    r = len(geom.axis_extents)
    head = _FGD_HDR.pack(b"FGD1", r, geom.temporal_rank, flags, geom.channels, geom.quant_scale)
    ext = struct.pack(f"<{r}I", *geom.axis_extents)
    tail = struct.pack("<d", float(epsilon)) if (flags & 2) else b""
    return head + ext + tail


def unpack_field_meta(meta: bytes) -> tuple[FieldGeometry, bool, float]:
    magic, r, t, flags, c, qscale = _FGD_HDR.unpack_from(meta, 0)
    if magic != b"FGD1":
        raise ValueError(f"unexpected field metadata magic {magic!r}")
    off = _FGD_HDR.size
    extents = struct.unpack_from(f"<{r}I", meta, off)
    off += 4 * r
    eps = struct.unpack_from("<d", meta, off)[0] if (flags & 2) else 0.0
    return FieldGeometry(tuple(extents), t, c, qscale), bool(flags & 1), float(eps)


def _haar1d_fwd(x: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal 1D Haar step along `axis`, padding odd length by edge replication."""
    n = x.shape[axis]
    if n & 1:
        pad = [(0, 0)] * x.ndim
        pad[axis] = (0, 1)
        x = np.pad(x, pad, mode="edge")
    s0 = [slice(None)] * x.ndim
    s1 = [slice(None)] * x.ndim
    s0[axis] = slice(0, None, 2)
    s1[axis] = slice(1, None, 2)
    a, b = x[tuple(s0)], x[tuple(s1)]
    inv_s2 = 1.0 / math.sqrt(2.0)
    return (a + b) * inv_s2, (a - b) * inv_s2


def _haar1d_inv(lo: np.ndarray, hi: np.ndarray, axis: int, target_len: int) -> np.ndarray:
    inv_s2 = 1.0 / math.sqrt(2.0)
    even = (lo + hi) * inv_s2
    odd = (lo - hi) * inv_s2
    shape = list(lo.shape)
    shape[axis] *= 2
    out = np.empty(shape, dtype=np.float64)
    s0 = [slice(None)] * out.ndim
    s1 = [slice(None)] * out.ndim
    s0[axis] = slice(0, None, 2)
    s1[axis] = slice(1, None, 2)
    out[tuple(s0)] = even
    out[tuple(s1)] = odd
    if shape[axis] > target_len:
        sl = [slice(None)] * out.ndim
        sl[axis] = slice(0, target_len)
        out = out[tuple(sl)]
    return out


def _nd_haar_level_fwd(x: np.ndarray, n_spatial: int) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """One separable orthonormal Haar step across all `n_spatial` non-temporal axes."""
    orig_shape = x.shape[:n_spatial]
    bands: list[tuple[int, np.ndarray]] = [(0, x)]
    for ax in range(n_spatial):
        if x.shape[ax] <= 1:
            continue
        nxt: list[tuple[int, np.ndarray]] = []
        for mask, arr in bands:
            lo, hi = _haar1d_fwd(arr, ax)
            nxt.append((mask, lo))
            nxt.append((mask | (1 << ax), hi))
        bands = nxt
    bands.sort(key=lambda pair: pair[0])
    approx = bands[0][1]
    details = np.stack([b for _, b in bands[1:]], axis=n_spatial) if len(bands) > 1 else np.empty((*approx.shape[:n_spatial], 0, x.shape[-1]), dtype=np.float64)
    return approx, details, orig_shape


def _nd_haar_level_inv(approx: np.ndarray, details: np.ndarray, orig_shape: tuple[int, ...]) -> np.ndarray:
    n_spatial = len(orig_shape)
    active_axes = [ax for ax in range(n_spatial) if orig_shape[ax] > 1]
    if not active_axes:
        return approx
    n_sub = 1 << len(active_axes)
    # Map bitmask over active_axes -> band array (mask 0 is approx; 1..n_sub-1 are details)
    band_map: dict[int, np.ndarray] = {0: approx}
    sub_idx = 0
    for m in range(1, 1 << n_spatial):
        if any((m & (1 << ax)) and orig_shape[ax] <= 1 for ax in range(n_spatial)):
            continue
        band_map[m] = details[(slice(None),) * n_spatial + (sub_idx,)]
        sub_idx += 1
    for ax in reversed(active_axes):
        bit = 1 << ax
        nxt: dict[int, np.ndarray] = {}
        for m, lo in band_map.items():
            if m & bit:
                continue
            nxt[m] = _haar1d_inv(lo, band_map[m | bit], ax, orig_shape[ax])
        band_map = nxt
    return band_map[0]


def dyadic_analyze_hierarchy(slice_field: np.ndarray, quant_scale: float = 256.0,
                             max_levels: int | None = None) -> RefinementHierarchy:
    """Analyze one non-temporal slice (*S, C) into coarse-to-fine quantized stages + parent tree."""
    arr = np.asarray(slice_field, dtype=np.float64)
    n_spatial = arr.ndim - 1
    c = arr.shape[-1]
    spatial_shape = arr.shape[:n_spatial]
    cur = arr
    fine_to_coarse: list[tuple[np.ndarray, tuple[int, ...]]] = []
    lvl = 0
    while max(cur.shape[:n_spatial]) > 1 and (max_levels is None or lvl < max_levels):
        approx, details, orig = _nd_haar_level_fwd(cur, n_spatial)
        if details.shape[n_spatial] == 0:
            break
        fine_to_coarse.append((details, orig))
        cur = approx
        lvl += 1

    # Order stages coarse-to-fine: stage 0 = coarsest approx, stage 1..L = progressively finer details.
    raw_stages: list[tuple[np.ndarray, tuple[int, ...]]] = [(cur[..., None, :], cur.shape[:n_spatial])]
    for details, _orig in reversed(fine_to_coarse):
        raw_stages.append((details, details.shape[:n_spatial]))

    stages_q: list[np.ndarray] = []
    stage_shapes: list[tuple[int, ...]] = []
    node_offsets = [0]
    parent_parts: list[np.ndarray] = []

    for s_idx, (band, grid) in enumerate(raw_stages):
        n_nodes = math.prod(grid)
        q = np.rint(band * quant_scale).astype(np.int64).reshape(-1)
        stages_q.append(q)
        stage_shapes.append(band.shape)
        if s_idx == 0:
            parent_parts.append(np.full(n_nodes, -1, dtype=np.int64))
        else:
            prev_grid = raw_stages[s_idx - 1][1]
            prev_off = node_offsets[s_idx - 1]
            # Vectorized parent coordinate mapping: each axis divides by 2 if refined at this level!
            coords = np.indices(grid, dtype=np.int64)
            p_flat = np.zeros(grid, dtype=np.int64)
            stride = 1
            for ax in range(n_spatial - 1, -1, -1):
                p_coord = np.minimum(coords[ax] >> (1 if grid[ax] > prev_grid[ax] else 0), prev_grid[ax] - 1)
                p_flat += p_coord * stride
                stride *= prev_grid[ax]
            parent_parts.append(prev_off + p_flat.reshape(-1))
        node_offsets.append(node_offsets[-1] + n_nodes)

    return RefinementHierarchy(
        spatial_shape=spatial_shape,
        channels=c,
        stages=tuple(stages_q),
        stage_shapes=tuple(stage_shapes),
        node_parents=np.concatenate(parent_parts),
        stage_node_offsets=tuple(node_offsets),
    )


def dyadic_synthesize_hierarchy(stages_q: tuple[np.ndarray, ...] | list[np.ndarray],
                                spatial_shape: tuple[int, ...], channels: int,
                                quant_scale: float = 256.0,
                                max_levels: int | None = None) -> np.ndarray:
    """Invert coarse-to-fine quantized stages back to dense (*spatial_shape, channels) float64."""
    # Reconstruct exact dyadic level shapes top-down from spatial_shape.
    n_spatial = len(spatial_shape)
    shapes_fine_to_coarse: list[tuple[int, ...]] = []
    cur_sh = spatial_shape
    lvl = 0
    while max(cur_sh) > 1 and (max_levels is None or lvl < max_levels):
        shapes_fine_to_coarse.append(cur_sh)
        cur_sh = tuple((d + 1) // 2 if d > 1 else 1 for d in cur_sh)
        lvl += 1
    coarsest_sh = cur_sh

    inv_scale = 1.0 / quant_scale
    approx_q = stages_q[0] if len(stages_q) > 0 else np.zeros(math.prod(coarsest_sh) * channels, dtype=np.int64)
    approx = approx_q.reshape(*coarsest_sh, channels).astype(np.float64) * inv_scale

    for idx, orig_sh in enumerate(reversed(shapes_fine_to_coarse), start=1):
        active_axes = sum(1 for d in orig_sh if d > 1)
        n_sub = (1 << active_axes) - 1
        grid_sh = tuple((d + 1) // 2 if d > 1 else 1 for d in orig_sh)
        if idx < len(stages_q):
            det = stages_q[idx].reshape(*grid_sh, n_sub, channels).astype(np.float64) * inv_scale
        else:
            det = np.zeros((*grid_sh, n_sub, channels), dtype=np.float64)
        approx = _nd_haar_level_inv(approx, det, orig_sh)
    return approx


def lower_field_to_cca2(field: np.ndarray, geom: FieldGeometry, *,
                        progressive_bitplanes: bool = False,
                        min_plane: int = 0,
                        epsilon: float = 0.0,
                        max_levels: int | None = None) -> bytes:
    """Lower ANY (*axis_extents, channels) field into a single causal CCA2 stream.

    - T=0: 1 AoT release.
    - T>=1: 1 release per lexicographic temporal arrival key k in prod(extents[:T]),
      with releases 1..K-1 inheriting the 2-byte Bricken header (0x01 0x00).
    - Optional epsilon > 0 invokes epsilon_ztc_pass before emission.
    """
    arr = np.asarray(field, dtype=np.float64)
    expected = (*geom.axis_extents, geom.channels)
    if arr.shape != expected:
        raise ValueError(f"field shape {arr.shape} != declared geometry {expected}")
    t_dims = geom.axis_extents[:geom.temporal_rank]
    s_dims = geom.axis_extents[geom.temporal_rank:]
    if not s_dims:
        # Pure temporal 1D field (R=T): pack each temporal arrival as a 1-site stage.
        s_dims = (1,)
        arr = arr.reshape(*t_dims, 1, geom.channels)

    meta = pack_field_meta(geom, progressive_bitplanes=progressive_bitplanes, epsilon=epsilon)
    ztc_fn = None
    if epsilon > 0.0:
        from .epsilon_ztc_pass import apply_epsilon_ztc
        ztc_fn = apply_epsilon_ztc

    arrivals: list[list[np.ndarray]] = []
    keys = [()] if geom.temporal_rank == 0 else list(itertools.product(*(range(d) for d in t_dims)))
    for key in keys:
        sl = arr[key] if key else arr
        hier = dyadic_analyze_hierarchy(sl, quant_scale=geom.quant_scale, max_levels=max_levels)
        stages = ztc_fn(hier, epsilon).pruned_stages if ztc_fn is not None else hier.stages
        if progressive_bitplanes:
            arrivals.append([np.ascontiguousarray(np.concatenate(stages), dtype=np.int64)])
        else:
            arrivals.append([np.ascontiguousarray(st, dtype=np.int64) for st in stages])
    return encode_stream(_FOURCC_FGD1, meta, arrivals, progressive_bitplanes=progressive_bitplanes, min_plane=min_plane)


def _descendants_in_order(enclosures, root_idx: int) -> list[int]:
    out = []
    for i in range(root_idx + 1, len(enclosures)):
        cur = enclosures[i].parent
        while cur != 0xFFFFFFFF and cur != root_idx:
            cur = enclosures[cur].parent
        if cur != root_idx:
            break
        out.append(i)
    return out


def restore_field_from_cca2(wire: bytes, *, max_levels: int | None = None) -> tuple[np.ndarray, FieldGeometry, dict]:
    """Decode any CCA3 field stream (including mid-stream truncated prefixes!) back to dense float64."""
    forest = detokenize(wire)
    if not forest.enclosures:
        raise ValueError("CCA3 wire contains no field enclosures")
    root = forest.enclosures[0]
    meta = wire[root.meta_lo + 4 : root.meta_hi]
    geom, prog_bp, eps = unpack_field_meta(meta)
    t_dims = geom.axis_extents[:geom.temporal_rank]
    s_dims = geom.axis_extents[geom.temporal_rank:] or (1,)

    dummy = dyadic_analyze_hierarchy(np.zeros((*s_dims, geom.channels)), quant_scale=geom.quant_scale, max_levels=max_levels)
    stage_sizes = [int(st.size) for st in dummy.stages]
    total_slice = sum(stage_sizes)

    arrival_indices = [i for i, e in enumerate(forest.enclosures) if e.parent == 0]
    keys = [()] if geom.temporal_rank == 0 else list(itertools.product(*(range(d) for d in t_dims)))
    out = np.zeros((*t_dims, *s_dims, geom.channels), dtype=np.float64)
    decoded_releases = 0
    for r_idx, key in enumerate(keys):
        if r_idx >= len(arrival_indices):
            break
        a_idx = arrival_indices[r_idx]
        if prog_bp:
            flat = np.asarray(forest.restore_progressive_dense(a_idx), dtype=np.int64)
            if flat.size < total_slice:
                flat = np.pad(flat, (0, total_slice - flat.size))
            stages_q, off = [], 0
            for sz in stage_sizes:
                stages_q.append(flat[off:off + sz])
                off += sz
        else:
            desc = _descendants_in_order(forest.enclosures, a_idx)
            stages_q = [np.asarray(forest.restore_enclosure_dense(g), dtype=np.int64) for g in desc]
            if not stages_q:
                continue
        rec_slice = dyadic_synthesize_hierarchy(stages_q, s_dims, geom.channels, geom.quant_scale, max_levels=max_levels)
        if key:
            out[key] = rec_slice
        else:
            out[...] = rec_slice
        decoded_releases += 1

    if not geom.axis_extents[geom.temporal_rank:]:
        out = out.reshape(*geom.axis_extents, geom.channels)
    info = {
        "releases_total": len(keys),
        "releases_decoded": decoded_releases,
        "progressive_bitplanes": prog_bp,
        "epsilon": eps,
        "strict_valid": forest.strict_valid,
        "pending": forest.pending,
        "wire_bytes": len(wire),
    }
    return out, geom, info


def lower_chirplet_description_to_cca2(payload: bytes) -> bytes:
    """Lower a CHP1 chirplet description into 1-byte-marked progressive CCA3 bit-planes."""
    magic, rank, channels, bits, residual_bits, count, _sigma, _tau = _CHP_HDR.unpack_from(payload, 0)
    if magic != b"CHP1":
        raise ValueError(f"expected CHP1 payload, got {magic!r}")
    field_count = 3 * rank + 2 * channels
    off = _CHP_HDR.size + 4 * rank + 8 * field_count
    meta = payload[:off]
    scalar_count = count * field_count
    byte_count = (scalar_count * bits + 7) // 8
    from ..parametric_chirplet_codec import unpack_chirplet_unsigned_codes
    base = unpack_chirplet_unsigned_codes(payload[off:off + byte_count], scalar_count, bits).astype(np.int64)
    if residual_bits:
        res = unpack_chirplet_unsigned_codes(payload[off + byte_count:], scalar_count, residual_bits).astype(np.int64)
        codes = (base << residual_bits) | res
    else:
        codes = base
    return tokenize_bitplanes(_FOURCC_CHP1, meta, np.ascontiguousarray(codes, dtype=np.int64))


def restore_chirplet_description_from_cca2(wire: bytes) -> bytes:
    """Reconstruct a valid CHP1 description from a full or prefix-truncated CCA3 wire."""
    forest = detokenize(wire)
    root = forest.enclosures[0]
    meta = wire[root.meta_lo + 6 : root.meta_hi]
    _magic, rank, channels, bits, residual_bits, count, _sigma, _tau = _CHP_HDR.unpack_from(meta, 0)
    scalar_count = count * (3 * rank + 2 * channels)
    codes = np.asarray(forest.restore_progressive_dense(0), dtype=np.int64)[:scalar_count]
    from ..parametric_chirplet_codec import pack_chirplet_unsigned_codes
    if residual_bits:
        base = (codes >> residual_bits).astype(np.uint64)
        res = (codes & ((1 << residual_bits) - 1)).astype(np.uint64)
        return meta + pack_chirplet_unsigned_codes(base, bits) + pack_chirplet_unsigned_codes(res, residual_bits)
    return meta + pack_chirplet_unsigned_codes(codes.astype(np.uint64), bits)


def _to_np(x, dtype) -> np.ndarray:
    arr = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    return np.asarray(arr, dtype=dtype)


def lower_product_refinement_to_cca2(
    index,
    packed_rows,
    *,
    quant_scale: float = 256.0,
    progressive_bitplanes: bool = False,
    min_plane: int = 0,
    epsilon: float = 0.0,
) -> bytes:
    """Direct zero-copy-friendly lowering of `ProductRefinementIndex` + `PackedBasisRows` -> CCA2.

    Works on CUDA-constructed Triton `ProductRefinementIndex` outputs as well as CPU/MPS
    relations without importing Triton. Groups roots by their literal ragged
    `temporal_precedence_key` (one CCA2 release per temporal arrival key, automatically
    inheriting the 2-byte `0x01 0x00` Bricken header across equal-shape arrivals), orders
    rows coarse-to-fine by `node_stages`, respects live `valid_counts` lanes only, and
    optionally runs exact `document_coefficient_row_l2_rms_v1` epsilon-ZTC void pruning.
    """
    vals = _to_np(packed_rows.values if hasattr(packed_rows, "values") else packed_rows, np.float64)
    if vals.ndim == 1:
        vals = vals[:, None]
    n_rows, max_w = vals.shape
    layout = packed_rows.layout if hasattr(packed_rows, "layout") else None
    vc = _to_np(layout.valid_counts, np.int64) if (layout is not None and hasattr(layout, "valid_counts")) else np.full(n_rows, max_w, dtype=np.int64)
    row_nodes = _to_np(index.coefficient_node_positions, np.int64)
    node_roots = _to_np(index.node_root_span_positions, np.int64)
    node_stages = _to_np(index.node_stages, np.int64)
    parents = _to_np(index.parent_positions, np.int64)

    # Zero padded lanes strictly beyond valid_counts before quantization / pruning.
    lane_mask = np.arange(max_w, dtype=np.int64)[None, :] < vc[:, None]
    clean_vals = np.where(lane_mask, vals, 0.0)

    if epsilon > 0.0:
        from .epsilon_ztc_pass import compute_critical_epsilon_rows
        crit, _log_eps, _sigma = compute_critical_epsilon_rows(clean_vals, row_nodes, parents, valid_counts=vc)
        keep_node = (crit >= float(epsilon)) | (node_stages == 0)
        keep_row = keep_node[row_nodes]
        clean_vals = np.where(keep_row[:, None], clean_vals, 0.0)

    q_rows = np.rint(clean_vals * quant_scale).astype(np.int64)

    # Extract ragged temporal precedence keys per root span (empty tuple when T = 0).
    rs = index.root_spans
    tk_vals = _to_np(rs.temporal_precedence_key_values, np.int64)
    tk_offs = _to_np(rs.temporal_precedence_key_offsets, np.int64)
    n_roots = int(tk_offs.size - 1)
    root_keys = [tuple(int(x) for x in tk_vals[tk_offs[r] : tk_offs[r + 1]]) for r in range(n_roots)]

    # Group rows by distinct temporal key in exact causal arrival order.
    key_order: list[tuple[int, ...]] = []
    key_to_rows: dict[tuple[int, ...], list[int]] = {}
    for row_idx in range(n_rows):
        k = root_keys[int(node_roots[int(row_nodes[row_idx])])]
        if k not in key_to_rows:
            key_order.append(k)
            key_to_rows[k] = []
        key_to_rows[k].append(row_idx)

    n_stages = int(node_stages.max()) + 1 if node_stages.size else 1
    flags = (1 if progressive_bitplanes else 0) | (2 if epsilon > 0.0 else 0)
    # Compact shared metadata emitted ONCE on outer enclosure via Bricken Pervasion (0 repeated meta bytes).
    shared_meta = _PRI_HDR.pack(b"PRI1", flags, 0, max_w, n_stages, len(key_order), n_rows, float(quant_scale))
    if flags & 2:
        shared_meta += struct.pack("<d", float(epsilon))

    arrivals: list[list[np.ndarray]] = []
    for k in key_order:
        r_idx = np.asarray(key_to_rows[k], dtype=np.int64)
        r_st = node_stages[row_nodes[r_idx]]
        stages_list: list[np.ndarray] = []
        for s in range(n_stages):
            sel = r_idx[r_st == s]
            if sel.size == 0:
                continue
            stages_list.append(np.ascontiguousarray(q_rows[sel].reshape(-1), dtype=np.int64))
        if not stages_list:
            stages_list = [np.zeros(max_w, dtype=np.int64)]
        if progressive_bitplanes:
            arrivals.append([np.ascontiguousarray(np.concatenate(stages_list), dtype=np.int64)])
        else:
            arrivals.append(stages_list)

    return encode_stream(_FOURCC_PRI1, shared_meta, arrivals, progressive_bitplanes=progressive_bitplanes, min_plane=min_plane)


def restore_product_refinement_from_cca2(wire: bytes) -> tuple[np.ndarray, dict]:
    """Decode a PRI1 ProductRefinementIndex CCA3 stream (full or prefix-truncated) back to float64 rows."""
    forest = detokenize(wire)
    if not forest.enclosures:
        raise ValueError("CCA3 wire contains no PRI1 enclosures")
    root = forest.enclosures[0]
    meta = wire[root.meta_lo + 4 : root.meta_hi]
    magic, flags, _pad, max_w, n_stages, n_keys, total_rows, qscale = _PRI_HDR.unpack_from(meta, 0)
    if magic != b"PRI1":
        raise ValueError(f"expected PRI1 metadata, got {magic!r}")
    prog_bp = bool(flags & 1)
    eps = struct.unpack_from("<d", meta, _PRI_HDR.size)[0] if (flags & 2) else 0.0

    inv_scale = 1.0 / qscale
    arrival_indices = [i for i, e in enumerate(forest.enclosures) if e.parent == 0]
    chunks: list[np.ndarray] = []
    for a_idx in arrival_indices:
        if prog_bp:
            flat = np.asarray(forest.restore_progressive_dense(a_idx), dtype=np.int64)
            chunks.append(flat.reshape(-1, max_w).astype(np.float64) * inv_scale)
        else:
            for g in _descendants_in_order(forest.enclosures, a_idx):
                st = np.asarray(forest.restore_enclosure_dense(g), dtype=np.int64)
                chunks.append(st.reshape(-1, max_w).astype(np.float64) * inv_scale)

    out = np.concatenate(chunks, axis=0) if chunks else np.empty((0, max_w), dtype=np.float64)
    if out.shape[0] < total_rows:
        out = np.pad(out, ((0, total_rows - out.shape[0]), (0, 0)))
    elif out.shape[0] > total_rows:
        out = out[:total_rows]
    info = {
        "max_width": max_w,
        "num_stages": n_stages,
        "num_temporal_keys": n_keys,
        "releases_decoded": len(arrival_indices),
        "progressive_bitplanes": prog_bp,
        "epsilon": eps,
        "strict_valid": forest.strict_valid,
        "pending": forest.pending,
        "wire_bytes": len(wire),
    }
    return out, info


__all__ = [
    "FieldGeometry", "RefinementHierarchy",
    "dyadic_analyze_hierarchy", "dyadic_synthesize_hierarchy",
    "lower_chirplet_description_to_cca2", "lower_field_to_cca2",
    "lower_product_refinement_to_cca2",
    "pack_field_meta", "restore_chirplet_description_from_cca2",
    "restore_field_from_cca2", "restore_product_refinement_from_cca2",
    "unpack_field_meta",
]
