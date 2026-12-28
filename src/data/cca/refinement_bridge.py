"""One coarse-to-fine causal refinement bridge for all modalities -> CCA3 (pure torch)."""
from __future__ import annotations

from array import array
import ctypes
import math
import struct
from typing import NamedTuple

import torch

from ..finite_schedule import butterfly_fold, butterfly_unfold
from ..header import detokenize, stream_writer, tokenize_bitplanes

_FGD_HDR = struct.Struct("<4sBBBHd")
_PRI_CAUSAL_HDR = struct.Struct("<4sBBHId")
_PRI_LEGACY_HDR = struct.Struct("<4sBBHIIId")

_FOURCC_FGD1 = int.from_bytes(b"FGD1", "little")
_FOURCC_PRI1 = int.from_bytes(b"PRI1", "little")
_FOURCC_CHP1 = int.from_bytes(b"CHP1", "little")

_FLAG_PROG_BP, _FLAG_EPSILON, _FLAG_CAUSAL, _FLAG_LOCAL_STAGES, _FLAG_MAX_LEVELS = (1 << i for i in range(5))
_BIT_META = 0x04

_MAX_SAFE_ELEMENTS = 64_000_000
_MAX_SAFE_RANK = 16
_MAX_SAFE_STAGES = 4096


class FieldGeometry(NamedTuple):
    axis_extents: tuple[int, ...]
    temporal_rank: int
    channels: int
    quant_scale: float = 256.0


class RefinementHierarchy(NamedTuple):
    spatial_shape: tuple[int, ...]
    channels: int
    stages: tuple[torch.Tensor, ...]
    stage_shapes: tuple[tuple[int, ...], ...]
    node_parents: torch.Tensor
    stage_node_offsets: tuple[int, ...]


def _i64_array(x: torch.Tensor) -> array:
    t = x.detach().to(device="cpu", dtype=torch.int64).contiguous()
    out = array("q")
    if n := t.numel():
        out.frombytes((ctypes.c_char * (n * 8)).from_address(t.data_ptr()))
    return out


def _as_f64(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        dev = torch.device("cpu") if x.device.type == "mps" else x.device
        return x.detach().to(device=dev, dtype=torch.float64)
    return torch.as_tensor(x, dtype=torch.float64)


def _as_i64(x) -> torch.Tensor:
    raw = x.detach() if isinstance(x, torch.Tensor) else x
    dev = torch.device("cpu") if isinstance(x, torch.Tensor) and x.device.type == "mps" else None
    return torch.as_tensor(raw, dtype=torch.int64, device=dev)


def _pad_or_trim(arr: torch.Tensor, size: int) -> torch.Tensor:
    flat = arr.reshape(-1)
    if flat.numel() < size:
        return torch.nn.functional.pad(flat, (0, size - flat.numel()))
    return flat[:size]


def _clamp_for_max_plane(stages: list[torch.Tensor], max_plane: int | None) -> list[array]:
    if max_plane is None or max_plane >= 63:
        return [_i64_array(st) for st in stages]
    cap = (1 << (max(0, int(max_plane)) + 1)) - 1
    return [_i64_array(st.clamp(-cap, cap)) for st in stages]


def pack_field_meta(
    geom: FieldGeometry,
    *,
    progressive_bitplanes: bool = False,
    epsilon: float = 0.0,
    causal: bool = True,
    max_levels: int | None = None,
) -> bytes:
    flags = (
        (_FLAG_PROG_BP if progressive_bitplanes else 0)
        | (_FLAG_EPSILON if epsilon > 0.0 else 0)
        | (_FLAG_CAUSAL if causal else 0)
        | (_FLAG_MAX_LEVELS if max_levels is not None else 0)
    )
    r, t = len(geom.axis_extents), int(geom.temporal_rank)
    if r == 0 or r > _MAX_SAFE_RANK or not 0 <= t <= r:
        raise ValueError(f"invalid temporal_rank {t} for rank {r}")
    emitted = geom.axis_extents[t:] if causal else geom.axis_extents
    tail = struct.pack("<d", float(epsilon)) if (flags & _FLAG_EPSILON) else b""
    if max_levels is not None:
        tail += struct.pack("<I", max_levels)
    return (
        _FGD_HDR.pack(b"FGD1", r, t, flags, geom.channels, float(geom.quant_scale))
        + (struct.pack(f"<{len(emitted)}I", *emitted) if emitted else b"")
        + tail
    )


def unpack_field_meta(meta: bytes) -> tuple[FieldGeometry, bool, float]:
    if len(meta) < _FGD_HDR.size:
        raise ValueError("truncated FGD1 metadata header")
    magic, r, t, flags, c, qscale = _FGD_HDR.unpack_from(meta, 0)
    if magic != b"FGD1" or r == 0 or r > _MAX_SAFE_RANK or t > r or c == 0 or not math.isfinite(qscale) or qscale <= 0.0:
        raise ValueError(f"invalid FGD1 header fields (R={r}, T={t}, C={c}, qscale={qscale})")
    is_causal = bool(flags & _FLAG_CAUSAL)
    n_ext = (r - t) if is_causal else r
    off = _FGD_HDR.size
    if off + 4 * n_ext > len(meta):
        raise ValueError("truncated FGD1 extents")
    extents = struct.unpack_from(f"<{n_ext}I", meta, off) if n_ext else ()
    off += 4 * n_ext
    eps = 0.0
    if flags & _FLAG_EPSILON:
        if off + 8 > len(meta):
            raise ValueError("truncated FGD1 epsilon")
        val = float(struct.unpack_from("<d", meta, off)[0])
        eps = val if math.isfinite(val) else 0.0
    full = ((0,) * t + tuple(int(x) for x in extents)) if is_causal else tuple(int(x) for x in extents)
    return FieldGeometry(full, int(t), int(c), float(qscale)), bool(flags & _FLAG_PROG_BP), eps


def _try_unpack_field_meta(meta: bytes):
    try:
        geom, prog_bp, eps = unpack_field_meta(meta)
    except ValueError:
        return None
    flags = _FGD_HDR.unpack_from(meta)[3]
    causal = bool(flags & _FLAG_CAUSAL)
    emitted = geom.axis_extents[geom.temporal_rank:] if causal else geom.axis_extents
    if not all(emitted) or math.prod(emitted) * geom.channels > _MAX_SAFE_ELEMENTS:
        return None
    max_levels = None
    if flags & _FLAG_MAX_LEVELS:
        off = _FGD_HDR.size + 4 * len(emitted) + (8 if flags & _FLAG_EPSILON else 0)
        if off + 4 > len(meta):
            return None
        max_levels = struct.unpack_from("<I", meta, off)[0]
    return geom, prog_bp, eps, causal, max_levels


def _decode_status(forest) -> str:
    return "partial_lifted" if forest.lifted_count else ("pending" if forest.pending else "ok")


def _haar1d_fwd(x: torch.Tensor, axis: int) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[axis] & 1:
        x = torch.cat((x, x.select(axis, -1).unsqueeze(axis)), dim=axis)
    s0 = [slice(None)] * x.ndim
    s1 = s0.copy()
    s0[axis], s1[axis] = slice(0, None, 2), slice(1, None, 2)
    return butterfly_fold(x[tuple(s0)], x[tuple(s1)])


def _haar1d_inv(lo: torch.Tensor, hi: torch.Tensor, axis: int, target_len: int) -> torch.Tensor:
    even, odd = butterfly_unfold(lo, hi)
    shape = list(even.shape)
    shape[axis] *= 2
    out = torch.stack((even, odd), dim=axis + 1).reshape(shape)
    return out.narrow(axis, 0, target_len) if shape[axis] > target_len else out


def _nd_haar_level_fwd(x: torch.Tensor, n_spatial: int) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    orig_shape = tuple(x.shape[:n_spatial])
    bands: list[tuple[int, torch.Tensor]] = [(0, x)]
    for ax in range(n_spatial):
        if x.shape[ax] <= 1:
            continue
        bands = [pair for mask, arr in bands for pair in zip((mask, mask | (1 << ax)), _haar1d_fwd(arr, ax))]
    bands.sort(key=lambda pair: pair[0])
    approx = bands[0][1]
    details = (
        torch.stack([b for _, b in bands[1:]], dim=n_spatial)
        if len(bands) > 1
        else approx.new_empty((*approx.shape[:n_spatial], 0, x.shape[-1]))
    )
    return approx, details, orig_shape


def _nd_haar_level_inv(approx: torch.Tensor, details: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
    n_spatial = len(orig_shape)
    active_axes = [ax for ax in range(n_spatial) if orig_shape[ax] > 1]
    if not active_axes:
        return approx
    band_map: dict[int, torch.Tensor] = {0: approx}
    sub_idx = 0
    for m in range(1, 1 << n_spatial):
        if any((m & (1 << ax)) and orig_shape[ax] <= 1 for ax in range(n_spatial)):
            continue
        band_map[m] = details.select(n_spatial, sub_idx)
        sub_idx += 1
    for ax in reversed(active_axes):
        bit = 1 << ax
        band_map = {m: _haar1d_inv(lo, band_map[m | bit], ax, orig_shape[ax]) for m, lo in band_map.items() if not (m & bit)}
    return band_map[0]


def _dyadic_shapes(spatial_shape: tuple[int, ...], max_levels: int | None) -> tuple[list[tuple[int, ...]], tuple[int, ...]]:
    shapes, cur = [], spatial_shape
    while max(cur) > 1 and (max_levels is None or len(shapes) < max_levels):
        shapes.append(cur)
        cur = tuple((d + 1) // 2 if d > 1 else 1 for d in cur)
    return shapes, cur


def dyadic_analyze_hierarchy(
    slice_field,
    quant_scale: float = 256.0,
    max_levels: int | None = None,
) -> RefinementHierarchy:
    """Analyze one non-temporal slice (*S, C) into coarse-to-fine quantized stages + parent tree."""
    arr = _as_f64(slice_field)
    n_spatial, c = arr.ndim - 1, arr.shape[-1]
    spatial_shape = tuple(arr.shape[:n_spatial])
    cur, fine_to_coarse = arr, []
    while max(cur.shape[:n_spatial]) > 1 and (max_levels is None or len(fine_to_coarse) < max_levels):
        approx, details, _orig = _nd_haar_level_fwd(cur, n_spatial)
        if details.shape[n_spatial] == 0:
            break
        fine_to_coarse.append(details)
        cur = approx
    raw_stages = [(cur.unsqueeze(-2), tuple(cur.shape[:n_spatial]))] + [
        (d, tuple(d.shape[:n_spatial])) for d in reversed(fine_to_coarse)
    ]
    stages_q, stage_shapes, parent_parts, node_offsets = [], [], [], [0]
    for s_idx, (band, grid) in enumerate(raw_stages):
        n_nodes = math.prod(grid)
        stages_q.append(torch.round(band * quant_scale).to(torch.int64).reshape(-1))
        stage_shapes.append(tuple(band.shape))
        if s_idx == 0:
            parent_parts.append(torch.full((n_nodes,), -1, dtype=torch.int64))
        else:
            prev_grid, prev_off = raw_stages[s_idx - 1][1], node_offsets[s_idx - 1]
            coords = torch.cartesian_prod(*(torch.arange(d, dtype=torch.int64) for d in grid)).reshape(n_nodes, n_spatial)
            p_flat = torch.zeros(n_nodes, dtype=torch.int64)
            stride = 1
            for ax in range(n_spatial - 1, -1, -1):
                p_coord = (coords[:, ax] >> int(grid[ax] > prev_grid[ax])).clamp_max(prev_grid[ax] - 1)
                p_flat += p_coord * stride
                stride *= prev_grid[ax]
            parent_parts.append(prev_off + p_flat)
        node_offsets.append(node_offsets[-1] + n_nodes)
    return RefinementHierarchy(spatial_shape, c, tuple(stages_q), tuple(stage_shapes),
                               torch.cat(parent_parts), tuple(node_offsets))


def dyadic_synthesize_hierarchy(
    stages_q,
    spatial_shape: tuple[int, ...],
    channels: int,
    quant_scale: float = 256.0,
    max_levels: int | None = None,
) -> torch.Tensor:
    """Invert coarse-to-fine quantized stages back to dense (*spatial_shape, channels) float64."""
    shapes, coarsest = _dyadic_shapes(spatial_shape, max_levels)
    inv_scale = 1.0 / quant_scale
    s0 = _pad_or_trim(_as_i64(stages_q[0]), math.prod(coarsest) * channels) if len(stages_q) else torch.zeros(math.prod(coarsest) * channels, dtype=torch.int64)
    approx = s0.reshape(*coarsest, channels).to(torch.float64) * inv_scale
    for idx, orig_sh in enumerate(reversed(shapes), start=1):
        n_sub = (1 << sum(1 for d in orig_sh if d > 1)) - 1
        grid_sh = tuple((d + 1) // 2 if d > 1 else 1 for d in orig_sh)
        det_sz = math.prod(grid_sh) * n_sub * channels
        if idx < len(stages_q):
            det = _pad_or_trim(_as_i64(stages_q[idx]), det_sz).reshape(*grid_sh, n_sub, channels).to(torch.float64) * inv_scale
        else:
            det = torch.zeros((*grid_sh, n_sub, channels), dtype=torch.float64)
        approx = _nd_haar_level_inv(approx, det, orig_sh)
    return approx


def _dyadic_stage_sizes(spatial_shape: tuple[int, ...], channels: int, max_levels: int | None = None) -> list[int]:
    shapes, coarsest = _dyadic_shapes(spatial_shape, max_levels)
    return [math.prod(coarsest) * channels] + [
        math.prod((d + 1) // 2 if d > 1 else 1 for d in orig) * ((1 << sum(1 for d in orig if d > 1)) - 1) * channels
        for orig in reversed(shapes)
    ]


def _emit_temporal_tree(out, arr, depth, t_rank, geom, *, progressive_bitplanes, min_plane, max_plane, epsilon, max_levels):
    if depth < t_rank:
        for child in arr:
            out.begin_enclosure(has_extent=True)
            _emit_temporal_tree(out, child, depth + 1, t_rank, geom, progressive_bitplanes=progressive_bitplanes,
                                min_plane=min_plane, max_plane=max_plane, epsilon=epsilon, max_levels=max_levels)
            out.end_enclosure()
        return
    hier = dyadic_analyze_hierarchy(arr, quant_scale=geom.quant_scale, max_levels=max_levels)
    stages = hier.stages
    if epsilon > 0.0:
        from ..header import apply_epsilon_ztc
        stages = apply_epsilon_ztc(hier, epsilon).pruned_stages
    out.write_stages(_FOURCC_FGD1, _clamp_for_max_plane(list(stages), max_plane),
                     progressive_bitplanes=progressive_bitplanes, min_plane=min_plane)


def lower_field_to_cca2(
    field,
    geom: FieldGeometry,
    *,
    progressive_bitplanes: bool = False,
    min_plane: int = 0,
    max_plane: int | None = None,
    epsilon: float = 0.0,
    max_levels: int | None = None,
    close_stream: bool = True,
) -> bytes:
    """Lower any (*axis_extents, channels) field into a strictly causal CCA3 stream."""
    arr = _as_f64(field)
    expected = (*geom.axis_extents, geom.channels)
    if tuple(arr.shape) != expected:
        raise ValueError(f"field shape {tuple(arr.shape)} != declared geometry {expected}")
    t_rank = int(geom.temporal_rank)
    if not geom.axis_extents[t_rank:]:
        arr = arr.reshape(*geom.axis_extents[:t_rank], 1, geom.channels)
    meta = pack_field_meta(geom, progressive_bitplanes=progressive_bitplanes, epsilon=epsilon, max_levels=max_levels)
    out = stream_writer()
    out.begin_enclosure(meta=struct.pack("<I", _FOURCC_FGD1) + meta)
    if not t_rank:
        out.begin_enclosure(has_extent=True)
    _emit_temporal_tree(out, arr, 0, t_rank, geom, progressive_bitplanes=progressive_bitplanes,
                        min_plane=min_plane, max_plane=max_plane, epsilon=epsilon, max_levels=max_levels)
    if not t_rank:
        out.end_enclosure()
    out.end_enclosure()
    if close_stream:
        out.write_close_stream()
    return out.bytes()


def _children_by_parent(enclosures) -> dict[int, list[int]]:
    cmap: dict[int, list[int]] = {}
    for i, e in enumerate(enclosures):
        cmap.setdefault(int(e.parent), []).append(i)
    return cmap


def _descendants_in_order(enclosures, root_idx: int) -> list[int]:
    in_subtree = {root_idx}
    out = []
    for i in range(root_idx + 1, len(enclosures)):
        if int(enclosures[i].parent) not in in_subtree:
            break
        in_subtree.add(i)
        out.append(i)
    return out


def _safe_restore(forest, enc_idx: int, elements: int, *, progressive: bool) -> torch.Tensor:
    try:
        fn = forest.restore_progressive_dense if progressive else forest.restore_enclosure_dense
        return torch.tensor(fn(int(enc_idx), limit=elements * 8), dtype=torch.int64)
    except ValueError:
        return torch.empty(0, dtype=torch.int64)


def _collect_arrivals(cmap: dict[int, list[int]], root_idx: int, t_rank: int, is_causal: bool):
    if t_rank == 0:
        kids = cmap.get(root_idx, [])
        return [((), kids[0])] if kids else []
    if not is_causal or t_rank == 1:
        return [((i,), c) for i, c in enumerate(cmap.get(root_idx, []))]
    out = []
    def walk(parent: int, depth: int, prefix: tuple[int, ...]) -> None:
        for i, c in enumerate(cmap.get(parent, [])):
            if depth + 1 == t_rank:
                out.append((prefix + (i,), c))
            else:
                walk(c, depth + 1, prefix + (i,))
    walk(root_idx, 0, ())
    return out


def _unravel_index(flat: int, dims: tuple[int, ...]) -> tuple[int, ...]:
    coords = []
    for d in reversed(dims):
        flat, r = divmod(flat, d)
        coords.append(r)
    return tuple(reversed(coords))


def _decode_arrival_stages(forest, enclosures, cmap, a_idx, stage_sizes, prog_bp):
    if prog_bp:
        encs = cmap.get(a_idx, [])
        if encs and (enclosures[encs[0]].mark & _BIT_META):
            return [_pad_or_trim(_safe_restore(forest, encs[i], sz, progressive=True), sz) if i < len(encs)
                    else torch.zeros(sz, dtype=torch.int64) for i, sz in enumerate(stage_sizes)]
        flat = _pad_or_trim(_safe_restore(forest, a_idx, sum(stage_sizes), progressive=True), sum(stage_sizes))
        return list(flat.split(stage_sizes))
    desc = _descendants_in_order(enclosures, a_idx)
    if not desc:
        return []
    return [_pad_or_trim(_safe_restore(forest, desc[i], sz, progressive=False), sz) if i < len(desc)
            else torch.zeros(sz, dtype=torch.int64) for i, sz in enumerate(stage_sizes)]


def _base_info(forest, raw: bytes, prog_bp: bool, eps: float, status: str) -> dict:
    return {
        "progressive_bitplanes": prog_bp, "epsilon": eps,
        "strict_valid": bool(forest.strict_valid), "pending": bool(forest.pending),
        "lifted_count": int(forest.lifted_count), "wire_bytes": len(raw), "status": status,
    }


def restore_field_from_cca2(
    wire: bytes,
    *,
    max_levels: int | None = None,
    expected_temporal_extents: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, FieldGeometry, dict]:
    """Total decoder over all V* for CCA3 FGD1 field streams."""
    raw = wire if isinstance(wire, bytes) else bytes(wire)
    forest = detokenize(raw)
    def fallback(geom=None, prog_bp=False, eps=0.0, status="lifted_or_empty"):
        return torch.zeros(0, dtype=torch.float64), geom or FieldGeometry((), 0, 0, 1.0), {
            "releases_total": 0, "releases_decoded": 0, **_base_info(forest, raw, prog_bp, eps, status),
        }
    encs = forest.enclosures
    if not encs:
        return fallback(status="no_enclosures")
    root = encs[0]
    if root.meta_lo + 4 > root.meta_hi or root.meta_hi > len(raw):
        return fallback(status="lifted_root_meta")
    parsed = _try_unpack_field_meta(raw[root.meta_lo + 4 : root.meta_hi])
    if parsed is None:
        return fallback(status="invalid_fgd1_meta")
    hdr_geom, prog_bp, eps, is_causal, declared_levels = parsed
    if declared_levels is not None:
        max_levels = declared_levels
    t_rank = hdr_geom.temporal_rank
    orig_s_dims = hdr_geom.axis_extents[t_rank:]
    s_dims = orig_s_dims or (1,)
    stage_sizes = _dyadic_stage_sizes(s_dims, hdr_geom.channels, max_levels=max_levels)
    cmap = _children_by_parent(encs)
    arrivals = _collect_arrivals(cmap, 0, t_rank, is_causal)
    if t_rank == 0:
        t_dims, total_releases = (), 1
    elif expected_temporal_extents is not None:
        t_dims = tuple(int(x) for x in expected_temporal_extents)
        total_releases = math.prod(t_dims) if t_dims else 0
    elif is_causal:
        t_dims = tuple(max(k[ax] for k, _ in arrivals) + 1 for ax in range(t_rank)) if arrivals else (0,) * t_rank
        total_releases = len(arrivals)
    else:
        t_dims = hdr_geom.axis_extents[:t_rank]
        total_releases = math.prod(t_dims) if t_dims else 0
    if max((math.prod(t_dims) if t_dims else 1) * math.prod(s_dims) * hdr_geom.channels, sum(stage_sizes)) > _MAX_SAFE_ELEMENTS:
        return fallback(hdr_geom, prog_bp, eps, "extent_overflow")
    out = torch.zeros((*t_dims, *s_dims, hdr_geom.channels), dtype=torch.float64)
    decoded = 0
    for key, a_idx in arrivals:
        if t_rank > 0:
            if not is_causal and len(key) == 1 and t_rank > 1:
                if key[0] >= total_releases:
                    break
                key = _unravel_index(key[0], t_dims)
            if len(key) != t_rank or any(not 0 <= k < d for k, d in zip(key, t_dims, strict=True)):
                continue
        stages_q = _decode_arrival_stages(forest, encs, cmap, a_idx, stage_sizes, prog_bp)
        if not stages_q:
            continue
        rec = dyadic_synthesize_hierarchy(stages_q, s_dims, hdr_geom.channels, hdr_geom.quant_scale, max_levels=max_levels)
        out[key if key else ...] = rec
        decoded += 1
    if not orig_s_dims:
        out = out.reshape(*t_dims, hdr_geom.channels)
    rec_geom = FieldGeometry(t_dims + orig_s_dims, t_rank, hdr_geom.channels, hdr_geom.quant_scale)
    return out, rec_geom, {
        "releases_total": int(total_releases), "releases_decoded": int(decoded), "causal_header": is_causal,
        **_base_info(forest, raw, prog_bp, eps, _decode_status(forest)),
    }


def lower_chirplet_description_to_cca2(payload: bytes) -> bytes:
    """Lower a CHP1 chirplet description into 1-byte-marked progressive CCA3 bit-planes."""
    from ..header import CHIRPLET_HEADER, chirplet_field_widths, unpack_chirplet_unsigned_codes

    magic, rank, channels, bits, residual_bits, count, _s, _t = CHIRPLET_HEADER.unpack_from(payload)
    if magic != b"CHP1":
        raise ValueError(f"expected CHP1 payload, got {magic!r}")
    field_count = sum(chirplet_field_widths(rank, channels))
    off = CHIRPLET_HEADER.size + 4 * rank + 8 * field_count
    meta, scalar_count = payload[:off], count * field_count
    byte_count = (scalar_count * bits + 7) // 8
    base = torch.tensor(unpack_chirplet_unsigned_codes(payload[off : off + byte_count], scalar_count, bits), dtype=torch.int64)
    if residual_bits:
        res = torch.tensor(unpack_chirplet_unsigned_codes(payload[off + byte_count :], scalar_count, residual_bits), dtype=torch.int64)
        codes = (base << residual_bits) | res
    else:
        codes = base
    return tokenize_bitplanes(_FOURCC_CHP1, meta, _i64_array(codes))


def restore_chirplet_description_from_cca2(wire: bytes, *, return_info: bool = False) -> bytes | tuple[bytes, dict]:
    """Total decoder over all V* for CCA3 CHP1 chirplet descriptions."""
    raw = wire if isinstance(wire, bytes) else bytes(wire)
    forest = detokenize(raw)
    def ret(payload: bytes, status: str):
        return (payload, {"strict_valid": bool(forest.strict_valid), "pending": bool(forest.pending),
                          "lifted_count": int(forest.lifted_count), "wire_bytes": len(raw), "status": status}) if return_info else payload
    encs = forest.enclosures
    if not encs:
        return ret(b"", "no_enclosures")
    root = encs[0]
    if root.meta_lo + 6 > root.meta_hi or root.meta_hi > len(raw):
        return ret(b"", "lifted_root_meta")
    if raw[root.meta_lo : root.meta_lo + 4] != b"CHP1":
        return ret(b"", "invalid_chp1_magic")
    from ..header import CHIRPLET_HEADER, chirplet_field_widths, pack_chirplet_unsigned_codes

    meta = raw[root.meta_lo + 6 : root.meta_hi]
    if len(meta) < CHIRPLET_HEADER.size:
        return ret(b"", "truncated_chp1_meta")
    magic, rank, channels, bits, residual_bits, count, _s, _t = CHIRPLET_HEADER.unpack_from(meta, 0)
    if magic != b"CHP1":
        return ret(b"", "invalid_chp1_magic")
    if not (1 <= rank <= _MAX_SAFE_RANK and 1 <= channels <= 64):
        return ret(b"", "invalid_chp1_geometry")
    if not (1 <= bits <= 32 and residual_bits <= 32):
        return ret(b"", "invalid_chp1_bits")
    field_count = sum(chirplet_field_widths(rank, channels))
    if len(meta) != CHIRPLET_HEADER.size + 4 * rank + 8 * field_count:
        return ret(b"", "truncated_chp1_chart")
    scalar_count = count * field_count
    if scalar_count > _MAX_SAFE_ELEMENTS:
        return ret(b"", "chp1_extent_overflow")
    codes = _safe_restore(forest, 0, scalar_count, progressive=True).reshape(-1)
    if codes.numel() != scalar_count and not forest.pending:
        return ret(b"", "invalid_chp1_extent")
    u_codes = _pad_or_trim(codes, scalar_count) & ((1 << (bits + residual_bits)) - 1)
    if residual_bits:
        payload = (meta + pack_chirplet_unsigned_codes(u_codes >> residual_bits, bits)
                   + pack_chirplet_unsigned_codes(u_codes & ((1 << residual_bits) - 1), residual_bits))
    else:
        payload = meta + pack_chirplet_unsigned_codes(u_codes, bits)
    return ret(payload, _decode_status(forest))


def lower_product_refinement_to_cca2(
    index,
    packed_rows,
    *,
    quant_scale: float = 256.0,
    progressive_bitplanes: bool = False,
    min_plane: int = 0,
    max_plane: int | None = None,
    epsilon: float = 0.0,
    close_stream: bool = True,
) -> bytes:
    """Strictly causal lowering of ProductRefinementIndex + PackedBasisRows -> CCA3."""
    vals = _as_f64(packed_rows.values)
    n_rows, max_w = vals.shape
    vc = _as_i64(packed_rows.layout.valid_counts)
    row_nodes = _as_i64(packed_rows.layout.refinement_node_positions)
    node_roots = _as_i64(index.node_root_span_positions)
    node_stages = _as_i64(index.node_stages)
    parents = _as_i64(index.parent_positions)
    clean_vals = torch.where(torch.arange(max_w, dtype=torch.int64)[None, :] < vc[:, None], vals, torch.zeros((), dtype=torch.float64))

    rs = index.root_spans
    tk_vals, tk_offs = _as_i64(rs.temporal_precedence_key_values).tolist(), _as_i64(rs.temporal_precedence_key_offsets).tolist()
    docs = _as_i64(rs.document_ids).tolist()
    root_keys = [(docs[r], *tk_vals[tk_offs[r] : tk_offs[r + 1]]) for r in range(len(tk_offs) - 1)]
    key_to_win = {key: i for i, key in enumerate(dict.fromkeys(root_keys))}
    node_windows = torch.tensor([key_to_win[k] for k in root_keys], dtype=torch.int64)[node_roots]
    row_window_ids = node_windows[row_nodes]

    if epsilon > 0.0 and n_rows > 0:
        from ..header import RMS_MODE_CAUSAL_WINDOW, compute_critical_epsilon_rows
        crit, _log_eps, _sigmas = compute_critical_epsilon_rows(
            clean_vals, row_nodes, parents, valid_counts=vc,
            rms_mode=RMS_MODE_CAUSAL_WINDOW, window_ids=row_window_ids, node_window_ids=node_windows,
        )
        keep_row = ((crit >= float(epsilon)) | (node_stages == 0))[row_nodes]
        clean_vals = torch.where(keep_row[:, None], clean_vals, torch.zeros((), dtype=torch.float64))

    q_rows = torch.round(clean_vals * quant_scale).to(torch.int64)
    flags = (_FLAG_PROG_BP if progressive_bitplanes else 0) | (_FLAG_EPSILON if epsilon > 0.0 else 0) | _FLAG_CAUSAL | _FLAG_LOCAL_STAGES
    shared_meta = _PRI_CAUSAL_HDR.pack(b"PRI1", flags, 0, max_w, 0, float(quant_scale))
    if flags & _FLAG_EPSILON:
        shared_meta += struct.pack("<d", float(epsilon))

    out = stream_writer()
    out.begin_enclosure(meta=struct.pack("<I", _FOURCC_PRI1) + shared_meta)
    ordered = torch.argsort(row_nodes, stable=True)
    sorted_nodes = row_nodes[ordered]
    if node_windows.numel():
        edges = (node_windows[1:] != node_windows[:-1]).nonzero().flatten() + 1
        starts = torch.cat((torch.zeros(1, dtype=torch.int64), edges, torch.tensor([node_windows.numel()], dtype=torch.int64)))
    else:
        starts = torch.zeros(1, dtype=torch.int64)
    offsets_t = torch.searchsorted(sorted_nodes, starts)
    offsets = offsets_t.tolist()
    n_win = len(offsets) - 1
    if n_win:
        win_ids = torch.arange(n_win, dtype=torch.int64, device=node_stages.device)
        node_seg = torch.repeat_interleave(win_ids, starts.diff())
        win_depths = torch.zeros(n_win, dtype=torch.int64, device=node_stages.device).scatter_reduce_(
            0, node_seg, node_stages, reduce="amax", include_self=True
        ) + 1
        depths_l = win_depths.tolist()
        win_stage_base = torch.cat((torch.zeros(1, dtype=torch.int64, device=node_stages.device), win_depths.cumsum(0)[:-1]))
        row_seg = torch.repeat_interleave(win_ids, offsets_t.diff())
        all_row_stages = node_stages[sorted_nodes]
        all_counts = torch.bincount(win_stage_base[row_seg] + all_row_stages, minlength=sum(depths_l)).tolist()
        q_rows_ordered = q_rows[ordered]
        c_pos = 0
        for k, depth in enumerate(depths_l):
            counts = all_counts[c_pos : c_pos + depth]
            c_pos += depth
            parts = [part.reshape(-1) for part in q_rows_ordered[offsets[k] : offsets[k + 1]].split(counts)]
            out.begin_enclosure(has_extent=True)
            out.write_stages(_FOURCC_PRI1, _clamp_for_max_plane(parts, max_plane),
                             progressive_bitplanes=progressive_bitplanes, min_plane=min_plane)
            out.end_enclosure()
    out.end_enclosure()
    if close_stream:
        out.write_close_stream()
    return out.bytes()


def restore_product_refinement_from_cca2(wire: bytes) -> tuple[torch.Tensor, dict]:
    """Total decoder over all V* for CCA3 PRI1 ProductRefinementIndex streams."""
    raw = wire if isinstance(wire, bytes) else bytes(wire)
    forest = detokenize(raw)
    def fallback(max_w=0, n_stages=0, prog_bp=False, eps=0.0, status="lifted_or_empty"):
        return torch.zeros((0, max_w), dtype=torch.float64), {
            "max_width": max_w, "num_stages": n_stages, "num_temporal_keys": 0,
            "releases_decoded": 0, "stage_row_counts": [],
            **_base_info(forest, raw, prog_bp, eps, status),
        }
    encs = forest.enclosures
    if not encs:
        return fallback(status="no_enclosures")
    root = encs[0]
    if root.meta_lo + 4 > root.meta_hi or root.meta_hi > len(raw):
        return fallback(status="lifted_root_meta")
    meta = raw[root.meta_lo + 4 : root.meta_hi]
    if len(meta) < 6 or meta[:4] != b"PRI1":
        return fallback(status="invalid_pri1_magic")
    flags = meta[4]
    is_causal, prog_bp = bool(flags & _FLAG_CAUSAL), bool(flags & _FLAG_PROG_BP)
    if is_causal:
        if len(meta) < _PRI_CAUSAL_HDR.size:
            return fallback(prog_bp=prog_bp, status="truncated_pri1_meta")
        _m, _f, _p, max_w, n_stages, qscale = _PRI_CAUSAL_HDR.unpack_from(meta, 0)
        hdr_end, declared_keys, declared_rows = _PRI_CAUSAL_HDR.size, None, None
    else:
        if len(meta) < _PRI_LEGACY_HDR.size:
            return fallback(prog_bp=prog_bp, status="truncated_pri1_legacy_meta")
        _m, _f, _p, max_w, n_stages, declared_keys, declared_rows, qscale = _PRI_LEGACY_HDR.unpack_from(meta, 0)
        hdr_end = _PRI_LEGACY_HDR.size
    local_stages = is_causal and bool(flags & _FLAG_LOCAL_STAGES)
    if max_w == 0 or (not local_stages and n_stages == 0) or n_stages > _MAX_SAFE_STAGES:
        return fallback(prog_bp=prog_bp, status="invalid_pri1_geometry")
    if not math.isfinite(qscale) or qscale <= 0.0:
        return fallback(max_w, n_stages, prog_bp, status="invalid_pri1_qscale")
    eps = 0.0
    if flags & _FLAG_EPSILON:
        if hdr_end + 8 > len(meta):
            return fallback(max_w, n_stages, prog_bp, status="truncated_pri1_epsilon")
        val = float(struct.unpack_from("<d", meta, hdr_end)[0])
        eps = val if math.isfinite(val) else 0.0

    inv_scale = 1.0 / qscale
    cmap = _children_by_parent(encs)
    arrivals = cmap.get(0, [])
    chunks, stage_row_counts, total_decoded, max_stages = [], [], 0, n_stages
    for a_idx in arrivals:
        children = cmap.get(a_idx, [])
        cur_stages = len(children) if local_stages else n_stages
        max_stages = max(max_stages, cur_stages)
        if cur_stages > _MAX_SAFE_STAGES:
            return fallback(max_w, max_stages, prog_bp, eps, "invalid_pri1_geometry")
        if prog_bp:
            stage_encs = children if local_stages or (children and encs[children[0]].mark & _BIT_META) else [a_idx]
        else:
            stage_encs = children if local_stages else _descendants_in_order(encs, a_idx)
        counts_a = []
        for stage in stage_encs[:cur_stages]:
            extent = int(encs[stage].extent)
            padded = ((extent + max_w - 1) // max_w) * max_w
            if total_decoded + padded > _MAX_SAFE_ELEMENTS:
                return fallback(max_w, max_stages, prog_bp, eps, "extent_overflow")
            flat = _safe_restore(forest, stage, extent, progressive=prog_bp)
            if flat.numel() != extent:
                return fallback(max_w, max_stages, prog_bp, eps, "invalid_pri1_stage")
            rows_s = _pad_or_trim(flat, padded).reshape(-1, max_w).to(torch.float64) * inv_scale if extent else torch.empty((0, max_w), dtype=torch.float64)
            counts_a.append(rows_s.shape[0])
            total_decoded += rows_s.numel()
            if rows_s.numel():
                chunks.append(rows_s)
        counts_a.extend([0] * (cur_stages - len(counts_a)))
        stage_row_counts.append(tuple(counts_a))
    out = torch.cat(chunks, dim=0) if chunks else torch.empty((0, max_w), dtype=torch.float64)
    if declared_rows is not None and declared_rows <= _MAX_SAFE_ELEMENTS // max(1, max_w):
        if out.shape[0] < declared_rows:
            out = torch.nn.functional.pad(out, (0, 0, 0, declared_rows - out.shape[0]))
        elif out.shape[0] > declared_rows:
            out = out[:declared_rows]
    return out, {
        "max_width": int(max_w), "num_stages": int(max_stages),
        "num_temporal_keys": int(declared_keys if declared_keys is not None else len(arrivals)),
        "releases_decoded": len(arrivals), "stage_row_counts": stage_row_counts,
        "causal_header": is_causal, **_base_info(forest, raw, prog_bp, eps, _decode_status(forest)),
    }


__all__ = [
    "FieldGeometry", "RefinementHierarchy",
    "dyadic_analyze_hierarchy", "dyadic_synthesize_hierarchy",
    "lower_chirplet_description_to_cca2", "lower_field_to_cca2", "lower_product_refinement_to_cca2",
    "pack_field_meta", "restore_chirplet_description_from_cca2",
    "restore_field_from_cca2", "restore_product_refinement_from_cca2", "unpack_field_meta",
]
