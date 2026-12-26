"""Vectorized NumPy algebra backend for Closure Codec Algebra (CCA2)."""
from __future__ import annotations

import struct

import numpy as np

from .transducer import (
    ENC_BITPLANE_REF, ENC_BITPLANE_SIG, ENC_RAW_UNSIGNED, ENC_ZIGZAG_NZ,
    FLAG_COMPLETE, HDR_EXPLICIT, HDR_INHERIT, MAGIC, REL_HDR_STRUCT, ROOT_PARENT,
    SPAN_VALUES, STG_STRUCT, TAG_CLOSE, TAG_RELEASE, TAG_STAGE,
    Forest, Transducer as _Transducer, encode_close, fourcc, pyramid_height,
)

_BITS64 = np.uint64(1) << np.arange(64, dtype=np.uint64)


def _min_width(codes: np.ndarray) -> int:
    if codes.size == 0:
        return 0
    m = int(codes.max())
    bits = m.bit_length() if m else 1
    for w in (1, 2, 4, 8, 16, 32, 64):
        if bits <= w:
            return w
    return 64


def zigzag_encode(v: np.ndarray) -> np.ndarray:
    u = v.astype(np.int64, copy=False)
    return ((u.view(np.uint64) << np.uint64(1)) ^ (u >> np.int64(63)).view(np.uint64)) - np.uint64(1)


def zigzag_decode(u: np.ndarray) -> np.ndarray:
    z = u.astype(np.uint64, copy=False) + np.uint64(1)
    return ((z >> np.uint64(1)) ^ (np.uint64(0) - (z & np.uint64(1)))).view(np.int64)


def _pack_u64_masks(nz_bool: np.ndarray) -> np.ndarray:
    pad = (-nz_bool.size) & 63
    if pad:
        nz_bool = np.concatenate((nz_bool, np.zeros(pad, dtype=np.bool_)))
    return (nz_bool.reshape(-1, 64).astype(np.uint64) * _BITS64).sum(axis=1, dtype=np.uint64)


def _pack_codes(codes: np.ndarray, b: int) -> bytes:
    n = codes.size
    if n == 0 or b == 0:
        return b""
    match b:
        case 8:  return codes.astype("<u1").tobytes()
        case 16: return codes.astype("<u2").tobytes()
        case 32: return codes.astype("<u4").tobytes()
        case 64: return codes.astype("<u8").tobytes()
        case 4:
            a = np.concatenate((codes, np.zeros(n & 1, dtype=np.uint64))) if (n & 1) else codes
            p = a.astype(np.uint8).reshape(-1, 2)
            return ((p[:, 0] & 0xF) | ((p[:, 1] & 0xF) << 4)).tobytes()
        case 2:
            pad = (-n) & 3
            a = np.concatenate((codes, np.zeros(pad, dtype=np.uint64))) if pad else codes
            p = a.astype(np.uint8).reshape(-1, 4)
            return ((p[:, 0] & 3) | ((p[:, 1] & 3) << 2) | ((p[:, 2] & 3) << 4) | ((p[:, 3] & 3) << 6)).tobytes()
        case 1:
            return np.packbits(codes.astype(np.uint8), bitorder="little").tobytes()
    raise ValueError(f"unsupported bit width {b}")


def _encode_pyramid_from_mask(nz: np.ndarray) -> bytes:
    n = int(nz.size)
    h = pyramid_height(n)
    levels = [_pack_u64_masks(nz)]
    for _ in range(h - 1):
        levels.append(_pack_u64_masks(levels[-1] != 0))
    root = levels[-1][:1].astype("<u8")
    out = [root.tobytes()]
    if int(root[0]) != 0:
        for l in range(h - 2, -1, -1):
            lv = levels[l]
            out.append(lv[lv != 0].astype("<u8").tobytes())
    return b"".join(out)


class _NumPyOps:
    def zero_base(self) -> np.ndarray:
        return np.zeros(1, dtype=np.uint64)

    def expand_words(self, raw_buf, lvl_bases, k0: int, count: int,
                     extent: int, shift: int, is_root: bool):
        words = np.frombuffer(raw_buf, dtype="<u8", count=count)
        bases = lvl_bases[k0:k0 + count]
        step = np.uint64(1 << shift)
        rem = np.where(bases < extent, extent - bases, np.uint64(0))
        lanes = (rem + step - np.uint64(1)) >> np.uint64(shift)
        vmask = np.where(lanes >= 64, np.uint64(0xFFFFFFFFFFFFFFFF),
                         (np.uint64(1) << np.minimum(lanes, 63).astype(np.uint64)) - np.uint64(1))
        bad = (words & ~vmask) != 0
        if not is_root:
            bad |= (words == 0)
        if np.any(bad):
            return int(np.argmax(bad)), None
        wi, bi = np.nonzero((words[:, None] & _BITS64) != 0)
        return -1, (bases[wi] + (bi.astype(np.uint64) << np.uint64(shift)) if wi.size else None)

    def concat_sites(self, parts: list[np.ndarray]) -> tuple[np.ndarray, int]:
        arr = np.concatenate(parts) if parts else np.empty(0, dtype=np.uint64)
        return arr, int(arr.size)

    def concat_values(self, parts: list[np.ndarray]) -> np.ndarray:
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    def unpack_values(self, raw: bytes, n: int, b: int, enc: int) -> np.ndarray:
        if n == 0:
            return np.empty(0, dtype=np.int64)
        if b == 0:
            return np.full(n, 1 if enc == ENC_ZIGZAG_NZ else 0, dtype=np.int64)
        match b:
            case 8:  u = np.frombuffer(raw, dtype="<u1", count=n).astype(np.uint64)
            case 16: u = np.frombuffer(raw, dtype="<u2", count=n).astype(np.uint64)
            case 32: u = np.frombuffer(raw, dtype="<u4", count=n).astype(np.uint64)
            case 64: u = np.frombuffer(raw, dtype="<u8", count=n).copy()
            case 4:
                buf = np.frombuffer(raw, dtype=np.uint8)
                u = np.empty(buf.size * 2, dtype=np.uint64)
                u[0::2], u[1::2] = buf & 0xF, buf >> 4
                u = u[:n]
            case 2:
                buf = np.frombuffer(raw, dtype=np.uint8)
                u = np.empty(buf.size * 4, dtype=np.uint64)
                for k in range(4):
                    u[k::4] = (buf >> (2 * k)) & 3
                u = u[:n]
            case 1:
                u = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[:n].astype(np.uint64)
            case _:
                raise ValueError(f"unsupported bit width {b}")
        return zigzag_decode(u) if enc == ENC_ZIGZAG_NZ else u.astype(np.int64)

    def restore_stage_dense(self, forest: Forest, stage_idx: int) -> np.ndarray:
        out = np.zeros(forest.stages[stage_idx].extent, dtype=np.int64)
        for s in forest.spans:
            if s.kind == SPAN_VALUES and s.owner == stage_idx:
                out[forest.sites[s.data_lo:s.data_hi]] = forest.values[s.data_lo:s.data_hi]
                return out
        return out

    def restore_progressive_dense(self, forest: Forest, record_idx: int = 0) -> np.ndarray:
        rec = forest.records[record_idx]
        n = forest.stages[rec.stage_lo].extent
        out = np.zeros(n, dtype=np.int64)
        sig_parts: list[np.ndarray] = []
        for s in forest.spans:
            if s.kind != SPAN_VALUES or not (rec.stage_lo <= s.owner < rec.stage_hi):
                continue
            if not (s.flags & FLAG_COMPLETE):
                continue
            sd = forest.stages[s.owner]
            sites = forest.sites[s.data_lo:s.data_hi]
            vals = forest.values[s.data_lo:s.data_hi]
            if sd.encoding == ENC_BITPLANE_SIG:
                mag = np.int64(1 << sd.bit_width)
                out[sites] = np.where(vals != 0, -mag, mag)
                sig_parts.append(sites)
            elif sd.encoding == ENC_BITPLANE_REF:
                mag = np.int64(1 << sd.bit_width)
                sig = np.concatenate(sig_parts) if sig_parts else np.empty(0, dtype=np.uint64)
                cnt = min(sig.size, vals.size)
                sel = sig[:cnt][vals[:cnt] != 0]
                out[sel] += np.where(out[sel] < 0, -mag, mag)
            else:
                out[sites] = vals
        return out

    def restore_bytes(self, forest: Forest, record_idx: int = 0) -> bytes:
        rec = forest.records[record_idx]
        if not (rec.complete and rec.intact and rec.meta_hi - rec.meta_lo == 8
                and rec.stage_hi > rec.stage_lo):
            raise ValueError("record is not an intact byte publication")
        length = struct.unpack_from("<Q", forest.wire, rec.meta_lo)[0]
        out = np.zeros(length, dtype=np.uint8)
        if rec.stage_hi - rec.stage_lo == 1:
            for s in forest.spans:
                if s.kind == SPAN_VALUES and s.owner == rec.stage_lo:
                    out[forest.sites[s.data_lo:s.data_hi]] = forest.values[s.data_lo:s.data_hi].astype(np.uint8)
                    break
            return out.tobytes()
        offs, cur = [], 0
        for g in range(rec.stage_lo, rec.stage_hi):
            offs.append(cur)
            cur += forest.stages[g].extent
        if cur != length:
            raise ValueError("stage extents do not sum to declared length")
        for s in forest.spans:
            if s.kind == SPAN_VALUES and rec.stage_lo <= s.owner < rec.stage_hi:
                base = offs[s.owner - rec.stage_lo]
                out[base + forest.sites[s.data_lo:s.data_hi]] = forest.values[s.data_lo:s.data_hi].astype(np.uint8)
        return out.tobytes()


_OPS = _NumPyOps()


def _encode_release_body(kind_tag: int, meta: bytes, stages: list[tuple[np.ndarray, int, int, int]],
                         inherit: bool = False) -> bytes:
    parts = [bytes((TAG_RELEASE, HDR_INHERIT))] if inherit else [
        bytes((TAG_RELEASE, HDR_EXPLICIT)), REL_HDR_STRUCT.pack(kind_tag, len(meta)), meta
    ]
    for arr, enc, parent, stride in stages:
        a = np.asarray(arr)
        n = int(a.size)
        nz = a != 0
        occ_vals = a[nz]
        codes = zigzag_encode(occ_vals) if enc == ENC_ZIGZAG_NZ else occ_vals.astype(np.uint64, copy=False)
        bw = 8 if (enc == ENC_RAW_UNSIGNED and a.dtype == np.uint8) else _min_width(codes)
        parts.append(bytes((TAG_STAGE,)))
        parts.append(STG_STRUCT.pack(n, bw, enc, parent, stride))
        parts.append(_encode_pyramid_from_mask(nz))
        if occ_vals.size:
            parts.append(_pack_codes(codes, bw))
    parts.append(bytes((TAG_CLOSE,)))
    return b"".join(parts)


def encode_publication(kind_tag: int, meta: bytes, stages: list[tuple[np.ndarray, int, int, int]]) -> bytes:
    return MAGIC + _encode_release_body(kind_tag, meta, stages, inherit=False)


def encode_stream(releases: list[tuple[int, bytes, list[tuple[np.ndarray, int, int, int]]]],
                  close_stream: bool = True) -> bytes:
    out = [MAGIC]
    prev = None
    for ktag, meta, stages in releases:
        inherit = prev is not None and prev == (ktag, meta)
        out.append(_encode_release_body(ktag, meta, stages, inherit=inherit))
        prev = (ktag, meta)
    if close_stream:
        out.append(bytes((TAG_CLOSE,)))
    return b"".join(out)


def encode_progressive_bitplanes(kind_tag: int, meta: bytes, dense: np.ndarray,
                                 stride: int = 0, min_plane: int = 0) -> bytes:
    a = np.asarray(dense, dtype=np.int64).reshape(-1)
    n = int(a.size)
    mags = np.abs(a).astype(np.uint64)
    max_mag = int(mags.max()) if n else 0
    parts = [MAGIC, bytes((TAG_RELEASE, HDR_EXPLICIT)), REL_HDR_STRUCT.pack(kind_tag, len(meta)), meta]
    if max_mag == 0 or n == 0:
        parts.append(bytes((TAG_STAGE,)))
        parts.append(STG_STRUCT.pack(max(1, n), min_plane, ENC_BITPLANE_SIG, ROOT_PARENT, stride))
        parts.append(b"\x00" * 8)
        parts.append(bytes((TAG_CLOSE,)))
        return b"".join(parts)
    top_p = max_mag.bit_length() - 1
    sig_mags_list: list[np.ndarray] = []
    stage_count = 0
    last_stage = ROOT_PARENT
    for p in range(top_p, min_plane - 1, -1):
        bit = np.uint64(1 << p)
        if sig_mags_list:
            sm = np.concatenate(sig_mags_list)
            ref_bits = ((sm & bit) != 0).astype(np.uint64)
            parts.append(bytes((TAG_STAGE,)))
            parts.append(STG_STRUCT.pack(n, p, ENC_BITPLANE_REF, last_stage, stride))
            parts.append(_pack_codes(ref_bits, 1))
            last_stage = stage_count
            stage_count += 1
        hi_mask = np.uint64(~((1 << (p + 1)) - 1) & 0xFFFFFFFFFFFFFFFF)
        newly = (mags != 0) & ((mags & hi_mask) == 0) & ((mags & bit) != 0)
        if np.any(newly) or stage_count == 0:
            signs = (a[newly] < 0).astype(np.uint64)
            parts.append(bytes((TAG_STAGE,)))
            parts.append(STG_STRUCT.pack(n, p, ENC_BITPLANE_SIG, last_stage, stride))
            parts.append(_encode_pyramid_from_mask(newly))
            if signs.size:
                parts.append(_pack_codes(signs, 1))
            last_stage = stage_count
            stage_count += 1
            if signs.size:
                sig_mags_list.append(mags[newly])
    parts.append(bytes((TAG_CLOSE,)))
    return b"".join(parts)


def encode_bytes(data: bytes, kind_tag: int = fourcc(b"BYTE")) -> bytes:
    n = len(data)
    arr = np.zeros(1, dtype=np.uint8) if n == 0 else np.frombuffer(data, dtype=np.uint8)
    return encode_publication(kind_tag, struct.pack("<Q", n), [(arr, ENC_RAW_UNSIGNED, ROOT_PARENT, 0)])


def Transducer() -> _Transducer:
    return _Transducer(_OPS)


def detokenize(wire: bytes) -> Forest:
    t = Transducer()
    t.feed(wire)
    return t.finish()


__all__ = [
    "ENC_BITPLANE_REF", "ENC_BITPLANE_SIG", "ENC_RAW_UNSIGNED", "ENC_ZIGZAG_NZ",
    "ROOT_PARENT", "Forest", "Transducer", "detokenize", "encode_bytes",
    "encode_close", "encode_progressive_bitplanes", "encode_publication",
    "encode_stream", "fourcc", "zigzag_decode", "zigzag_encode",
]
