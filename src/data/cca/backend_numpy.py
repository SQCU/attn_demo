"""Vectorized NumPy algebra backend for Void-Algebra Closure Codec (CCA3)."""
from __future__ import annotations

import struct

import numpy as np

from .transducer import (
    BIT_ACCUM, BIT_EXTENT, BIT_LEAF, BIT_META, BIT_SPEC, BIT_SUPPORT, BIT_VALUES,
    CLOSE_BYTE, MAGIC, NO_PARENT,
    Forest, Transducer as _Transducer, encode_close, encode_varint, fourcc,
    make_val_spec, pyramid_height,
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

    def unpack_values(self, raw: bytes, n: int, b: int, is_signed: bool) -> np.ndarray:
        if n == 0:
            return np.empty(0, dtype=np.int64)
        if b == 0:
            return np.full(n, 1 if is_signed else 0, dtype=np.int64)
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
        return zigzag_decode(u) if is_signed else u.astype(np.int64)

    def restore_enclosure_dense(self, forest: Forest, enc_idx: int = 0) -> np.ndarray:
        e = forest.enclosures[enc_idx]
        out = np.zeros(e.extent, dtype=np.int64)
        if e.data_hi > e.data_lo:
            out[forest.sites[e.data_lo:e.data_hi]] = forest.values[e.data_lo:e.data_hi]
        return out

    def restore_progressive_dense(self, forest: Forest, root_enc_idx: int = 0) -> np.ndarray:
        root = forest.enclosures[root_enc_idx]
        top_p = forest.wire[root.meta_lo + 4]
        out = np.zeros(root.extent, dtype=np.int64)
        sig_parts: list[np.ndarray] = []
        cur_p = int(top_p)
        seen_first_sig = False
        for i in range(root_enc_idx + 1, len(forest.enclosures)):
            ch = forest.enclosures[i]
            if ch.parent != root_enc_idx:
                if ch.parent == NO_PARENT or ch.parent < root_enc_idx:
                    break
                continue
            if not ch.complete:
                continue
            sites = forest.sites[ch.data_lo:ch.data_hi]
            vals = forest.values[ch.data_lo:ch.data_hi]
            if ch.mark & BIT_SUPPORT:
                if seen_first_sig and not sig_parts:
                    cur_p -= 1
                seen_first_sig = True
                if cur_p < 0:
                    break
                mag = np.int64(1 << cur_p)
                out[sites] = np.where(vals != 0, -mag, mag)
                if sites.size:
                    sig_parts.append(sites)
            elif ch.mark & BIT_VALUES:
                cur_p -= 1
                if cur_p < 0:
                    break
                mag = np.int64(1 << cur_p)
                sig = np.concatenate(sig_parts) if sig_parts else np.empty(0, dtype=np.uint64)
                cnt = min(sig.size, vals.size)
                sel = sig[:cnt][vals[:cnt] != 0]
                out[sel] += np.where(out[sel] < 0, -mag, mag)
        return out

    def restore_bytes(self, forest: Forest, root_enc_idx: int = 0) -> bytes:
        root = forest.enclosures[root_enc_idx]
        if not (root.complete and root.intact):
            raise ValueError("enclosure is not an intact byte tree")
        if root.mark & BIT_LEAF:
            out = np.zeros(root.extent, dtype=np.uint8)
            if root.data_hi > root.data_lo:
                out[forest.sites[root.data_lo:root.data_hi]] = forest.values[root.data_lo:root.data_hi].astype(np.uint8)
            return out.tobytes()
        parts = []
        for i in range(root_enc_idx + 1, len(forest.enclosures)):
            cur = i
            while cur != NO_PARENT and cur != root_enc_idx:
                cur = forest.enclosures[cur].parent
            if cur != root_enc_idx:
                break
            e = forest.enclosures[i]
            if not (e.complete and e.intact):
                raise ValueError("descendant enclosure is not intact")
            if e.extent > 0 and ((e.mark & BIT_SUPPORT) or (e.mark & BIT_VALUES)):
                buf = np.zeros(e.extent, dtype=np.uint8)
                if e.data_hi > e.data_lo:
                    buf[forest.sites[e.data_lo:e.data_hi]] = forest.values[e.data_lo:e.data_hi].astype(np.uint8)
                parts.append(buf.tobytes())
        return b"".join(parts)


_OPS = _NumPyOps()


def _encode_signed_chain(stages: list[np.ndarray], inherited_ext: int | None,
                         inherited_spec: int | None, nest_chain: bool = True) -> bytes:
    if not stages:
        return b""
    def _emit_one(idx: int, cur_ext: int | None, cur_spec: int | None) -> bytes:
        a = np.asarray(stages[idx], dtype=np.int64).reshape(-1)
        n = int(a.size)
        nz = a != 0
        occ = a[nz]
        codes = zigzag_encode(occ)
        bw = _min_width(codes)
        spec = make_val_spec(bw, True)
        is_leaf = (not nest_chain) or (idx + 1 == len(stages))
        has_sup = n > 0
        has_val = occ.size > 0
        need_ext = (cur_ext is None) or (n != cur_ext)
        need_spec = (cur_spec is None) or (spec != cur_spec)
        mark = 0
        if need_ext: mark |= BIT_EXTENT
        if need_spec: mark |= BIT_SPEC
        if has_sup: mark |= BIT_SUPPORT
        if has_val: mark |= BIT_VALUES
        if is_leaf: mark |= BIT_LEAF
        if mark == 0: mark = BIT_LEAF
        parts = [bytes((mark,))]
        if mark & BIT_EXTENT: parts.append(encode_varint(n))
        if mark & BIT_SPEC: parts.append(bytes((spec,)))
        if mark & BIT_SUPPORT: parts.append(_encode_pyramid_from_mask(nz))
        if mark & BIT_VALUES: parts.append(_pack_codes(codes, bw))
        if not is_leaf:
            next_ext = n if (mark & BIT_EXTENT) else cur_ext
            next_spec = spec if (mark & BIT_SPEC) else cur_spec
            parts.append(_emit_one(idx + 1, next_ext, next_spec))
            parts.append(bytes((CLOSE_BYTE,)))
        return b"".join(parts)
    if nest_chain:
        return _emit_one(0, inherited_ext, inherited_spec)
    return b"".join(_emit_one(i, inherited_ext, inherited_spec) for i in range(len(stages)))


def encode_stages(kind_tag: int, meta: bytes, stages: list[np.ndarray], nest_chain: bool = True) -> bytes:
    full_meta = struct.pack("<I", kind_tag) + meta
    is_leaf = not stages
    mark = BIT_EXTENT | BIT_META | (BIT_LEAF if is_leaf else 0)
    parts = [MAGIC, bytes((mark,)), encode_varint(0), encode_varint(len(full_meta)), full_meta]
    if not is_leaf:
        parts.append(_encode_signed_chain(stages, 0, None, nest_chain=nest_chain))
        parts.append(bytes((CLOSE_BYTE,)))
    return b"".join(parts)


def encode_progressive_bitplanes(kind_tag: int, meta: bytes, dense: np.ndarray, min_plane: int = 0) -> bytes:
    a = np.asarray(dense, dtype=np.int64).reshape(-1)
    n = int(a.size)
    mags = np.abs(a).astype(np.uint64)
    max_mag = int(mags.max()) if n else 0
    top_p = (max_mag.bit_length() - 1) if (max_mag and n) else min_plane
    full_meta = struct.pack("<IBB", kind_tag, top_p, min_plane) + meta
    root_spec = make_val_spec(1, False)
    parts = [
        MAGIC,
        bytes((BIT_EXTENT | BIT_SPEC | BIT_META,)),
        encode_varint(n),
        bytes((root_spec,)),
        encode_varint(len(full_meta)),
        full_meta,
    ]
    if max_mag and n:
        sig_mags_list: list[np.ndarray] = []
        for p in range(top_p, min_plane - 1, -1):
            bit = np.uint64(1 << p)
            if sig_mags_list:
                sm = np.concatenate(sig_mags_list)
                ref_bits = ((sm & bit) != 0).astype(np.uint64)
                parts.append(bytes((BIT_VALUES | BIT_LEAF,)))
                parts.append(_pack_codes(ref_bits, 1))
            hi_mask = np.uint64(~((1 << (p + 1)) - 1) & 0xFFFFFFFFFFFFFFFF)
            newly = (mags != 0) & ((mags & hi_mask) == 0) & ((mags & bit) != 0)
            if np.any(newly) or not sig_mags_list:
                signs = (a[newly] < 0).astype(np.uint64)
                mark = BIT_SUPPORT | BIT_LEAF | BIT_ACCUM | (BIT_VALUES if signs.size else 0)
                parts.append(bytes((mark,)))
                parts.append(_encode_pyramid_from_mask(newly))
                if signs.size:
                    parts.append(_pack_codes(signs, 1))
                    sig_mags_list.append(mags[newly])
    parts.append(bytes((CLOSE_BYTE,)))
    return b"".join(parts)


def encode_bytes(data: bytes, kind_tag: int = fourcc(b"BYTE")) -> bytes:
    n = len(data)
    meta = struct.pack("<I", kind_tag)
    spec = make_val_spec(8, False)
    if n == 0:
        mark = BIT_EXTENT | BIT_SPEC | BIT_META | BIT_LEAF
        return b"".join((MAGIC, bytes((mark,)), encode_varint(0), bytes((spec,)), encode_varint(len(meta)), meta))
    arr = np.frombuffer(data, dtype=np.uint8)
    nz = arr != 0
    occ = arr[nz]
    mark = BIT_EXTENT | BIT_SPEC | BIT_META | BIT_SUPPORT | BIT_LEAF | (BIT_VALUES if occ.size else 0)
    parts = [MAGIC, bytes((mark,)), encode_varint(n), bytes((spec,)), encode_varint(len(meta)), meta,
             _encode_pyramid_from_mask(nz)]
    if occ.size:
        parts.append(occ.tobytes())
    return b"".join(parts)


def Transducer() -> _Transducer:
    return _Transducer(_OPS)


def detokenize(wire: bytes) -> Forest:
    t = Transducer()
    t.feed(wire)
    return t.finish()


__all__ = [
    "Forest", "Transducer", "detokenize", "encode_bytes", "encode_close",
    "encode_progressive_bitplanes", "encode_stages", "fourcc",
    "zigzag_decode", "zigzag_encode",
]
