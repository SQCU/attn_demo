"""Vectorized PyTorch algebra backend (CPU / MPS / CUDA) for Void-Algebra Closure Codec (CCA3)."""
from __future__ import annotations

import struct

import torch

from .transducer import (
    BIT_ACCUM, BIT_EXTENT, BIT_LEAF, BIT_META, BIT_SPEC, BIT_SUPPORT, BIT_VALUES,
    CLOSE_BYTE, MAGIC, NO_PARENT,
    Forest, Transducer as _Transducer, encode_close, encode_varint, fourcc,
    make_val_spec, pyramid_height,
)

_BITS64_I64 = torch.tensor([1 << k if k < 63 else -(1 << 63) for k in range(64)], dtype=torch.int64)


def _min_width_u64(codes_i64: torch.Tensor) -> int:
    if codes_i64.numel() == 0:
        return 0
    if bool((codes_i64 < 0).any()):
        return 64
    m = int(codes_i64.max().item())
    bits = m.bit_length() if m else 1
    for w in (1, 2, 4, 8, 16, 32, 64):
        if bits <= w:
            return w
    return 64


def zigzag_encode(v: torch.Tensor) -> torch.Tensor:
    v = v.to(torch.int64)
    return ((v << 1) ^ (v >> 63)) - 1


def zigzag_decode(u: torch.Tensor) -> torch.Tensor:
    z = u.to(torch.int64) + 1
    return ((z >> 1) & 0x7FFFFFFFFFFFFFFF) ^ -(z & 1)


def _pack_u64_masks(nz_bool: torch.Tensor) -> torch.Tensor:
    dev = nz_bool.device
    pad = (-nz_bool.numel()) & 63
    if pad:
        nz_bool = torch.cat((nz_bool, torch.zeros(pad, dtype=torch.bool, device=dev)))
    rows = nz_bool.view(-1, 64)
    lo = (rows[:, :63].to(torch.int64) * _BITS64_I64[:63].to(dev)).sum(dim=1, dtype=torch.int64)
    return lo | (rows[:, 63].to(torch.int64) << 63)


def _pack_codes(codes: torch.Tensor, b: int) -> bytes:
    n = codes.numel()
    if n == 0 or b == 0:
        return b""
    c = codes.detach().cpu()
    match b:
        case 8:  return c.to(torch.uint8).numpy().tobytes()
        case 16: return c.to(torch.int16).numpy().astype("<i2", copy=False).tobytes()
        case 32: return c.to(torch.int32).numpy().astype("<i4", copy=False).tobytes()
        case 64: return c.to(torch.int64).numpy().astype("<i8", copy=False).tobytes()
        case 4:
            a = torch.cat((c, torch.zeros(n & 1, dtype=torch.int64))) if (n & 1) else c
            p = a.to(torch.uint8).view(-1, 2)
            return ((p[:, 0] & 0xF) | ((p[:, 1] & 0xF) << 4)).numpy().tobytes()
        case 2:
            pad = (-n) & 3
            a = torch.cat((c, torch.zeros(pad, dtype=torch.int64))) if pad else c
            p = a.to(torch.uint8).view(-1, 4)
            return ((p[:, 0] & 3) | ((p[:, 1] & 3) << 2) | ((p[:, 2] & 3) << 4) | ((p[:, 3] & 3) << 6)).numpy().tobytes()
        case 1:
            pad = (-n) & 7
            a = torch.cat((c, torch.zeros(pad, dtype=torch.int64))) if pad else c
            p = (a.to(torch.uint8) & 1).view(-1, 8)
            return (p << torch.arange(8, dtype=torch.uint8)).sum(dim=1, dtype=torch.uint8).numpy().tobytes()
    raise ValueError(f"unsupported bit width {b}")


def _encode_pyramid_from_mask(nz: torch.Tensor) -> bytes:
    n = int(nz.numel())
    h = pyramid_height(n)
    levels = [_pack_u64_masks(nz)]
    for _ in range(h - 1):
        levels.append(_pack_u64_masks(levels[-1] != 0))
    root_i64 = levels[-1][:1].detach().cpu()
    out = [root_i64.numpy().astype("<i8", copy=False).tobytes()]
    if int(root_i64[0].item()) != 0:
        for l in range(h - 2, -1, -1):
            lv = levels[l]
            out.append(lv[lv != 0].detach().cpu().numpy().astype("<i8", copy=False).tobytes())
    return b"".join(out)


class _TorchOps:
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.bits64 = _BITS64_I64.to(self.device)

    def zero_base(self) -> torch.Tensor:
        return torch.zeros(1, dtype=torch.int64, device=self.device)

    def expand_words(self, raw_buf, lvl_bases, k0: int, count: int,
                     extent: int, shift: int, is_root: bool):
        words = torch.frombuffer(bytearray(raw_buf), dtype=torch.int64)[:count].to(self.device)
        bases = lvl_bases[k0:k0 + count]
        step = 1 << shift
        rem = (extent - bases).clamp_min(0)
        lanes = (rem + step - 1) >> shift
        vmask = torch.where(lanes >= 64, torch.full_like(lanes, -1),
                            (torch.ones_like(lanes) << lanes.clamp_max(63)) - 1)
        bad = (words & ~vmask) != 0
        if not is_root:
            bad = bad | (words == 0)
        if bool(bad.any()):
            return int(torch.nonzero(bad, as_tuple=False)[0, 0].item()), None
        nz = torch.nonzero((words.unsqueeze(1) & self.bits64) != 0, as_tuple=False)
        return -1, (bases[nz[:, 0]] + (nz[:, 1] << shift) if nz.numel() else None)

    def concat_sites(self, parts: list[torch.Tensor]) -> tuple[torch.Tensor, int]:
        t = torch.cat(parts) if parts else torch.empty(0, dtype=torch.int64, device=self.device)
        return t, int(t.numel())

    def concat_values(self, parts: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(parts) if parts else torch.empty(0, dtype=torch.int64, device=self.device)

    def unpack_values(self, raw: bytes, n: int, b: int, is_signed: bool) -> torch.Tensor:
        if n == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        if b == 0:
            return torch.full((n,), 1 if is_signed else 0, dtype=torch.int64, device=self.device)
        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(self.device)
        match b:
            case 8:  u = buf[:n].to(torch.int64)
            case 16: u = buf[:n * 2].view(torch.int16).to(torch.int64) & 0xFFFF
            case 32: u = buf[:n * 4].view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            case 64: u = buf[:n * 8].view(torch.int64).clone()
            case 4:  u = torch.stack((buf & 0xF, buf >> 4), dim=1).reshape(-1)[:n].to(torch.int64)
            case 2:  u = torch.stack([(buf >> (2 * k)) & 3 for k in range(4)], dim=1).reshape(-1)[:n].to(torch.int64)
            case 1:  u = torch.stack([(buf >> k) & 1 for k in range(8)], dim=1).reshape(-1)[:n].to(torch.int64)
            case _:  raise ValueError(f"unsupported bit width {b}")
        return zigzag_decode(u) if is_signed else u

    def restore_enclosure_dense(self, forest: Forest, enc_idx: int = 0) -> torch.Tensor:
        e = forest.enclosures[enc_idx]
        out = torch.zeros(e.extent, dtype=torch.int64, device=self.device)
        if e.data_hi > e.data_lo:
            out[forest.sites[e.data_lo:e.data_hi]] = forest.values[e.data_lo:e.data_hi]
        return out

    def restore_progressive_dense(self, forest: Forest, root_enc_idx: int = 0) -> torch.Tensor:
        root = forest.enclosures[root_enc_idx]
        top_p = forest.wire[root.meta_lo + 4]
        out = torch.zeros(root.extent, dtype=torch.int64, device=self.device)
        sig_parts: list[torch.Tensor] = []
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
                mag = 1 << cur_p
                out[sites] = torch.where(vals != 0, -mag, mag)
                if sites.numel():
                    sig_parts.append(sites)
            elif ch.mark & BIT_VALUES:
                cur_p -= 1
                if cur_p < 0:
                    break
                mag = 1 << cur_p
                sig = torch.cat(sig_parts) if sig_parts else torch.empty(0, dtype=torch.int64, device=self.device)
                cnt = min(int(sig.numel()), int(vals.numel()))
                sel = sig[:cnt][vals[:cnt] != 0]
                out[sel] = out[sel] + torch.where(out[sel] < 0, -mag, mag)
        return out

    def restore_bytes(self, forest: Forest, root_enc_idx: int = 0) -> bytes:
        root = forest.enclosures[root_enc_idx]
        if not (root.complete and root.intact):
            raise ValueError("enclosure is not an intact byte tree")
        if root.mark & BIT_LEAF:
            out = torch.zeros(root.extent, dtype=torch.uint8, device=self.device)
            if root.data_hi > root.data_lo:
                out[forest.sites[root.data_lo:root.data_hi]] = forest.values[root.data_lo:root.data_hi].to(torch.uint8)
            return out.detach().cpu().numpy().tobytes()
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
                buf = torch.zeros(e.extent, dtype=torch.uint8, device=self.device)
                if e.data_hi > e.data_lo:
                    buf[forest.sites[e.data_lo:e.data_hi]] = forest.values[e.data_lo:e.data_hi].to(torch.uint8)
                parts.append(buf.detach().cpu().numpy().tobytes())
        return b"".join(parts)


def _encode_signed_chain(stages: list[torch.Tensor], inherited_ext: int | None,
                         inherited_spec: int | None, nest_chain: bool = True) -> bytes:
    if not stages:
        return b""
    def _emit_one(idx: int, cur_ext: int | None, cur_spec: int | None) -> bytes:
        a = stages[idx].to(torch.int64).reshape(-1)
        n = int(a.numel())
        nz = a != 0
        occ = a[nz]
        codes = zigzag_encode(occ)
        bw = _min_width_u64(codes)
        spec = make_val_spec(bw, True)
        is_leaf = (not nest_chain) or (idx + 1 == len(stages))
        has_sup = n > 0
        has_val = occ.numel() > 0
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


def encode_stages(kind_tag: int, meta: bytes, stages: list[torch.Tensor], nest_chain: bool = True) -> bytes:
    full_meta = struct.pack("<I", kind_tag) + meta
    is_leaf = not stages
    mark = BIT_EXTENT | BIT_META | (BIT_LEAF if is_leaf else 0)
    parts = [MAGIC, bytes((mark,)), encode_varint(0), encode_varint(len(full_meta)), full_meta]
    if not is_leaf:
        parts.append(_encode_signed_chain(stages, 0, None, nest_chain=nest_chain))
        parts.append(bytes((CLOSE_BYTE,)))
    return b"".join(parts)


def encode_progressive_bitplanes(kind_tag: int, meta: bytes, dense: torch.Tensor, min_plane: int = 0) -> bytes:
    a = dense.to(torch.int64).reshape(-1)
    n = int(a.numel())
    mags = a.abs()
    max_mag = int(mags.max().item()) if n else 0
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
        sig_mags_list: list[torch.Tensor] = []
        for p in range(top_p, min_plane - 1, -1):
            bit = 1 << p
            if sig_mags_list:
                sm = torch.cat(sig_mags_list)
                ref_bits = ((sm & bit) != 0).to(torch.int64)
                parts.append(bytes((BIT_VALUES | BIT_LEAF,)))
                parts.append(_pack_codes(ref_bits, 1))
            hi_mask = -1 << (p + 1)
            newly = (mags != 0) & ((mags & hi_mask) == 0) & ((mags & bit) != 0)
            if bool(newly.any()) or not sig_mags_list:
                signs = (a[newly] < 0).to(torch.int64)
                mark = BIT_SUPPORT | BIT_LEAF | BIT_ACCUM | (BIT_VALUES if signs.numel() else 0)
                parts.append(bytes((mark,)))
                parts.append(_encode_pyramid_from_mask(newly))
                if signs.numel():
                    parts.append(_pack_codes(signs, 1))
                    sig_mags_list.append(mags[newly])
    parts.append(bytes((CLOSE_BYTE,)))
    return b"".join(parts)


def encode_bytes(data: bytes, kind_tag: int = fourcc(b"BYTE"), device: str = "cpu") -> bytes:
    n = len(data)
    meta = struct.pack("<I", kind_tag)
    spec = make_val_spec(8, False)
    if n == 0:
        mark = BIT_EXTENT | BIT_SPEC | BIT_META | BIT_LEAF
        return b"".join((MAGIC, bytes((mark,)), encode_varint(0), bytes((spec,)), encode_varint(len(meta)), meta))
    t = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)
    nz = t != 0
    occ = t[nz]
    mark = BIT_EXTENT | BIT_SPEC | BIT_META | BIT_SUPPORT | BIT_LEAF | (BIT_VALUES if occ.numel() else 0)
    parts = [MAGIC, bytes((mark,)), encode_varint(n), bytes((spec,)), encode_varint(len(meta)), meta,
             _encode_pyramid_from_mask(nz)]
    if occ.numel():
        parts.append(occ.detach().cpu().numpy().tobytes())
    return b"".join(parts)


def Transducer(device: str = "cpu") -> _Transducer:
    return _Transducer(_TorchOps(device))


def detokenize(wire: bytes, device: str = "cpu") -> Forest:
    t = Transducer(device=device)
    t.feed(wire)
    return t.finish()


__all__ = [
    "Forest", "Transducer", "detokenize", "encode_bytes", "encode_close",
    "encode_progressive_bitplanes", "encode_stages", "fourcc",
    "zigzag_decode", "zigzag_encode",
]
