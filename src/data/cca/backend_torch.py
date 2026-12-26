"""Vectorized PyTorch algebra backend (CPU / MPS / CUDA) for Closure Codec Algebra (CCA2)."""
from __future__ import annotations

import struct

import torch

from .transducer import (
    ENC_BITPLANE_REF, ENC_BITPLANE_SIG, ENC_RAW_UNSIGNED, ENC_ZIGZAG_NZ,
    FLAG_COMPLETE, HDR_EXPLICIT, HDR_INHERIT, MAGIC, REL_HDR_STRUCT, ROOT_PARENT,
    SPAN_VALUES, STG_STRUCT, TAG_CLOSE, TAG_RELEASE, TAG_STAGE,
    Forest, Transducer as _Transducer, encode_close, fourcc, pyramid_height,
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

    def unpack_values(self, raw: bytes, n: int, b: int, enc: int) -> torch.Tensor:
        if n == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        if b == 0:
            return torch.full((n,), 1 if enc == ENC_ZIGZAG_NZ else 0, dtype=torch.int64, device=self.device)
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
        return zigzag_decode(u) if enc == ENC_ZIGZAG_NZ else u

    def restore_stage_dense(self, forest: Forest, stage_idx: int) -> torch.Tensor:
        out = torch.zeros(forest.stages[stage_idx].extent, dtype=torch.int64, device=self.device)
        for s in forest.spans:
            if s.kind == SPAN_VALUES and s.owner == stage_idx:
                out[forest.sites[s.data_lo:s.data_hi]] = forest.values[s.data_lo:s.data_hi]
                return out
        return out

    def restore_progressive_dense(self, forest: Forest, record_idx: int = 0) -> torch.Tensor:
        rec = forest.records[record_idx]
        n = forest.stages[rec.stage_lo].extent
        out = torch.zeros(n, dtype=torch.int64, device=self.device)
        sig_parts: list[torch.Tensor] = []
        for s in forest.spans:
            if s.kind != SPAN_VALUES or not (rec.stage_lo <= s.owner < rec.stage_hi):
                continue
            if not (s.flags & FLAG_COMPLETE):
                continue
            sd = forest.stages[s.owner]
            sites = forest.sites[s.data_lo:s.data_hi]
            vals = forest.values[s.data_lo:s.data_hi]
            if sd.encoding == ENC_BITPLANE_SIG:
                mag = 1 << sd.bit_width
                out[sites] = torch.where(vals != 0, -mag, mag)
                sig_parts.append(sites)
            elif sd.encoding == ENC_BITPLANE_REF:
                mag = 1 << sd.bit_width
                sig = torch.cat(sig_parts) if sig_parts else torch.empty(0, dtype=torch.int64, device=self.device)
                cnt = min(int(sig.numel()), int(vals.numel()))
                sel = sig[:cnt][vals[:cnt] != 0]
                out[sel] = out[sel] + torch.where(out[sel] < 0, -mag, mag)
            else:
                out[sites] = vals
        return out

    def restore_bytes(self, forest: Forest, record_idx: int = 0) -> bytes:
        rec = forest.records[record_idx]
        if not (rec.complete and rec.intact and rec.meta_hi - rec.meta_lo == 8
                and rec.stage_hi > rec.stage_lo):
            raise ValueError("record is not an intact byte publication")
        length = struct.unpack_from("<Q", forest.wire, rec.meta_lo)[0]
        out = torch.zeros(length, dtype=torch.uint8, device=self.device)
        if rec.stage_hi - rec.stage_lo == 1:
            for s in forest.spans:
                if s.kind == SPAN_VALUES and s.owner == rec.stage_lo:
                    out[forest.sites[s.data_lo:s.data_hi]] = forest.values[s.data_lo:s.data_hi].to(torch.uint8)
                    break
            return out.detach().cpu().numpy().tobytes()
        offs, cur = [], 0
        for g in range(rec.stage_lo, rec.stage_hi):
            offs.append(cur)
            cur += forest.stages[g].extent
        if cur != length:
            raise ValueError("stage extents do not sum to declared length")
        for s in forest.spans:
            if s.kind == SPAN_VALUES and rec.stage_lo <= s.owner < rec.stage_hi:
                base = offs[s.owner - rec.stage_lo]
                out[base + forest.sites[s.data_lo:s.data_hi]] = forest.values[s.data_lo:s.data_hi].to(torch.uint8)
        return out.detach().cpu().numpy().tobytes()


def _encode_release_body(kind_tag: int, meta: bytes, stages: list[tuple[torch.Tensor, int, int, int]],
                         inherit: bool = False) -> bytes:
    parts = [bytes((TAG_RELEASE, HDR_INHERIT))] if inherit else [
        bytes((TAG_RELEASE, HDR_EXPLICIT)), REL_HDR_STRUCT.pack(kind_tag, len(meta)), meta
    ]
    for t, enc, parent, stride in stages:
        a = t.reshape(-1)
        n = int(a.numel())
        nz = a != 0
        occ_vals = a[nz]
        codes = zigzag_encode(occ_vals) if enc == ENC_ZIGZAG_NZ else occ_vals.to(torch.int64)
        bw = 8 if (enc == ENC_RAW_UNSIGNED and a.dtype == torch.uint8) else _min_width_u64(codes)
        parts.append(bytes((TAG_STAGE,)))
        parts.append(STG_STRUCT.pack(n, bw, enc, parent, stride))
        parts.append(_encode_pyramid_from_mask(nz))
        if occ_vals.numel():
            parts.append(_pack_codes(codes, bw))
    parts.append(bytes((TAG_CLOSE,)))
    return b"".join(parts)


def encode_publication(kind_tag: int, meta: bytes,
                       stages: list[tuple[torch.Tensor, int, int, int]]) -> bytes:
    return MAGIC + _encode_release_body(kind_tag, meta, stages, inherit=False)


def encode_stream(releases: list[tuple[int, bytes, list[tuple[torch.Tensor, int, int, int]]]],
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


def encode_progressive_bitplanes(kind_tag: int, meta: bytes, dense: torch.Tensor,
                                 stride: int = 0, min_plane: int = 0) -> bytes:
    a = dense.to(torch.int64).reshape(-1)
    n = int(a.numel())
    mags = a.abs()
    max_mag = int(mags.max().item()) if n else 0
    parts = [MAGIC, bytes((TAG_RELEASE, HDR_EXPLICIT)), REL_HDR_STRUCT.pack(kind_tag, len(meta)), meta]
    if max_mag == 0 or n == 0:
        parts.append(bytes((TAG_STAGE,)))
        parts.append(STG_STRUCT.pack(max(1, n), min_plane, ENC_BITPLANE_SIG, ROOT_PARENT, stride))
        parts.append(b"\x00" * 8)
        parts.append(bytes((TAG_CLOSE,)))
        return b"".join(parts)
    top_p = max_mag.bit_length() - 1
    sig_mags_list: list[torch.Tensor] = []
    stage_count = 0
    last_stage = ROOT_PARENT
    for p in range(top_p, min_plane - 1, -1):
        bit = 1 << p
        if sig_mags_list:
            sm = torch.cat(sig_mags_list)
            ref_bits = ((sm & bit) != 0).to(torch.int64)
            parts.append(bytes((TAG_STAGE,)))
            parts.append(STG_STRUCT.pack(n, p, ENC_BITPLANE_REF, last_stage, stride))
            parts.append(_pack_codes(ref_bits, 1))
            last_stage = stage_count
            stage_count += 1
        hi_mask = -1 << (p + 1)
        newly = (mags != 0) & ((mags & hi_mask) == 0) & ((mags & bit) != 0)
        if bool(newly.any()) or stage_count == 0:
            signs = (a[newly] < 0).to(torch.int64)
            parts.append(bytes((TAG_STAGE,)))
            parts.append(STG_STRUCT.pack(n, p, ENC_BITPLANE_SIG, last_stage, stride))
            parts.append(_encode_pyramid_from_mask(newly))
            if signs.numel():
                parts.append(_pack_codes(signs, 1))
            last_stage = stage_count
            stage_count += 1
            if signs.numel():
                sig_mags_list.append(mags[newly])
    parts.append(bytes((TAG_CLOSE,)))
    return b"".join(parts)


def encode_bytes(data: bytes, kind_tag: int = fourcc(b"BYTE"), device: str = "cpu") -> bytes:
    n = len(data)
    t = (torch.zeros(1, dtype=torch.uint8, device=device) if n == 0
         else torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device))
    return encode_publication(kind_tag, struct.pack("<Q", n), [(t, ENC_RAW_UNSIGNED, ROOT_PARENT, 0)])


def Transducer(device: str = "cpu") -> _Transducer:
    return _Transducer(_TorchOps(device))


def detokenize(wire: bytes, device: str = "cpu") -> Forest:
    t = Transducer(device=device)
    t.feed(wire)
    return t.finish()


__all__ = [
    "ENC_BITPLANE_REF", "ENC_BITPLANE_SIG", "ENC_RAW_UNSIGNED", "ENC_ZIGZAG_NZ",
    "ROOT_PARENT", "Forest", "Transducer", "detokenize", "encode_bytes",
    "encode_close", "encode_progressive_bitplanes", "encode_publication",
    "encode_stream", "fourcc", "zigzag_decode", "zigzag_encode",
]
