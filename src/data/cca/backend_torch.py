"""Vectorized PyTorch algebra backend (CPU / MPS / CUDA) for Closure Codec Algebra (CCA1)."""
from __future__ import annotations

import struct

import torch

from .transducer import (
    ENC_RAW_UNSIGNED, ENC_ZIGZAG_NZ, HDR_STRUCT, MAGIC, ROOT_PARENT, SPAN_VALUES, STG_STRUCT,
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


def encode_publication(kind_tag: int, meta: bytes,
                       stages: list[tuple[torch.Tensor, int, int, int]]) -> bytes:
    descs, body = [], []
    for t, enc, parent, stride in stages:
        a = t.reshape(-1)
        n = int(a.numel())
        h = pyramid_height(n)
        nz = a != 0
        levels = [_pack_u64_masks(nz)]
        for _ in range(h - 1):
            levels.append(_pack_u64_masks(levels[-1] != 0))
        occ_vals = a[nz]
        codes = zigzag_encode(occ_vals) if enc == ENC_ZIGZAG_NZ else occ_vals.to(torch.int64)
        bw = 8 if (enc == ENC_RAW_UNSIGNED and a.dtype == torch.uint8) else _min_width_u64(codes)
        descs.append(STG_STRUCT.pack(n, bw, enc, parent, stride))
        root_i64 = levels[-1][:1].detach().cpu()
        body.append(root_i64.numpy().astype("<i8", copy=False).tobytes())
        if int(root_i64[0].item()) != 0:
            for l in range(h - 2, -1, -1):
                lv = levels[l]
                body.append(lv[lv != 0].detach().cpu().numpy().astype("<i8", copy=False).tobytes())
            body.append(_pack_codes(codes, bw))
    return b"".join((HDR_STRUCT.pack(MAGIC, len(descs), len(meta), kind_tag, 0), *descs, meta, *body))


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
    "ENC_RAW_UNSIGNED", "ENC_ZIGZAG_NZ", "ROOT_PARENT", "Forest", "Transducer",
    "detokenize", "encode_bytes", "encode_close", "encode_publication", "fourcc",
    "zigzag_decode", "zigzag_encode",
]
