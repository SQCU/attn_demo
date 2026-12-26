"""Didactic & vectorized NumPy backend for Closure Codec Algebra (CCA1).

Bit-for-bit identical wire format, Forest codomain, absorbing unenclosure,
and tropical (min, +) tiling to C++ `src/data/ccc_algebra.h`.
"""
from __future__ import annotations

import struct
from typing import NamedTuple

import numpy as np

MAGIC = b"CCA1"
MAX_EXTENT = 1 << 54
ROOT_PARENT = 0xFFFF
ENC_RAW_UNSIGNED = 0
ENC_ZIGZAG_NZ = 1
VALID_WIDTHS = frozenset((0, 1, 2, 4, 8, 16, 32, 64))

SPAN_LITERAL, SPAN_STREAM, SPAN_RECORD, SPAN_HEADER = 0, 1, 2, 3
SPAN_META, SPAN_STAGE, SPAN_SUPPORT, SPAN_VALUES, SPAN_CLOSE = 4, 5, 6, 7, 8
FLAG_COMPLETE, FLAG_INTACT = 1, 2

FR_ABSORB, FR_STREAM, FR_STAGE_DESCS, FR_META, FR_STAGE_LOOP, FR_SUPPORT, FR_VALUES = range(7)

_HDR = struct.Struct("<4sBBHII")
_STG = struct.Struct("<QBBHI")
_BITS64 = np.uint64(1) << np.arange(64, dtype=np.uint64)
_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint32)


def fourcc(s: bytes) -> int:
    return int.from_bytes(s, "little")


def pyramid_height(extent: int) -> int:
    h, cap = 1, 64
    while cap < extent and h < 9:
        cap <<= 6
        h += 1
    return h


def valid_tail_mask(extent: int, base: int, shift: int) -> int:
    if base >= extent:
        return 0
    step = 1 << shift
    lanes = (extent - base + step - 1) >> shift
    return 0xFFFFFFFFFFFFFFFF if lanes >= 64 else ((1 << lanes) - 1)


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
    n = nz_bool.size
    pad = (-n) & 63
    if pad:
        nz_bool = np.concatenate((nz_bool, np.zeros(pad, dtype=np.bool_)))
    rows = nz_bool.reshape(-1, 64)
    return (rows.astype(np.uint64) * _BITS64).sum(axis=1, dtype=np.uint64)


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
            pad = n & 1
            a = np.concatenate((codes, np.zeros(pad, dtype=np.uint64))) if pad else codes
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


def _unpack_values(raw: bytes, n: int, b: int, enc: int) -> np.ndarray:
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


def encode_publication(kind_tag: int, meta: bytes, stages: list[tuple[np.ndarray, int, int, int]]) -> bytes:
    """Encode stages = [(arr, encoding, parent, stride), ...] into canonical CCA1 bytes."""
    descs: list[bytes] = []
    body: list[bytes] = []
    for arr, enc, parent, stride in stages:
        a = np.asarray(arr)
        n = int(a.size)
        h = pyramid_height(n)
        nz = a != 0
        m0 = _pack_u64_masks(nz)
        levels = [m0]
        for _ in range(h - 1):
            levels.append(_pack_u64_masks(levels[-1] != 0))
        occ_vals = a[nz]
        if enc == ENC_ZIGZAG_NZ:
            codes = zigzag_encode(occ_vals)
            bw = _min_width(codes)
        else:
            codes = occ_vals.astype(np.uint64, copy=False)
            bw = 8 if a.dtype == np.uint8 else _min_width(codes)
        descs.append(_STG.pack(n, bw, enc, parent, stride))
        root = levels[-1][:1].astype("<u8")
        body.append(root.tobytes())
        if int(root[0]) != 0:
            for l in range(h - 2, -1, -1):
                lv = levels[l]
                body.append(lv[lv != 0].astype("<u8").tobytes())
            body.append(_pack_codes(codes, bw))
    hdr = _HDR.pack(MAGIC, len(descs), 0, len(meta), kind_tag, 0)
    return b"".join((hdr, *descs, meta, *body))


def encode_bytes(data: bytes, kind_tag: int = fourcc(b"BYTE")) -> bytes:
    n = len(data)
    meta = struct.pack("<Q", n)
    arr = np.zeros(1, dtype=np.uint8) if n == 0 else np.frombuffer(data, dtype=np.uint8)
    return encode_publication(kind_tag, meta, [(arr, ENC_RAW_UNSIGNED, ROOT_PARENT, 0)])


def encode_close() -> bytes:
    return _HDR.pack(MAGIC, 0, 0, 0, 0, 0)


class Span(NamedTuple):
    parent: int
    owner: int
    kind: int
    flags: int
    bit_width: int
    encoding: int
    wire_lo: int
    wire_hi: int
    data_lo: int
    data_hi: int


class StageDesc(NamedTuple):
    extent: int
    bit_width: int
    encoding: int
    parent: int
    stride: int


class RecordView(NamedTuple):
    span_idx: int
    kind_tag: int
    meta_lo: int
    meta_hi: int
    stage_lo: int
    stage_hi: int
    complete: bool
    intact: bool


class Forest(NamedTuple):
    wire: bytes
    spans: tuple[Span, ...]
    records: tuple[RecordView, ...]
    stages: tuple[StageDesc, ...]
    sites: np.ndarray
    values: np.ndarray
    lifted_count: int
    closed: bool
    pending: bool
    pending_kind: int

    @property
    def strict_valid(self) -> bool:
        return (self.lifted_count == 0 and not self.pending and bool(self.records)
                and all(r.complete and r.intact for r in self.records))

    def replay_leaves(self) -> bytes:
        leaves = (SPAN_LITERAL, SPAN_HEADER, SPAN_META, SPAN_SUPPORT, SPAN_VALUES, SPAN_CLOSE)
        return b"".join(self.wire[s.wire_lo:s.wire_hi] for s in self.spans if s.kind in leaves)

    def restore_stage_dense(self, stage_idx: int) -> np.ndarray:
        out = np.zeros(self.stages[stage_idx].extent, dtype=np.int64)
        for s in self.spans:
            if s.kind == SPAN_VALUES and s.owner == stage_idx:
                out[self.sites[s.data_lo:s.data_hi]] = self.values[s.data_lo:s.data_hi]
                return out
        return out

    def restore_bytes(self, record_idx: int = 0) -> bytes:
        rec = self.records[record_idx]
        if not (rec.complete and rec.intact and rec.meta_hi - rec.meta_lo == 8
                and rec.stage_hi - rec.stage_lo == 1):
            raise ValueError("record is not an intact byte publication")
        length = struct.unpack_from("<Q", self.wire, rec.meta_lo)[0]
        out = np.zeros(length, dtype=np.uint8)
        for s in self.spans:
            if s.kind == SPAN_VALUES and s.owner == rec.stage_lo:
                out[self.sites[s.data_lo:s.data_hi]] = self.values[s.data_lo:s.data_hi].astype(np.uint8)
                break
        return out.tobytes()


class Transducer:
    """Defunctionalized POD pushdown transducer with absorbing bottom literal state."""

    def __init__(self):
        self._wire = bytearray()
        self._spans: list[Span] = [Span(0, 0, SPAN_STREAM, FLAG_INTACT, 0, 0, 0, 0, 0, 0)]
        self._records: list[list] = []
        self._stages: list[StageDesc] = []
        self._sites: list[np.ndarray] = []
        self._values: list[np.ndarray] = []
        self._site_total = 0
        self._lifted = 0
        self._closed = False
        # stack entries: [kind, level, bw, enc, span_idx, owner, rem, aux, start_pos]
        self._stack: list[list[int]] = [
            [FR_ABSORB, 0, 0, 0, 0, 0, 0, 0, 0],
            [FR_STREAM, 0, 0, 0, 0, 0, 16, 0, 0],
        ]
        self._pos = 0
        self._acc = bytearray()
        self._cur_rec = 0
        self._st_ext = self._st_h = self._sup_lo = self._val_lo = 0
        self._lvl_bases = np.zeros(1, dtype=np.uint64)
        self._next_bases: list[np.ndarray] = []
        self._val_buf = bytearray()

    def _emit_lit(self, parent: int, lo: int, hi: int) -> None:
        if hi <= lo:
            return
        if parent > 0 and self._cur_rec < len(self._records):
            self._records[self._cur_rec][7] = False
            rs = self._records[self._cur_rec][0]
            s = self._spans[rs]
            self._spans[rs] = s._replace(flags=s.flags & ~FLAG_INTACT)
        if self._spans:
            b = self._spans[-1]
            if b.kind == SPAN_LITERAL and b.parent == parent and b.wire_hi == lo:
                self._spans[-1] = b._replace(wire_hi=hi)
                return
        self._lifted += 1
        self._spans.append(Span(parent, 0, SPAN_LITERAL, FLAG_COMPLETE, 0, 0, lo, hi, 0, 0))

    def _unenclose(self, lo: int, hi: int) -> None:
        parent = self._stack[-2][4] if len(self._stack) > 1 else 0
        self._emit_lit(parent, lo, hi)
        self._acc.clear()
        if len(self._stack) > 1:
            self._stack.pop()

    def _advance_stage(self) -> None:
        f = self._stack[-1]
        rec = self._records[f[5]]
        if f[7] >= rec[5]:
            rec[6] = True
            rs = rec[0]
            s = self._spans[rs]
            self._spans[rs] = s._replace(wire_hi=self._pos, flags=s.flags | FLAG_COMPLETE)
            self._stack.pop()
            return
        gidx = f[7]
        f[7] += 1
        sd = self._stages[gidx]
        self._st_ext = sd.extent
        self._st_h = pyramid_height(sd.extent)
        self._sup_lo = self._pos
        st_span = len(self._spans)
        self._spans.append(Span(rec[0], gidx, SPAN_STAGE, FLAG_INTACT, sd.bit_width, sd.encoding,
                                self._pos, self._pos, 0, 0))
        self._lvl_bases = np.zeros(1, dtype=np.uint64)
        self._next_bases = []
        self._stack.append([FR_SUPPORT, self._st_h - 1, sd.bit_width, sd.encoding,
                            st_span, gidx, 1, 0, self._pos])

    def _consume_words(self, f: list[int], words: np.ndarray, lo_start: int) -> bool:
        shift = f[1] * 6
        is_root = (f[1] + 1 == self._st_h)
        k0 = f[7]
        bases = self._lvl_bases[k0:k0 + words.size]
        # Vectorized validity check across the whole batch!
        step = np.uint64(1 << shift)
        rem = np.where(bases < self._st_ext, self._st_ext - bases, np.uint64(0))
        lanes = (rem + step - np.uint64(1)) >> np.uint64(shift)
        vmask = np.where(lanes >= 64, np.uint64(0xFFFFFFFFFFFFFFFF),
                         (np.uint64(1) << np.minimum(lanes, 63).astype(np.uint64)) - np.uint64(1))
        bad = (words & ~vmask) != 0
        if not is_root:
            bad |= (words == 0)
        if np.any(bad):
            first = int(np.argmax(bad))
            bad_hi = lo_start + (first + 1) * 8
            self._pos = bad_hi
            sp = self._spans[f[4]]
            self._spans[f[4]] = sp._replace(wire_hi=bad_hi, flags=sp.flags & ~FLAG_INTACT)
            self._unenclose(self._sup_lo, bad_hi)
            return False
        # Vectorized bit expansion via (words[:, None] >> arange(64)) & 1
        wi, bi = np.nonzero((words[:, None] & _BITS64) != 0)
        if wi.size:
            self._next_bases.append(bases[wi] + (bi.astype(np.uint64) << np.uint64(shift)))
        f[7] += words.size
        f[6] -= words.size
        self._pos = lo_start + words.size * 8
        return True

    def _finish_support_level(self) -> None:
        f = self._stack[-1]
        joined = np.concatenate(self._next_bases) if self._next_bases else np.empty(0, dtype=np.uint64)
        if f[1] > 0 and joined.size > 0:
            self._lvl_bases = joined
            self._next_bases = []
            f[1] -= 1
            f[6] = int(joined.size)
            f[7] = 0
            return
        self._spans.append(Span(f[4], f[5], SPAN_SUPPORT, FLAG_COMPLETE | FLAG_INTACT,
                                0, 0, self._sup_lo, self._pos, 0, 0))
        occ = int(joined.size)
        if occ == 0:
            sp = self._spans[f[4]]
            self._spans[f[4]] = sp._replace(wire_hi=self._pos, flags=sp.flags | FLAG_COMPLETE)
            self._stack.pop()
            self._advance_stage()
            return
        dlo = self._site_total
        self._sites.append(joined)
        self._site_total += occ
        val_bytes = (occ * f[2] + 7) >> 3
        if val_bytes == 0:
            self._values.append(_unpack_values(b"", occ, 0, f[3]))
            self._spans.append(Span(f[4], f[5], SPAN_VALUES, FLAG_COMPLETE | FLAG_INTACT,
                                    f[2], f[3], self._pos, self._pos, dlo, dlo + occ))
            sp = self._spans[f[4]]
            self._spans[f[4]] = sp._replace(wire_hi=self._pos, flags=sp.flags | FLAG_COMPLETE)
            self._stack.pop()
            self._advance_stage()
            return
        self._val_lo = self._pos
        self._val_buf.clear()
        f[0], f[6], f[7], f[8] = FR_VALUES, val_bytes, dlo, self._pos

    def feed(self, chunk: bytes | memoryview) -> None:
        data = memoryview(chunk).cast("B")
        n = len(data)
        if not n:
            return
        self._wire.extend(data)
        i = 0
        while i < n:
            f = self._stack[-1]
            match f[0]:
                case 0:  # FR_ABSORB
                    rem = n - i
                    self._emit_lit(0, self._pos, self._pos + rem)
                    self._pos += rem
                    return
                case 1:  # FR_STREAM
                    if len(self._acc) < 4:
                        if data[i] != MAGIC[len(self._acc)]:
                            bad_lo = self._pos - len(self._acc)
                            i += 1
                            self._pos += 1
                            self._unenclose(bad_lo, self._pos)
                            continue
                        self._acc.append(data[i])
                        i += 1
                        self._pos += 1
                        continue
                    take = min(16 - len(self._acc), n - i)
                    self._acc.extend(data[i:i + take])
                    i += take
                    self._pos += take
                    if len(self._acc) < 16:
                        return
                    _, nst, flags, mlen, ktag, res = _HDR.unpack(self._acc)
                    hdr_lo = self._pos - 16
                    self._acc.clear()
                    if flags != 0 or res != 0:
                        self._unenclose(hdr_lo, self._pos)
                        continue
                    if nst == 0:
                        if mlen != 0 or ktag != 0:
                            self._unenclose(hdr_lo, self._pos)
                            continue
                        self._spans.append(Span(0, 0, SPAN_CLOSE, FLAG_COMPLETE | FLAG_INTACT,
                                                0, 0, hdr_lo, self._pos, 0, 0))
                        self._closed = True
                        self._stack.pop()
                        continue
                    ridx = len(self._records)
                    rspan = len(self._spans)
                    self._spans.append(Span(0, ridx, SPAN_RECORD, FLAG_INTACT, 0, 0, hdr_lo, hdr_lo, 0, 0))
                    slo = len(self._stages)
                    # [span_idx, kind_tag, meta_lo, meta_hi, stage_lo, stage_hi, complete, intact, meta_bytes]
                    self._records.append([rspan, ktag, 0, 0, slo, slo, False, True, mlen])
                    self._cur_rec = ridx
                    self._stack.append([FR_STAGE_DESCS, 0, 0, 0, rspan, ridx, nst, 0, hdr_lo])
                case 2:  # FR_STAGE_DESCS
                    failed = False
                    while f[6] > 0 and i < n:
                        if not self._acc and n - i >= 16:
                            raw16 = data[i:i + 16]
                            i += 16
                            self._pos += 16
                        else:
                            take = min(16 - len(self._acc), n - i)
                            self._acc.extend(data[i:i + take])
                            i += take
                            self._pos += take
                            if len(self._acc) < 16:
                                return
                            raw16 = bytes(self._acc)
                            self._acc.clear()
                        ext, bw, enc, par, stride = _STG.unpack(raw16)
                        rec = self._records[f[5]]
                        local = len(self._stages) - rec[4]
                        if not (1 <= ext <= MAX_EXTENT and bw in VALID_WIDTHS and enc <= ENC_ZIGZAG_NZ
                                and (par == ROOT_PARENT or par < local)):
                            del self._stages[rec[4]:]
                            rec[5] = rec[4]
                            rs = self._spans[rec[0]]
                            self._spans[rec[0]] = rs._replace(wire_hi=self._pos, flags=rs.flags & ~FLAG_INTACT)
                            self._unenclose(f[8], self._pos)
                            failed = True
                            break
                        self._stages.append(StageDesc(ext, bw, enc, par, stride))
                        f[6] -= 1
                    if not failed and f[6] == 0:
                        rec = self._records[f[5]]
                        rec[5] = len(self._stages)
                        self._spans.append(Span(rec[0], f[5], SPAN_HEADER, FLAG_COMPLETE | FLAG_INTACT,
                                                0, 0, f[8], self._pos, 0, 0))
                        mlen = rec[8]
                        if mlen > 0:
                            rec[2], rec[3] = self._pos, self._pos + mlen
                            f[0], f[6], f[8] = FR_META, mlen, self._pos
                        else:
                            rec[2] = rec[3] = self._pos
                            f[0], f[7] = FR_STAGE_LOOP, rec[4]
                            self._advance_stage()
                case 3:  # FR_META
                    take = min(f[6], n - i)
                    i += take
                    self._pos += take
                    f[6] -= take
                    if f[6] == 0:
                        rec = self._records[f[5]]
                        self._spans.append(Span(rec[0], f[5], SPAN_META, FLAG_COMPLETE | FLAG_INTACT,
                                                0, 0, f[8], self._pos, 0, 0))
                        f[0], f[7] = FR_STAGE_LOOP, rec[4]
                        self._advance_stage()
                case 4:  # FR_STAGE_LOOP
                    self._advance_stage()
                case 5:  # FR_SUPPORT
                    if not self._acc and n - i >= 8:
                        batch = min(f[6], (n - i) >> 3)
                        words = np.frombuffer(data[i:i + batch * 8], dtype="<u8")
                        lo0 = self._pos
                        if not self._consume_words(f, words, lo0):
                            i += int(self._pos - lo0)
                            continue
                        i += batch * 8
                    if f[6] > 0 and i < n:
                        take = min(8 - len(self._acc), n - i)
                        self._acc.extend(data[i:i + take])
                        i += take
                        self._pos += take
                        if len(self._acc) == 8:
                            w = np.frombuffer(self._acc, dtype="<u8").copy()
                            self._acc.clear()
                            if not self._consume_words(f, w, self._pos - 8):
                                continue
                    if f[6] == 0:
                        self._finish_support_level()
                case 6:  # FR_VALUES
                    take = min(f[6], n - i)
                    dlo = f[7]
                    occ = self._site_total - dlo
                    if not self._val_buf and take == f[6]:
                        raw_v = data[i:i + take].tobytes()
                        i += take
                        self._pos += take
                        f[6] = 0
                    else:
                        self._val_buf.extend(data[i:i + take])
                        i += take
                        self._pos += take
                        f[6] -= take
                        if f[6] > 0:
                            return
                        raw_v = bytes(self._val_buf)
                        self._val_buf.clear()
                    tail_bits = (occ * f[2]) & 7
                    if tail_bits and (raw_v[-1] >> tail_bits) != 0:
                        self._sites.pop()
                        self._site_total = dlo
                        sp = self._spans[f[4]]
                        self._spans[f[4]] = sp._replace(wire_hi=self._pos, flags=sp.flags & ~FLAG_INTACT)
                        self._unenclose(self._val_lo, self._pos)
                        continue
                    self._values.append(_unpack_values(raw_v, occ, f[2], f[3]))
                    self._spans.append(Span(f[4], f[5], SPAN_VALUES, FLAG_COMPLETE | FLAG_INTACT,
                                            f[2], f[3], self._val_lo, self._pos, dlo, dlo + occ))
                    sp = self._spans[f[4]]
                    self._spans[f[4]] = sp._replace(wire_hi=self._pos, flags=sp.flags | FLAG_COMPLETE)
                    self._stack.pop()
                    self._advance_stage()

    def finish(self) -> Forest:
        top = self._stack[-1]
        pending = False
        pkind = 0
        if top[0] != FR_ABSORB and not (top[0] == FR_STREAM and not self._acc):
            pending, pkind = True, top[0]
            leaves = (SPAN_LITERAL, SPAN_HEADER, SPAN_META, SPAN_SUPPORT, SPAN_VALUES, SPAN_CLOSE)
            committed = max((s.wire_hi for s in self._spans if s.kind in leaves), default=0)
            if committed < self._pos:
                self._emit_lit(top[4], committed, self._pos)
            if top[0] == FR_VALUES:
                self._sites.pop()
                self._site_total = top[7]
        s0 = self._spans[0]
        fl = (s0.flags | FLAG_COMPLETE) & (~FLAG_INTACT if (self._lifted or pending) else 0xFF)
        self._spans[0] = s0._replace(wire_hi=self._pos, flags=fl)
        sites = np.concatenate(self._sites) if self._sites else np.empty(0, dtype=np.uint64)
        vals = np.concatenate(self._values) if self._values else np.empty(0, dtype=np.int64)
        recs = tuple(RecordView(*r[:8]) for r in self._records)
        return Forest(bytes(self._wire), tuple(self._spans), recs, tuple(self._stages),
                      sites, vals, self._lifted, self._closed, pending, pkind)


def detokenize(wire: bytes) -> Forest:
    t = Transducer()
    t.feed(wire)
    return t.finish()
