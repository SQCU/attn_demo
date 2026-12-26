"""Shared defunctionalized POD pushdown transducer for array backends (NumPy & PyTorch).

One control-flow implementation parameterized by four array-algebra ops:
  pack_masks, consume_words, unpack_values, pack_codes.
"""
from __future__ import annotations

import struct
from typing import NamedTuple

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

HDR_STRUCT = struct.Struct("<4sBBHII")
STG_STRUCT = struct.Struct("<QBBHI")
_LEAF_KINDS = (SPAN_LITERAL, SPAN_HEADER, SPAN_META, SPAN_SUPPORT, SPAN_VALUES, SPAN_CLOSE)


def fourcc(s: bytes) -> int:
    return int.from_bytes(s, "little")


def pyramid_height(extent: int) -> int:
    h, cap = 1, 64
    while cap < extent and h < 9:
        cap <<= 6
        h += 1
    return h


def encode_close() -> bytes:
    return HDR_STRUCT.pack(MAGIC, 0, 0, 0, 0, 0)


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
    sites: object
    values: object
    lifted_count: int
    closed: bool
    pending: bool
    pending_kind: int
    _ops: object

    @property
    def strict_valid(self) -> bool:
        return (self.lifted_count == 0 and not self.pending and bool(self.records)
                and all(r.complete and r.intact for r in self.records))

    def replay_leaves(self) -> bytes:
        return b"".join(self.wire[s.wire_lo:s.wire_hi] for s in self.spans if s.kind in _LEAF_KINDS)

    def restore_stage_dense(self, stage_idx: int):
        return self._ops.restore_stage_dense(self, stage_idx)

    def restore_bytes(self, record_idx: int = 0) -> bytes:
        return self._ops.restore_bytes(self, record_idx)


class Transducer:
    """Defunctionalized POD pushdown transducer with absorbing bottom literal state."""

    def __init__(self, ops):
        self._ops = ops
        self._wire = bytearray()
        self._spans: list[Span] = [Span(0, 0, SPAN_STREAM, FLAG_INTACT, 0, 0, 0, 0, 0, 0)]
        self._records: list[list] = []
        self._stages: list[StageDesc] = []
        self._sites: list = []
        self._values: list = []
        self._site_total = 0
        self._lifted = 0
        self._closed = False
        self._stack: list[list[int]] = [
            [FR_ABSORB, 0, 0, 0, 0, 0, 0, 0, 0],
            [FR_STREAM, 0, 0, 0, 0, 0, 16, 0, 0],
        ]
        self._pos = 0
        self._acc = bytearray()
        self._cur_rec = 0
        self._st_ext = self._st_h = self._sup_lo = self._val_lo = 0
        self._lvl_bases = ops.zero_base()
        self._next_bases: list = []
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
        self._lvl_bases = self._ops.zero_base()
        self._next_bases = []
        self._stack.append([FR_SUPPORT, self._st_h - 1, sd.bit_width, sd.encoding,
                            st_span, gidx, 1, 0, self._pos])

    def _consume_words(self, f: list[int], raw_words, count: int, lo_start: int) -> bool:
        shift = f[1] * 6
        is_root = (f[1] + 1 == self._st_h)
        bad_idx, children = self._ops.expand_words(
            raw_words, self._lvl_bases, f[7], count, self._st_ext, shift, is_root
        )
        if bad_idx >= 0:
            bad_hi = lo_start + (bad_idx + 1) * 8
            self._pos = bad_hi
            sp = self._spans[f[4]]
            self._spans[f[4]] = sp._replace(wire_hi=bad_hi, flags=sp.flags & ~FLAG_INTACT)
            self._unenclose(self._sup_lo, bad_hi)
            return False
        if children is not None:
            self._next_bases.append(children)
        f[7] += count
        f[6] -= count
        self._pos = lo_start + count * 8
        return True

    def _finish_support_level(self) -> None:
        f = self._stack[-1]
        joined, occ = self._ops.concat_sites(self._next_bases)
        if f[1] > 0 and occ > 0:
            self._lvl_bases = joined
            self._next_bases = []
            f[1] -= 1
            f[6], f[7] = occ, 0
            return
        self._spans.append(Span(f[4], f[5], SPAN_SUPPORT, FLAG_COMPLETE | FLAG_INTACT,
                                0, 0, self._sup_lo, self._pos, 0, 0))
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
            self._values.append(self._ops.unpack_values(b"", occ, 0, f[3]))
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
                case 0:
                    rem = n - i
                    self._emit_lit(0, self._pos, self._pos + rem)
                    self._pos += rem
                    return
                case 1:
                    if len(self._acc) < 4:
                        if data[i] != MAGIC[len(self._acc)]:
                            bad_lo = self._pos - len(self._acc)
                            i += 1; self._pos += 1
                            self._unenclose(bad_lo, self._pos)
                            continue
                        self._acc.append(data[i]); i += 1; self._pos += 1
                        continue
                    take = min(16 - len(self._acc), n - i)
                    self._acc.extend(data[i:i + take]); i += take; self._pos += take
                    if len(self._acc) < 16:
                        return
                    _, nst, flags, mlen, ktag, res = HDR_STRUCT.unpack(self._acc)
                    hdr_lo = self._pos - 16
                    self._acc.clear()
                    if flags != 0 or res != 0:
                        self._unenclose(hdr_lo, self._pos); continue
                    if nst == 0:
                        if mlen != 0 or ktag != 0:
                            self._unenclose(hdr_lo, self._pos); continue
                        self._spans.append(Span(0, 0, SPAN_CLOSE, FLAG_COMPLETE | FLAG_INTACT,
                                                0, 0, hdr_lo, self._pos, 0, 0))
                        self._closed = True; self._stack.pop(); continue
                    ridx = len(self._records); rspan = len(self._spans)
                    self._spans.append(Span(0, ridx, SPAN_RECORD, FLAG_INTACT, 0, 0, hdr_lo, hdr_lo, 0, 0))
                    slo = len(self._stages)
                    self._records.append([rspan, ktag, 0, 0, slo, slo, False, True, mlen])
                    self._cur_rec = ridx
                    self._stack.append([FR_STAGE_DESCS, 0, 0, 0, rspan, ridx, nst, 0, hdr_lo])
                case 2:
                    failed = False
                    while f[6] > 0 and i < n:
                        if not self._acc and n - i >= 16:
                            raw16 = data[i:i + 16]; i += 16; self._pos += 16
                        else:
                            take = min(16 - len(self._acc), n - i)
                            self._acc.extend(data[i:i + take]); i += take; self._pos += take
                            if len(self._acc) < 16:
                                return
                            raw16 = bytes(self._acc); self._acc.clear()
                        ext, bw, enc, par, stride = STG_STRUCT.unpack(raw16)
                        rec = self._records[f[5]]
                        local = len(self._stages) - rec[4]
                        if not (1 <= ext <= MAX_EXTENT and bw in VALID_WIDTHS and enc <= ENC_ZIGZAG_NZ
                                and (par == ROOT_PARENT or par < local)):
                            del self._stages[rec[4]:]
                            rec[5] = rec[4]
                            rs = self._spans[rec[0]]
                            self._spans[rec[0]] = rs._replace(wire_hi=self._pos, flags=rs.flags & ~FLAG_INTACT)
                            self._unenclose(f[8], self._pos)
                            failed = True; break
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
                case 3:
                    take = min(f[6], n - i); i += take; self._pos += take; f[6] -= take
                    if f[6] == 0:
                        rec = self._records[f[5]]
                        self._spans.append(Span(rec[0], f[5], SPAN_META, FLAG_COMPLETE | FLAG_INTACT,
                                                0, 0, f[8], self._pos, 0, 0))
                        f[0], f[7] = FR_STAGE_LOOP, rec[4]
                        self._advance_stage()
                case 4:
                    self._advance_stage()
                case 5:
                    if not self._acc and n - i >= 8:
                        batch = min(f[6], (n - i) >> 3)
                        lo0 = self._pos
                        if not self._consume_words(f, data[i:i + batch * 8], batch, lo0):
                            i += int(self._pos - lo0); continue
                        i += batch * 8
                    if f[6] > 0 and i < n:
                        take = min(8 - len(self._acc), n - i)
                        self._acc.extend(data[i:i + take]); i += take; self._pos += take
                        if len(self._acc) == 8:
                            raw8 = bytes(self._acc); self._acc.clear()
                            if not self._consume_words(f, raw8, 1, self._pos - 8):
                                continue
                    if f[6] == 0:
                        self._finish_support_level()
                case 6:
                    take = min(f[6], n - i)
                    dlo = f[7]; occ = self._site_total - dlo
                    if not self._val_buf and take == f[6]:
                        raw_v = data[i:i + take].tobytes(); i += take; self._pos += take; f[6] = 0
                    else:
                        self._val_buf.extend(data[i:i + take]); i += take; self._pos += take; f[6] -= take
                        if f[6] > 0:
                            return
                        raw_v = bytes(self._val_buf); self._val_buf.clear()
                    tail_bits = (occ * f[2]) & 7
                    if tail_bits and (raw_v[-1] >> tail_bits) != 0:
                        self._sites.pop(); self._site_total = dlo
                        sp = self._spans[f[4]]
                        self._spans[f[4]] = sp._replace(wire_hi=self._pos, flags=sp.flags & ~FLAG_INTACT)
                        self._unenclose(self._val_lo, self._pos); continue
                    self._values.append(self._ops.unpack_values(raw_v, occ, f[2], f[3]))
                    self._spans.append(Span(f[4], f[5], SPAN_VALUES, FLAG_COMPLETE | FLAG_INTACT,
                                            f[2], f[3], self._val_lo, self._pos, dlo, dlo + occ))
                    sp = self._spans[f[4]]
                    self._spans[f[4]] = sp._replace(wire_hi=self._pos, flags=sp.flags | FLAG_COMPLETE)
                    self._stack.pop()
                    self._advance_stage()

    def finish(self) -> Forest:
        top = self._stack[-1]
        pending, pkind = False, 0
        if top[0] != FR_ABSORB and not (top[0] == FR_STREAM and not self._acc):
            pending, pkind = True, top[0]
            committed = max((s.wire_hi for s in self._spans if s.kind in _LEAF_KINDS), default=0)
            if committed < self._pos:
                self._emit_lit(top[4], committed, self._pos)
            if top[0] == FR_VALUES:
                self._sites.pop(); self._site_total = top[7]
        s0 = self._spans[0]
        fl = (s0.flags | FLAG_COMPLETE) & (~FLAG_INTACT if (self._lifted or pending) else 0xFF)
        self._spans[0] = s0._replace(wire_hi=self._pos, flags=fl)
        sites, _ = self._ops.concat_sites(self._sites)
        vals = self._ops.concat_values(self._values)
        recs = tuple(RecordView(*r[:8]) for r in self._records)
        return Forest(bytes(self._wire), tuple(self._spans), recs, tuple(self._stages),
                      sites, vals, self._lifted, self._closed, pending, pkind, self._ops)
