"""Shared defunctionalized POD pushdown transducer for array backends (NumPy & PyTorch).

Implements the exact CCA2 interleaved wire algebra (zero upfront StageDesc table,
Bricken 2-byte release header inheritance 0x01 0x00, in-wire progressive bit-planes
ENC_BITPLANE_SIG / ENC_BITPLANE_REF, and Q50 1-level unenclosure).
"""
from __future__ import annotations

import struct
from typing import NamedTuple

MAGIC = b"CCA2"
MAX_EXTENT = 1 << 54
ROOT_PARENT = 0xFFFF

TAG_CLOSE = 0x00
TAG_RELEASE = 0x01
TAG_STAGE = 0x02
HDR_INHERIT = 0x00
HDR_EXPLICIT = 0x01

ENC_RAW_UNSIGNED = 0
ENC_ZIGZAG_NZ = 1
ENC_BITPLANE_SIG = 2
ENC_BITPLANE_REF = 3
VALID_WIDTHS = frozenset((0, 1, 2, 4, 8, 16, 32, 64))

SPAN_LITERAL, SPAN_STREAM, SPAN_RECORD, SPAN_HEADER = 0, 1, 2, 3
SPAN_META, SPAN_STAGE, SPAN_SUPPORT, SPAN_VALUES, SPAN_CLOSE = 4, 5, 6, 7, 8
FLAG_COMPLETE, FLAG_INTACT = 1, 2

(
    FR_ABSORB, FR_MAGIC, FR_STREAM, FR_RELEASE_HDR, FR_META,
    FR_RELEASE_BODY, FR_STAGE_HDR, FR_SUPPORT, FR_VALUES,
) = range(9)

REL_HDR_STRUCT = struct.Struct("<IH")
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
    return bytes((TAG_CLOSE,))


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
    ops: object

    @property
    def strict_valid(self) -> bool:
        return (self.lifted_count == 0 and not self.pending and bool(self.records)
                and all(r.complete and r.intact for r in self.records))

    def replay_leaves(self) -> bytes:
        return b"".join(self.wire[s.wire_lo:s.wire_hi] for s in self.spans if s.kind in _LEAF_KINDS)

    def restore_stage_dense(self, stage_idx: int):
        return self.ops.restore_stage_dense(self, stage_idx)

    def restore_progressive_dense(self, record_idx: int = 0):
        return self.ops.restore_progressive_dense(self, record_idx)

    def restore_bytes(self, record_idx: int = 0) -> bytes:
        return self.ops.restore_bytes(self, record_idx)


class Transducer:
    """Defunctionalized POD pushdown transducer with Q50 1-level unenclosure."""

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
        # Frame layout: [kind, level, bit_width, encoding, span_idx, owner, rem, aux, start_pos]
        self._stack: list[list[int]] = [
            [FR_ABSORB, 0, 0, 0, 0, 0, 0, 0, 0],
            [FR_MAGIC, 0, 0, 0, 0, 0, 4, 0, 0],
        ]
        self._pos = 0
        self._acc = bytearray()
        self._has_prior = False
        self._prior_tag = 0
        self._prior_mlo = 0
        self._prior_mhi = 0
        self._cur_rec = 0
        self._st_ext = self._st_h = self._sup_lo = self._val_lo = 0
        self._lvl_bases = ops.zero_base()
        self._next_bases: list = []
        self._sig_parts: list = []
        self._sig_count = 0
        self._sig_stride = -1
        self._sig_extent = 0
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

    def _unenclose_one_level(self, lo: int, hi: int) -> None:
        parent = self._stack[-2][4] if len(self._stack) > 1 else 0
        self._emit_lit(parent, lo, hi)
        self._acc.clear()
        if len(self._stack) > 1:
            self._stack.pop()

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
            self._unenclose_one_level(self._sup_lo, bad_hi)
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
            return
        dlo = self._site_total
        self._sites.append(joined)
        self._site_total += occ
        if f[3] == ENC_BITPLANE_SIG:
            self._sig_parts.append(joined)
            self._sig_count += occ
        eff_bw = 1 if f[3] == ENC_BITPLANE_SIG else f[2]
        val_bytes = (occ * eff_bw + 7) >> 3
        if val_bytes == 0:
            self._values.append(self._ops.unpack_values(b"", occ, 0, f[3]))
            self._spans.append(Span(f[4], f[5], SPAN_VALUES, FLAG_COMPLETE | FLAG_INTACT,
                                    f[2], f[3], self._pos, self._pos, dlo, dlo + occ))
            sp = self._spans[f[4]]
            self._spans[f[4]] = sp._replace(wire_hi=self._pos, flags=sp.flags | FLAG_COMPLETE)
            self._stack.pop()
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
                case 1:  # FR_MAGIC
                    if data[i] != MAGIC[len(self._acc)]:
                        bad_lo = self._pos - len(self._acc)
                        i += 1; self._pos += 1
                        self._unenclose_one_level(bad_lo, self._pos)
                        continue
                    self._acc.append(data[i]); i += 1; self._pos += 1
                    if len(self._acc) == 4:
                        self._spans.append(Span(0, 0, SPAN_HEADER, FLAG_COMPLETE | FLAG_INTACT,
                                                0, 0, self._pos - 4, self._pos, 0, 0))
                        self._acc.clear()
                        f[0] = FR_STREAM
                case 2:  # FR_STREAM
                    tag = data[i]; tlo = self._pos
                    i += 1; self._pos += 1
                    if tag == TAG_CLOSE:
                        self._spans.append(Span(0, 0, SPAN_CLOSE, FLAG_COMPLETE | FLAG_INTACT,
                                                0, 0, tlo, self._pos, 0, 0))
                        self._closed = True
                        self._stack.pop()
                    elif tag == TAG_RELEASE:
                        ridx = len(self._records); rspan = len(self._spans)
                        self._spans.append(Span(0, ridx, SPAN_RECORD, FLAG_INTACT, 0, 0, tlo, tlo, 0, 0))
                        slo = len(self._stages)
                        self._records.append([rspan, 0, 0, 0, slo, slo, False, True, 0])
                        self._cur_rec = ridx
                        self._sig_parts = []; self._sig_count = 0
                        self._sig_stride = -1; self._sig_extent = 0
                        self._acc.clear()
                        self._stack.append([FR_RELEASE_HDR, 0, 0, 0, rspan, ridx, 1, 0, tlo])
                    else:
                        self._emit_lit(0, tlo, self._pos)
                case 3:  # FR_RELEASE_HDR
                    if f[7] == 0:
                        flg = data[i]; i += 1; self._pos += 1
                        if flg == HDR_INHERIT:
                            if not self._has_prior:
                                sp = self._spans[f[4]]
                                self._spans[f[4]] = sp._replace(wire_hi=self._pos, flags=sp.flags & ~FLAG_INTACT)
                                self._unenclose_one_level(f[8], self._pos)
                                continue
                            rec = self._records[f[5]]
                            rec[1] = self._prior_tag
                            rec[2], rec[3] = self._prior_mlo, self._prior_mhi
                            rec[8] = self._prior_mhi - self._prior_mlo
                            self._spans.append(Span(f[4], f[5], SPAN_HEADER, FLAG_COMPLETE | FLAG_INTACT,
                                                    0, 0, f[8], self._pos, 0, 0))
                            f[0] = FR_RELEASE_BODY
                            continue
                        elif flg == HDR_EXPLICIT:
                            f[7] = 1; f[6] = 6; self._acc.clear()
                            continue
                        else:
                            sp = self._spans[f[4]]
                            self._spans[f[4]] = sp._replace(wire_hi=self._pos, flags=sp.flags & ~FLAG_INTACT)
                            self._unenclose_one_level(f[8], self._pos)
                            continue
                    take = min(6 - len(self._acc), n - i)
                    self._acc.extend(data[i:i + take]); i += take; self._pos += take
                    if len(self._acc) < 6:
                        return
                    ktag, mlen = REL_HDR_STRUCT.unpack(self._acc)
                    self._acc.clear()
                    rec = self._records[f[5]]
                    rec[1] = ktag; rec[8] = mlen
                    self._spans.append(Span(f[4], f[5], SPAN_HEADER, FLAG_COMPLETE | FLAG_INTACT,
                                            0, 0, f[8], self._pos, 0, 0))
                    if mlen > 0:
                        rec[2], rec[3] = self._pos, self._pos + mlen
                        f[0], f[6], f[8] = FR_META, mlen, self._pos
                    else:
                        rec[2] = rec[3] = self._pos
                        self._has_prior = True
                        self._prior_tag, self._prior_mlo, self._prior_mhi = ktag, rec[2], rec[3]
                        f[0] = FR_RELEASE_BODY
                case 4:  # FR_META
                    take = min(f[6], n - i); i += take; self._pos += take; f[6] -= take
                    if f[6] == 0:
                        rec = self._records[f[5]]
                        self._spans.append(Span(rec[0], f[5], SPAN_META, FLAG_COMPLETE | FLAG_INTACT,
                                                0, 0, f[8], self._pos, 0, 0))
                        self._has_prior = True
                        self._prior_tag, self._prior_mlo, self._prior_mhi = rec[1], rec[2], rec[3]
                        f[0] = FR_RELEASE_BODY
                case 5:  # FR_RELEASE_BODY
                    tag = data[i]; tlo = self._pos
                    i += 1; self._pos += 1
                    if tag == TAG_CLOSE:
                        rec = self._records[f[5]]
                        self._spans.append(Span(rec[0], f[5], SPAN_CLOSE, FLAG_COMPLETE | FLAG_INTACT,
                                                0, 0, tlo, self._pos, 0, 0))
                        rec[6] = True; rec[5] = len(self._stages)
                        rs = self._spans[rec[0]]
                        self._spans[rec[0]] = rs._replace(wire_hi=self._pos, flags=rs.flags | FLAG_COMPLETE)
                        self._stack.pop()
                    elif tag == TAG_STAGE:
                        self._acc.clear()
                        self._stack.append([FR_STAGE_HDR, 0, 0, 0, f[4], f[5], 16, 0, tlo])
                    else:
                        self._emit_lit(f[4], tlo, self._pos)
                case 6:  # FR_STAGE_HDR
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
                    bw_ok = (bw in VALID_WIDTHS) if enc <= ENC_ZIGZAG_NZ else (bw <= 62)
                    ref_ok = (enc != ENC_BITPLANE_REF) or (
                        par != ROOT_PARENT and self._sig_count > 0
                        and stride == self._sig_stride and ext == self._sig_extent
                    )
                    if not (1 <= ext <= MAX_EXTENT and enc <= ENC_BITPLANE_REF and bw_ok and ref_ok
                            and (par == ROOT_PARENT or par < local)):
                        self._unenclose_one_level(f[8], self._pos)
                        continue
                    if enc == ENC_BITPLANE_SIG and (stride != self._sig_stride or ext != self._sig_extent):
                        self._sig_parts = []; self._sig_count = 0
                        self._sig_stride = stride; self._sig_extent = ext
                    gidx = len(self._stages)
                    self._stages.append(StageDesc(ext, bw, enc, par, stride))
                    rec[5] = len(self._stages)
                    st_span = len(self._spans)
                    self._spans.append(Span(rec[0], gidx, SPAN_STAGE, FLAG_INTACT, bw, enc,
                                            f[8], self._pos, 0, 0))
                    self._spans.append(Span(st_span, gidx, SPAN_HEADER, FLAG_COMPLETE | FLAG_INTACT,
                                            0, 0, f[8], self._pos, 0, 0))
                    self._st_ext = ext
                    self._st_h = pyramid_height(ext)
                    if enc == ENC_BITPLANE_REF:
                        joined, occ = self._ops.concat_sites(self._sig_parts)
                        dlo = self._site_total
                        self._sites.append(joined)
                        self._site_total += occ
                        self._val_lo = self._pos
                        self._val_buf.clear()
                        f[0], f[2], f[3], f[4], f[5], f[6], f[7], f[8] = (
                            FR_VALUES, bw, enc, st_span, gidx, (occ + 7) >> 3, dlo, self._pos
                        )
                        continue
                    self._sup_lo = self._pos
                    self._lvl_bases = self._ops.zero_base()
                    self._next_bases = []
                    f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8] = (
                        FR_SUPPORT, self._st_h - 1, bw, enc, st_span, gidx, 1, 0, self._pos
                    )
                case 7:  # FR_SUPPORT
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
                case 8:  # FR_VALUES
                    take = min(f[6], n - i)
                    dlo = f[7]; occ = self._site_total - dlo
                    eff_bw = 1 if f[3] >= ENC_BITPLANE_SIG else f[2]
                    eff_enc = ENC_RAW_UNSIGNED if f[3] >= ENC_BITPLANE_SIG else f[3]
                    if not self._val_buf and take == f[6]:
                        raw_v = data[i:i + take].tobytes(); i += take; self._pos += take; f[6] = 0
                    else:
                        self._val_buf.extend(data[i:i + take]); i += take; self._pos += take; f[6] -= take
                        if f[6] > 0:
                            return
                        raw_v = bytes(self._val_buf); self._val_buf.clear()
                    tail_bits = (occ * eff_bw) & 7
                    if tail_bits and (raw_v[-1] >> tail_bits) != 0:
                        self._sites.pop(); self._site_total = dlo
                        sp = self._spans[f[4]]
                        self._spans[f[4]] = sp._replace(wire_hi=self._pos, flags=sp.flags & ~FLAG_INTACT)
                        self._unenclose_one_level(self._val_lo, self._pos); continue
                    self._values.append(self._ops.unpack_values(raw_v, occ, eff_bw, eff_enc))
                    self._spans.append(Span(f[4], f[5], SPAN_VALUES, FLAG_COMPLETE | FLAG_INTACT,
                                            f[2], f[3], self._val_lo, self._pos, dlo, dlo + occ))
                    sp = self._spans[f[4]]
                    self._spans[f[4]] = sp._replace(wire_hi=self._pos, flags=sp.flags | FLAG_COMPLETE)
                    self._stack.pop()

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
