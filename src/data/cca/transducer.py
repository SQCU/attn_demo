"""Shared defunctionalized POD pushdown transducer for Void-Algebra Closure Codec (CCA3).

Zero StageDesc, zero HeaderDesc, zero parent-index pointers, zero encoding enums:
one recursive Bricken Mark/Unmark (0x01..0x7F ... 0x00) enclosure calculus with
scope-stack Pervasion and Q50 1-level unenclosure.
"""
from __future__ import annotations

from typing import NamedTuple

MAGIC = b"CCA3"
MAX_EXTENT = 1 << 54
MAX_META = 65535
MAX_DEPTH = 256
NO_PARENT = 0xFFFFFFFF

CLOSE_BYTE = 0x00
BIT_EXTENT = 0x01
BIT_SPEC = 0x02
BIT_META = 0x04
BIT_SUPPORT = 0x08
BIT_VALUES = 0x10
BIT_LEAF = 0x20
BIT_ACCUM = 0x40

SPEC_WIDTH_MASK = 0x07
SPEC_SIGNED_BIT = 0x08
SPEC_VALID_MASK = 0x0F
WIDTH_FROM_CODE = (0, 1, 2, 4, 8, 16, 32, 64)
_CODE_FROM_WIDTH = {w: i for i, w in enumerate(WIDTH_FROM_CODE)}

SPAN_LITERAL, SPAN_STREAM, SPAN_ENCLOSURE, SPAN_HEADER = 0, 1, 2, 3
SPAN_META, SPAN_SUPPORT, SPAN_VALUES, SPAN_CLOSE = 4, 5, 6, 7
FLAG_COMPLETE, FLAG_INTACT = 1, 2

(
    FR_ABSORB, FR_MAGIC, FR_BODY, FR_EXTENT, FR_SPEC,
    FR_META_LEN, FR_META, FR_SUPPORT, FR_VALUES,
) = range(9)

_LEAF_KINDS = (SPAN_LITERAL, SPAN_HEADER, SPAN_META, SPAN_SUPPORT, SPAN_VALUES, SPAN_CLOSE)


def fourcc(s: bytes) -> int:
    return int.from_bytes(s, "little")


def make_val_spec(bit_width: int, is_signed: bool) -> int:
    return _CODE_FROM_WIDTH[bit_width] | (SPEC_SIGNED_BIT if is_signed else 0)


def spec_bit_width(spec: int) -> int:
    return WIDTH_FROM_CODE[spec & SPEC_WIDTH_MASK]


def spec_is_signed(spec: int) -> bool:
    return bool(spec & SPEC_SIGNED_BIT)


def encode_varint(v: int) -> bytes:
    out = bytearray()
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)
    return bytes(out)


def pyramid_height(extent: int) -> int:
    h, cap = 1, 64
    while cap < extent and h < 9:
        cap <<= 6
        h += 1
    return h


def encode_close() -> bytes:
    return bytes((CLOSE_BYTE,))


class Span(NamedTuple):
    parent: int
    owner: int
    kind: int
    flags: int
    val_spec: int
    mark: int
    wire_lo: int
    wire_hi: int
    data_lo: int
    data_hi: int


class Enclosure(NamedTuple):
    parent: int
    span_idx: int
    extent: int
    meta_lo: int
    meta_hi: int
    wire_lo: int
    wire_hi: int
    data_lo: int
    data_hi: int
    mark: int
    val_spec: int
    complete: bool
    intact: bool


class Forest(NamedTuple):
    wire: bytes
    spans: tuple[Span, ...]
    enclosures: tuple[Enclosure, ...]
    sites: object
    values: object
    lifted_count: int
    closed: bool
    pending: bool
    pending_kind: int
    ops: object

    @property
    def strict_valid(self) -> bool:
        return (self.lifted_count == 0 and not self.pending and bool(self.enclosures)
                and all(e.complete and e.intact for e in self.enclosures))

    def replay_leaves(self) -> bytes:
        return b"".join(self.wire[s.wire_lo:s.wire_hi] for s in self.spans if s.kind in _LEAF_KINDS)

    def restore_enclosure_dense(self, enc_idx: int = 0):
        return self.ops.restore_enclosure_dense(self, enc_idx)

    def restore_progressive_dense(self, root_enc_idx: int = 0):
        return self.ops.restore_progressive_dense(self, root_enc_idx)

    def restore_bytes(self, root_enc_idx: int = 0) -> bytes:
        return self.ops.restore_bytes(self, root_enc_idx)

    def can_attend(self, query_enc: int, key_enc: int) -> bool:
        cur = query_enc
        while cur != NO_PARENT and cur < len(self.enclosures):
            if cur == key_enc:
                return True
            cur = self.enclosures[cur].parent
        return False


class Transducer:
    """Defunctionalized POD pushdown transducer for pure nested CCA3 enclosures."""

    def __init__(self, ops):
        self._ops = ops
        self._wire = bytearray()
        self._spans: list[Span] = [Span(0, 0, SPAN_STREAM, FLAG_INTACT, 0, 0, 0, 0, 0, 0)]
        # Mutable enclosure rows: [parent, span_idx, extent, meta_lo, meta_hi, wire_lo, wire_hi,
        #                          data_lo, data_hi, mark, val_spec, complete, intact]
        self._enclosures: list[list] = []
        self._sites: list = []
        self._values: list = []
        self._site_total = 0
        self._lifted = 0
        self._closed = False
        # Frame layout:
        # [0:kind, 1:mark, 2:val_spec, 3:level, 4:span_idx, 5:enc_idx, 6:extent,
        #  7:meta_lo, 8:meta_hi, 9:rem, 10:aux, 11:start_pos, 12:hdr_lo,
        #  13:sites_lo, 14:sites_hi, 15:saved_scope_len, 16:has_ext, 17:has_spec]
        self._stack: list[list[int]] = [
            [FR_ABSORB, 0, 0, 0, 0, NO_PARENT, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [FR_MAGIC,  0, 0, 0, 0, NO_PARENT, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0],
        ]
        self._pos = 0
        self._acc = bytearray()
        self._var_val = 0
        self._var_shift = 0
        self._cur_h = 0
        self._sup_lo = 0
        self._val_lo = 0
        self._lvl_bases = ops.zero_base()
        self._next_bases: list = []
        # Scope site stack: list of (part_array, count) plus running total count.
        self._scope_parts: list = []
        self._scope_total = 0
        self._val_buf = bytearray()

    def _scope_slice(self, lo: int, hi: int):
        if hi <= lo:
            return self._ops.concat_sites([])[0]
        joined, _ = self._ops.concat_sites(self._scope_parts)
        return joined[lo:hi]

    def _truncate_scope(self, target_len: int) -> None:
        if target_len >= self._scope_total:
            return
        if target_len == 0:
            self._scope_parts.clear()
            self._scope_total = 0
            return
        joined, _ = self._ops.concat_sites(self._scope_parts)
        self._scope_parts = [joined[:target_len]]
        self._scope_total = target_len

    def _mark_ancestors_not_intact(self, enc_idx: int) -> None:
        cur = enc_idx
        while cur != NO_PARENT and cur < len(self._enclosures):
            self._enclosures[cur][12] = False
            si = self._enclosures[cur][1]
            s = self._spans[si]
            self._spans[si] = s._replace(flags=s.flags & ~FLAG_INTACT)
            cur = self._enclosures[cur][0]

    def _emit_lit(self, pspan: int, penc: int, lo: int, hi: int) -> None:
        if hi <= lo:
            return
        if penc != NO_PARENT:
            self._mark_ancestors_not_intact(penc)
        if self._spans:
            b = self._spans[-1]
            if b.kind == SPAN_LITERAL and b.parent == pspan and b.wire_hi == lo:
                self._spans[-1] = b._replace(wire_hi=hi)
                return
        self._lifted += 1
        self._spans.append(Span(pspan, 0 if penc == NO_PARENT else penc, SPAN_LITERAL,
                                FLAG_COMPLETE, 0, 0, lo, hi, 0, 0))

    def _unenclose_one_level(self, lo: int, hi: int) -> None:
        bad = self._stack[-1]
        if bad[5] != NO_PARENT and bad[5] < len(self._enclosures):
            self._enclosures[bad[5]][6] = hi
            self._enclosures[bad[5]][12] = False
            sp = self._spans[bad[4]]
            self._spans[bad[4]] = sp._replace(wire_hi=hi, flags=sp.flags & ~FLAG_INTACT)
        self._truncate_scope(bad[15])
        pspan = self._stack[-2][4] if len(self._stack) > 1 else 0
        penc = self._stack[-2][5] if len(self._stack) > 1 else NO_PARENT
        self._emit_lit(pspan, penc, lo, hi)
        self._acc.clear()
        self._var_val = 0
        self._var_shift = 0
        if len(self._stack) > 1:
            self._stack.pop()

    def _finish_enclosure_complete(self) -> None:
        f = self._stack[-1]
        e = self._enclosures[f[5]]
        e[11] = True
        e[6] = self._pos
        sp = self._spans[f[4]]
        self._spans[f[4]] = sp._replace(wire_hi=self._pos, flags=sp.flags | FLAG_COMPLETE)
        if not (f[1] & BIT_ACCUM):
            self._truncate_scope(f[15])
        self._stack.pop()

    def _enter_values_phase(self) -> None:
        f = self._stack[-1]
        e = self._enclosures[f[5]]
        dlo, dhi = e[7], e[8]
        occ = dhi - dlo
        if not (f[1] & BIT_SUPPORT):
            occ = f[14] - f[13]
            dlo = self._site_total
            sl = self._scope_slice(f[13], f[14])
            self._sites.append(sl)
            self._site_total += occ
            e[7], e[8] = dlo, dlo + occ
        bw = spec_bit_width(f[2])
        val_bytes = (occ * bw + 7) >> 3
        if val_bytes == 0:
            self._values.append(self._ops.unpack_values(b"", occ, 0, spec_is_signed(f[2])))
            self._spans.append(Span(f[4], f[5], SPAN_VALUES, FLAG_COMPLETE | FLAG_INTACT,
                                    f[2], f[1], self._pos, self._pos, dlo, dlo + occ))
            if f[1] & BIT_LEAF:
                self._finish_enclosure_complete()
            else:
                f[0] = FR_BODY
            return
        self._val_lo = self._pos
        self._val_buf.clear()
        f[0], f[9], f[10], f[11] = FR_VALUES, val_bytes, dlo, self._pos

    def _enter_payload_after_meta(self) -> None:
        f = self._stack[-1]
        if f[1] & BIT_SUPPORT:
            self._cur_h = pyramid_height(f[6])
            self._sup_lo = self._pos
            self._lvl_bases = self._ops.zero_base()
            self._next_bases = []
            f[0], f[3], f[9], f[10], f[11] = FR_SUPPORT, self._cur_h - 1, 1, 0, self._pos
            return
        if f[1] & BIT_VALUES:
            self._enter_values_phase()
            return
        if f[1] & BIT_LEAF:
            self._finish_enclosure_complete()
        else:
            f[0] = FR_BODY

    def _commit_header(self) -> bool:
        f = self._stack[-1]
        sup_ok = (not (f[1] & BIT_SUPPORT)) or (bool(f[16]) and f[6] > 0)
        val_ok = (not (f[1] & BIT_VALUES)) or (
            bool(f[17]) and (bool(f[1] & BIT_SUPPORT) or f[14] > f[13])
        )
        if not sup_ok or not val_ok:
            self._unenclose_one_level(f[12], self._pos)
            return False
        self._spans.append(Span(f[4], f[5], SPAN_HEADER, FLAG_COMPLETE | FLAG_INTACT,
                                f[2], f[1], f[12], self._pos, 0, 0))
        f[12] = self._pos
        return True

    def _begin_next_phase(self) -> None:
        f = self._stack[-1]
        if f[0] == FR_EXTENT:
            if f[1] & BIT_SPEC:
                f[0] = FR_SPEC
                return
        if f[0] in (FR_EXTENT, FR_SPEC):
            if f[1] & BIT_META:
                f[0] = FR_META_LEN
                self._var_val = 0
                self._var_shift = 0
                return
            if not self._commit_header():
                return
            self._enter_payload_after_meta()
            return
        if f[0] == FR_META:
            self._enter_payload_after_meta()
            return
        if f[0] == FR_SUPPORT:
            if f[1] & BIT_VALUES:
                self._enter_values_phase()
                return
            if f[1] & BIT_LEAF:
                self._finish_enclosure_complete()
            else:
                f[0] = FR_BODY

    def _consume_words(self, f: list[int], raw_words, count: int, lo_start: int) -> bool:
        shift = f[3] * 6
        is_root = (f[3] + 1 == self._cur_h)
        bad_idx, children = self._ops.expand_words(
            raw_words, self._lvl_bases, f[10], count, f[6], shift, is_root
        )
        if bad_idx >= 0:
            bad_hi = lo_start + (bad_idx + 1) * 8
            self._pos = bad_hi
            self._unenclose_one_level(self._sup_lo, bad_hi)
            return False
        if children is not None:
            self._next_bases.append(children)
        f[10] += count
        f[9] -= count
        self._pos = lo_start + count * 8
        return True

    def _finish_support_level(self) -> None:
        f = self._stack[-1]
        joined, occ = self._ops.concat_sites(self._next_bases)
        if f[3] > 0 and occ > 0:
            self._lvl_bases = joined
            self._next_bases = []
            f[3] -= 1
            f[9], f[10] = occ, 0
            return
        self._spans.append(Span(f[4], f[5], SPAN_SUPPORT, FLAG_COMPLETE | FLAG_INTACT,
                                f[2], f[1], self._sup_lo, self._pos, 0, 0))
        e = self._enclosures[f[5]]
        if occ > 0:
            dlo = self._site_total
            self._sites.append(joined)
            self._site_total += occ
            e[7], e[8] = dlo, dlo + occ
            prev_end = self._scope_total
            self._scope_parts.append(joined)
            self._scope_total += occ
            if f[1] & BIT_ACCUM:
                if len(self._stack) > 2:
                    pf = self._stack[-2]
                    if pf[14] == pf[13]:
                        pf[13] = prev_end
                    pf[14] = self._scope_total
                f[13], f[14] = prev_end, self._scope_total
            else:
                f[13], f[14] = prev_end, self._scope_total
        else:
            if f[1] & BIT_LEAF:
                self._finish_enclosure_complete()
            else:
                f[0] = FR_BODY
            return
        self._begin_next_phase()

    def _feed_varint(self, b: int, max_val: int) -> int:
        if self._var_shift >= 63 or (self._var_shift == 56 and b > 1):
            return -1
        self._var_val |= (b & 0x7F) << self._var_shift
        if b & 0x80:
            self._var_shift += 7
            return 0
        if self._var_shift > 0 and b == 0:
            return -1
        if self._var_val > max_val:
            return -1
        return 1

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
                    self._emit_lit(0, NO_PARENT, self._pos, self._pos + rem)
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
                        f[0] = FR_BODY
                case 2:  # FR_BODY
                    b = data[i]; tlo = self._pos
                    i += 1; self._pos += 1
                    if b == CLOSE_BYTE:
                        if f[5] == NO_PARENT:
                            self._spans.append(Span(0, 0, SPAN_CLOSE, FLAG_COMPLETE | FLAG_INTACT,
                                                    0, 0, tlo, self._pos, 0, 0))
                            self._closed = True
                            self._stack.pop()
                        else:
                            self._spans.append(Span(f[4], f[5], SPAN_CLOSE, FLAG_COMPLETE | FLAG_INTACT,
                                                    0, 0, tlo, self._pos, 0, 0))
                            self._finish_enclosure_complete()
                        continue
                    if (b & 0x80) != 0 or len(self._stack) >= MAX_DEPTH:
                        self._emit_lit(f[4], f[5], tlo, self._pos)
                        continue
                    eidx = len(self._enclosures)
                    espan = len(self._spans)
                    self._spans.append(Span(f[4], eidx, SPAN_ENCLOSURE, FLAG_INTACT,
                                            f[2], b, tlo, tlo, 0, 0))
                    self._enclosures.append([
                        f[5], espan, f[6], f[7], f[8], tlo, tlo, 0, 0, b, f[2], False, True
                    ])
                    child = [
                        FR_EXTENT, b, f[2], 0, espan, eidx, f[6], f[7], f[8],
                        0, 0, tlo, tlo, f[13], f[14], self._scope_total, f[16], f[17],
                    ]
                    self._stack.append(child)
                    if b & BIT_EXTENT:
                        self._var_val = 0; self._var_shift = 0
                    elif b & BIT_SPEC:
                        child[0] = FR_SPEC
                    else:
                        self._begin_next_phase()
                case 3:  # FR_EXTENT
                    b = data[i]; i += 1; self._pos += 1
                    rc = self._feed_varint(b, MAX_EXTENT)
                    if rc < 0:
                        self._unenclose_one_level(f[11], self._pos); continue
                    if rc > 0:
                        f[6] = self._var_val; f[16] = 1
                        self._enclosures[f[5]][2] = self._var_val
                        self._var_val = 0; self._var_shift = 0
                        self._begin_next_phase()
                case 4:  # FR_SPEC
                    spb = data[i]; i += 1; self._pos += 1
                    if (spb & ~SPEC_VALID_MASK) != 0:
                        self._unenclose_one_level(f[11], self._pos); continue
                    f[2] = spb; f[17] = 1
                    self._enclosures[f[5]][10] = spb
                    sp = self._spans[f[4]]
                    self._spans[f[4]] = sp._replace(val_spec=spb)
                    self._begin_next_phase()
                case 5:  # FR_META_LEN
                    b = data[i]; i += 1; self._pos += 1
                    rc = self._feed_varint(b, MAX_META)
                    if rc < 0:
                        self._unenclose_one_level(f[12], self._pos); continue
                    if rc > 0:
                        mlen = self._var_val
                        self._var_val = 0; self._var_shift = 0
                        if not self._commit_header():
                            continue
                        f[7], f[8] = self._pos, self._pos + mlen
                        self._enclosures[f[5]][3] = f[7]
                        self._enclosures[f[5]][4] = f[8]
                        if mlen == 0:
                            f[0] = FR_META
                            self._begin_next_phase()
                        else:
                            f[0], f[9], f[11] = FR_META, mlen, self._pos
                case 6:  # FR_META
                    take = min(f[9], n - i); i += take; self._pos += take; f[9] -= take
                    if f[9] == 0:
                        self._spans.append(Span(f[4], f[5], SPAN_META, FLAG_COMPLETE | FLAG_INTACT,
                                                f[2], f[1], f[11], self._pos, 0, 0))
                        f[12] = self._pos
                        self._begin_next_phase()
                case 7:  # FR_SUPPORT
                    if not self._acc and n - i >= 8:
                        batch = min(f[9], (n - i) >> 3)
                        lo0 = self._pos
                        if not self._consume_words(f, data[i:i + batch * 8], batch, lo0):
                            i += int(self._pos - lo0); continue
                        i += batch * 8
                    if f[9] > 0 and i < n:
                        take = min(8 - len(self._acc), n - i)
                        self._acc.extend(data[i:i + take]); i += take; self._pos += take
                        if len(self._acc) == 8:
                            raw8 = bytes(self._acc); self._acc.clear()
                            if not self._consume_words(f, raw8, 1, self._pos - 8):
                                continue
                    if f[9] == 0:
                        self._finish_support_level()
                case 8:  # FR_VALUES
                    take = min(f[9], n - i)
                    dlo = f[10]; occ = self._site_total - dlo
                    bw = spec_bit_width(f[2])
                    if not self._val_buf and take == f[9]:
                        raw_v = data[i:i + take].tobytes(); i += take; self._pos += take; f[9] = 0
                    else:
                        self._val_buf.extend(data[i:i + take]); i += take; self._pos += take; f[9] -= take
                        if f[9] > 0:
                            return
                        raw_v = bytes(self._val_buf); self._val_buf.clear()
                    tail_bits = (occ * bw) & 7
                    if tail_bits and (raw_v[-1] >> tail_bits) != 0:
                        self._sites.pop(); self._site_total = dlo
                        self._enclosures[f[5]][7] = 0
                        self._enclosures[f[5]][8] = 0
                        self._unenclose_one_level(self._val_lo, self._pos); continue
                    self._values.append(self._ops.unpack_values(raw_v, occ, bw, spec_is_signed(f[2])))
                    self._spans.append(Span(f[4], f[5], SPAN_VALUES, FLAG_COMPLETE | FLAG_INTACT,
                                            f[2], f[1], self._val_lo, self._pos, dlo, dlo + occ))
                    if f[1] & BIT_LEAF:
                        self._finish_enclosure_complete()
                    else:
                        f[0] = FR_BODY

    def finish(self) -> Forest:
        top = self._stack[-1]
        pending, pkind = False, 0
        if top[0] != FR_ABSORB and not (top[0] == FR_BODY and top[5] == NO_PARENT and not self._acc):
            pending, pkind = True, top[0]
            committed = max((s.wire_hi for s in self._spans if s.kind in _LEAF_KINDS), default=0)
            if committed < self._pos:
                self._emit_lit(top[4], top[5], committed, self._pos)
            if top[0] == FR_VALUES:
                self._sites.pop(); self._site_total = top[10]
                self._enclosures[top[5]][7] = 0
                self._enclosures[top[5]][8] = 0
        s0 = self._spans[0]
        fl = (s0.flags | FLAG_COMPLETE) & (~FLAG_INTACT if (self._lifted or pending) else 0xFF)
        self._spans[0] = s0._replace(wire_hi=self._pos, flags=fl)
        sites, _ = self._ops.concat_sites(self._sites)
        vals = self._ops.concat_values(self._values)
        encs = tuple(Enclosure(*e) for e in self._enclosures)
        return Forest(bytes(self._wire), tuple(self._spans), encs, sites, vals,
                      self._lifted, self._closed, pending, pkind, self._ops)
