"""clodtok — parametric CCV1 vocabulary, Land UTF-8 content marker, GPU fitter & streaming ID transducer."""
from __future__ import annotations
from array import array
import math, struct
from typing import NamedTuple
import torch

from .ccctok import (
    BIT_ACCUM, BIT_EXTENT, BIT_LEAF, BIT_META, BIT_SPEC, BIT_SUPPORT, BIT_VALUES,
    CCA3_MAGIC, CCAForest, ROLE_NAMES, SPAN_ENCLOSURE, SPAN_STREAM, SPAN_VALUES,
    _WIDTH_FROM_CODE, _sc_before, _sc_child, _sc_meta, _sc_spec,
    detokenize as cca3_detokenize, detokenize_outer_bytes as cca3_detokenize_outer_bytes,
)
from .cca.fused_views import (
    ActionWindow, VocabTables, _M_SMETA, _OFF_SPANS, _OFF_WIRE, _is_text_u8_enc,
    default_engine, detokenize_ids_view, encode_wire_to_ids_fused, encode_wires_batch_fused,
    engram_keys_view, get_vocab_tables, pack_ccv1_tables, splitmix64_tensor, tensor_bytes, tokenize_gif_ids_fused,
)

VOCAB_METHODS = {"raw": 0, "mingram-last": 1, "mingram": 2, "clodtok": 3, "clodtok-caps": 4}
SPELLING = "ccctok/clodtok-2"
_CCV1_HDR, _CCV1_ENTRY = struct.Struct("<4sBI"), struct.Struct("<Id")
_ATOMS: tuple[bytes, ...] = tuple(bytes((i,)) for i in range(256))
_CASE_RANGES = ((65, 90, 32, False), (0xC0, 0xD6, 32, False), (0xD8, 0xDE, 32, False), (0x100, 0x12E, 1, True), (0x132, 0x136, 1, True), (0x139, 0x147, 1, True), (0x14A, 0x176, 1, True), (0x179, 0x17D, 1, True), (0x391, 0x3A1, 32, False), (0x3A3, 0x3AB, 32, False), (0x400, 0x40F, 80, False), (0x410, 0x42F, 32, False))

IdsWithScopes = NamedTuple("IdsWithScopes", [("ids_u16", bytes), ("scopes_u16", bytes)])
EngramKeys = NamedTuple("EngramKeys", [("serial_keys", bytes), ("enclosure_keys", bytes), ("mixed_keys", bytes), ("buckets_24head", bytes)])
ReferenceMessage = NamedTuple("ReferenceMessage", [("marked", str), ("tokens", tuple[str, ...]), ("count", int)])


class VocabTrainConfig(NamedTuple):
    vocab_size: int = 768; max_piece_len: int = 12; overshoot: float = 1.15; em_iters: int = 2
    floor: float = 1e-30; docs_per_source: int = 256; max_bytes_per_source: int = 1_048_576; min_pair_freq: int = 2


_DEFAULT_TRAIN_CONFIG = VocabTrainConfig()
VocabArtifact = NamedTuple("VocabArtifact", [("name", str), ("method", int), ("vocab_size", int), ("max_piece_len", int), ("ccv1_bytes", bytes), ("stats", dict)])


def _land_scalar(s: bytes | memoryview, i: int) -> tuple[int, int]:
    b0 = s[i]
    if b0 < 0x80:
        return b0, i + 1
    n = 1 if (0xC2 <= b0 <= 0xDF) else (2 if (0xE0 <= b0 <= 0xEF) else (3 if (0xF0 <= b0 <= 0xF4) else 0))
    if n == 0 or i + 1 + n > len(s):
        return 0x110000, i + 1
    c = b0 & ((1 << (6 - n)) - 1)
    for j in range(1, n + 1):
        x = s[i + j]
        if (x & 0xC0) != 0x80:
            return 0x110000, i + 1
        c = (c << 6) | (x & 0x3F)
    if (n == 2 and c < 0x800) or (n == 3 and c < 0x10000) or (0xD800 <= c <= 0xDFFF) or c > 0x10FFFF:
        return 0x110000, i + 1
    return c, i + 1 + n


def _land_case_delta(c: int, to_lower: bool) -> int:
    if c < 128:
        return 32 if (65 <= c <= 90 if to_lower else 97 <= c <= 122) else 0
    for rlo, rhi, d, st in _CASE_RANGES:
        lo, hi = (rlo, rhi) if to_lower else (rlo + d, rhi + d)
        if lo <= c <= hi and (not st or ((c - lo) & 1) == 0):
            return d
    return 0


def _land_kind(c: int) -> int:
    if c < 128:
        return 1 if ((65 <= c <= 90) or (97 <= c <= 122)) else (2 if (32 < c < 127 and not (48 <= c <= 57)) else 0)
    if c >= 0x10000 or (0x3400 <= c <= 0x4DBF) or (0x4E00 <= c <= 0x9FFF) or (0xF900 <= c <= 0xFAFF) or (0xAC00 <= c <= 0xD7A3) or c in (0x3005, 0x3006, 0x303B, 0x303C) or (0x3031 <= c <= 0x3035):
        return 0
    return 1 if ((0xC0 <= c <= 0xD6) or (0xD8 <= c <= 0xF6) or (0xF8 <= c <= 0x2AF) or (0x370 <= c <= 0x52F) or (0x531 <= c <= 0x587) or (0x5D0 <= c <= 0x5EA) or (0x620 <= c <= 0x64A) or (0x904 <= c <= 0x939) or (0x3041 <= c <= 0x3096) or (0x30A1 <= c <= 0x30FA)) else 0


def land_mark(data, capscode: bool = True) -> bytes:
    s = bytes(data); n = len(s); out = bytearray(); space = apos = False; i = 0
    while i < n:
        a = i; c, i = _land_scalar(s, i); role = _land_kind(c)
        if role == 0:
            apos = False
            if 0xF5 <= s[a] <= 0xF9:
                out.append(0xF9)
            out.extend(s[a:i]); continue
        title = _land_case_delta(c, True) != 0; all_c = bool(capscode); ln = 0
        while True:
            dl = _land_case_delta(c, True); lc = c + dl
            inv = (dl != 0) and (_land_case_delta(lc, False) == dl) and (_land_kind(lc) == 1)
            title = title and ((dl == 0) if ln else inv); all_c = all_c and inv; ln += 1
            if i >= n:
                break
            c2, nx = _land_scalar(s, i)
            if _land_kind(c2) != role:
                break
            c, i = c2, nx
        run = s[a:i]; contr = apos and run in (b"s", b"t", b"d", b"m", b"ll", b"re", b"ve"); apos = (run == b"'")
        left = (role == 1 and not contr) or (a > 0 and s[a - 1] == 32); right = (role == 1) or (i < n and s[i] == 32)
        if space and left and out:
            out.pop()
        space = False; all_c = all_c and (ln >= 4)
        if all_c or title:
            out.append(0xF8 if all_c else 0xF7)
        if left:
            out.append(0xF5)
        if title or all_c:
            j = a
            while True:
                cj, j = _land_scalar(s, j); out.extend(chr(cj + _land_case_delta(cj, True)).encode("utf-8"))
                if not (all_c and j < i):
                    break
            out.extend(s[j:i])
        else:
            out.extend(run)
        if right:
            out.append(0xF6)
        if right and i + 1 < n and s[i] == 32:
            space = _land_kind(_land_scalar(s, i + 1)[0]) != 0
    return bytes(out)


class _LandUnmarker:
    __slots__ = ("count", "produced", "end", "one", "all_c", "last_word", "done", "malformed", "pend")

    def __init__(self, expected_count: int) -> None:
        self.count, self.produced = int(expected_count), 0
        self.end = self.one = self.all_c = self.last_word = self.malformed = False
        self.done = (self.count == 0); self.pend = bytearray()

    def push(self, chunk: bytes) -> tuple[bytes, bytes]:
        if self.done:
            return b"", chunk
        s = bytes(self.pend + chunk) if self.pend else chunk; self.pend.clear()
        out = bytearray(); i, sn = 0, len(s)
        while i < sn and not self.done:
            if self.produced >= self.count:
                if self.last_word:
                    if s[i] == 0xF6:
                        i += 1
                    else:
                        self.malformed = True
                self.done = True; break
            b = s[i]
            if b in (0xF7, 0xF8):
                self.one, self.all_c = (b == 0xF7), (b == 0xF8); i += 1; continue
            if b == 0xF5:
                if self.end:
                    out.append(32); self.produced += 1
                self.end = False; i += 1; continue
            if b == 0xF6:
                self.end = True; self.one = self.all_c = False; i += 1; continue
            self.end = False
            if b == 0xF9:
                if i + 1 == sn:
                    self.pend.append(0xF9); i = sn; break
                out.append(s[i + 1]); self.produced += 1; i += 2; self.last_word = self.one = False; continue
            left = self.count - self.produced
            w = 1 + (1 if 0xC2 <= b <= 0xDF else (2 if 0xE0 <= b <= 0xEF else (3 if 0xF0 <= b <= 0xF4 else 0)))
            if w > sn - i and (self.one or self.all_c or w <= left):
                self.pend.extend(s[i:]); i = sn; break
            win = s if (self.one or self.all_c or left >= sn - i) else memoryview(s)[:i + left]
            j = i; c, i = _land_scalar(win, i); self.last_word = (_land_kind(c) == 1)
            raw_c = chr(c - _land_case_delta(c, False)).encode("utf-8") if ((self.one or self.all_c) and self.last_word) else bytes(s[j:i])
            if self.produced + len(raw_c) > self.count:
                self.malformed = True; out.extend(raw_c[:self.count - self.produced]); self.produced = self.count; self.done = True; break
            out.extend(raw_c); self.produced += len(raw_c); self.one = False
        if not self.done and self.produced >= self.count and not self.last_word:
            self.done = True
        return bytes(out), (s[i:] if self.done and i < sn else b"")


def land_unmark(data) -> tuple[bytes, bool]:
    raw = bytes(data); u = _LandUnmarker(len(raw) * 2 + 16); dec, _ = u.push(raw)
    if u.pend:
        dec += bytes(u.pend); u.malformed = True
    return dec, not u.malformed


def spelling_intervals_bytes(raw: bytes, is_text: bool, method: int) -> list[bytes]:
    if not raw:
        return []
    if not is_text or method not in (3, 4):
        return [raw]
    txt = land_mark(raw, capscode=(method == 4))
    out, start, cased, i, n = [], 0, False, 0, len(txt)
    while i < n:
        b = txt[i]
        if b == 0xF5:
            end = i - (1 if cased else 0)
            if end > start:
                out.append(txt[start:end])
            start = end
        elif b == 0xF6:
            if i + 1 > start:
                out.append(txt[start:i + 1])
            start = i + 1
        elif b == 0xF9:
            i += 1
        cased = b in (0xF7, 0xF8); i += 1
    if n > start:
        out.append(txt[start:n])
    return out


class StreamingIDTransducer:
    def __init__(self, vt: VocabTables) -> None:
        self._vt, self._words = vt, vt.words; self.reset()

    def reset(self) -> None:
        self._wire = bytearray(); self._unm: _LandUnmarker | None = None
        self._stack = [[0, 1, 0, 0xFF, 0, False, 0, 0, 0]]
        self._ph, self._rem, self._vsh, self._vval = 0, 4, 0, 0
        self._kh = self._ksp = self._dp1 = self._bmark = self._ext = self._vspec = self._occ = 0
        self._hext = self._hspec = False; self._mlo = self._mhi = 0
        self._plv = self._prem = self._pw = self._pnxt = self._pbs = 0

    @property
    def current_scope_u16(self) -> int:
        if self._ph == 0:
            return _sc_before(0, 1, 0, 1)
        if self._ph == 9:
            return self._rem
        if self._ph == 2:
            h0, dp0, sp0 = self._stack[-1][:3]
            return _sc_before(h0, 2, sp0, dp0)
        return _sc_before(self._kh, self._ph, self._ksp, self._dp1)

    def _lift(self, sc: int) -> None:
        self._ph, self._rem = 9, sc

    def _enter_after_meta(self) -> None:
        bm = self._bmark
        if bm & BIT_SUPPORT:
            if not self._hext or self._ext <= 0:
                self._lift(self.current_scope_u16); return
            if self._ext == 1 and (bm & BIT_VALUES):
                self._occ = 1; self._enter_values(); return
            if self._ext <= 64:
                self._ph, self._plv, self._prem, self._pw, self._pbs = 7, 0, (self._ext + 7) >> 3, 0, 0; return
            hp, cap = 1, 64
            while cap < self._ext:
                cap <<= 6; hp += 1
            self._ph, self._plv, self._prem, self._pw, self._pnxt, self._pbs = 7, hp, 8, 0, 0, 0; return
        self._occ = self._stack[-1][6]; self._enter_values()

    def _enter_values(self) -> None:
        bm = self._bmark
        if bm & BIT_VALUES:
            if not self._hspec:
                self._lift(_sc_before(self._kh, 8, self._ksp, self._dp1)); return
            vb = (self._occ * _WIDTH_FROM_CODE[self._vspec & 7] + 7) >> 3
            if vb > 0:
                self._ph, self._rem = 8, vb
                if self._vt.method in (3, 4) and ((self._vspec & 7) == 4) and not (self._vspec & 0x28) and (self._mhi - self._mlo >= 4) and (self._wire[self._mlo:self._mlo + 4] in (b"TEXT", b"CHAT")):
                    self._unm = _LandUnmarker(vb)
                return
        self._finish_enc()

    def _finish_enc(self) -> None:
        bm = self._bmark
        if not (bm & BIT_LEAF):
            inh_occ = 0 if ((bm & BIT_SUPPORT) and self._occ == 0) else (self._occ if (bm & BIT_SUPPORT) else self._stack[-1][6])
            self._stack.append([self._kh, self._dp1, self._ksp, self._vspec if self._hspec else self._stack[-1][3], self._ext, self._hext, inh_occ, self._mlo, self._mhi])
        self._ph = 2

    def _feed_raw(self, chunk: bytes | memoryview) -> None:
        i, n = 0, len(chunk)
        while i < n:
            ph = self._ph
            if ph == 8:
                tk = min(self._rem, n - i); self._wire.extend(chunk[i:i + tk]); i += tk; self._rem -= tk
                if self._rem == 0:
                    self._finish_enc()
                continue
            if ph == 6:
                tk = min(self._rem, n - i); self._wire.extend(chunk[i:i + tk]); i += tk; self._rem -= tk
                if self._rem == 0:
                    self._mhi = len(self._wire); self._kh = _sc_meta(self._kh, self._wire[self._mlo:self._mhi]); self._enter_after_meta()
                continue
            if ph == 9:
                self._wire.extend(chunk[i:]); break
            b = chunk[i]; i += 1; self._wire.append(b)
            if ph == 0:
                if b != CCA3_MAGIC[4 - self._rem]:
                    self._lift(0); continue
                self._rem -= 1
                if self._rem == 0:
                    self._ph = 2
            elif ph == 2:
                h0, dp0, sp0, inh_sp, inh_ext, inh_hext, _, inh_mlo, inh_mhi = self._stack[-1]
                sc_b = _sc_before(h0, 2, sp0, dp0)
                if b == 0:
                    if len(self._stack) == 1:
                        self._lift(_sc_before(0, 0, 0, 1))
                    else:
                        self._stack.pop()
                elif b & 0x80:
                    self._lift(sc_b)
                else:
                    self._bmark, self._dp1 = b, dp0 + 1; self._kh, self._ksp = _sc_child(h0, b, dp0 + 1), sp0
                    self._ext, self._hext = inh_ext, inh_hext; self._vspec, self._hspec = (inh_sp if inh_sp != 0xFF else 0), (inh_sp != 0xFF)
                    self._mlo, self._mhi = inh_mlo, inh_mhi
                    if b & BIT_EXTENT:
                        self._ph, self._vsh, self._vval = 3, 0, 0
                    elif b & BIT_SPEC:
                        self._ph = 4
                    elif b & BIT_META:
                        self._ph, self._vsh, self._vval = 5, 0, 0
                    else:
                        self._enter_after_meta()
            elif ph in (3, 5):
                if self._vsh > 63 or (self._vsh == 63 and b > 1) or (b < 0x80 and b == 0 and self._vsh > 0):
                    self._lift(self.current_scope_u16); continue
                self._vval |= (b & 0x7F) << self._vsh
                if b < 0x80:
                    if ph == 3:
                        self._ext, self._hext = self._vval, True
                        if self._bmark & BIT_SPEC:
                            self._ph = 4
                        elif self._bmark & BIT_META:
                            self._ph, self._vsh, self._vval = 5, 0, 0
                        else:
                            self._enter_after_meta()
                    else:
                        self._mlo = len(self._wire)
                        if self._vval == 0:
                            self._mhi = self._mlo; self._enter_after_meta()
                        else:
                            self._ph, self._rem = 6, self._vval
                else:
                    self._vsh += 7
            elif ph == 4:
                if b & 0xC0:
                    self._lift(self.current_scope_u16); continue
                self._vspec, self._hspec = b, True; self._kh = _sc_spec(self._kh, b); self._ksp = b
                if self._bmark & BIT_META:
                    self._ph, self._vsh, self._vval = 5, 0, 0
                else:
                    self._enter_after_meta()
            elif ph == 7:
                self._pw |= b << (self._pbs * 8); self._pbs += 1; self._prem -= 1
                if self._plv == 0:
                    if self._prem == 0:
                        if self._pw >> self._ext:
                            self._lift(self.current_scope_u16); continue
                        self._occ = self._pw.bit_count()
                        if (self._bmark & BIT_ACCUM) and self._occ > 0:
                            self._stack[-1][6] += self._occ
                        self._enter_values()
                elif self._pbs == 8:
                    self._pnxt += self._pw.bit_count(); self._pw = self._pbs = 0
                    if self._prem == 0:
                        self._plv -= 1
                        if self._plv == 0:
                            self._occ = self._pnxt
                            if (self._bmark & BIT_ACCUM) and self._occ > 0:
                                self._stack[-1][6] += self._occ
                            self._enter_values()
                        else:
                            self._prem, self._pnxt = self._pnxt * 8, 0

    def _push_bytes(self, w: bytes) -> None:
        cur = w
        while cur:
            if self._unm is not None:
                dec, left = self._unm.push(cur)
                if dec:
                    self._feed_raw(dec)
                if self._unm is not None and self._unm.done:
                    self._unm = None; cur = left
                else:
                    break
            else:
                self._feed_raw(cur); break

    def push_id(self, tok_id: int) -> int:
        self._push_bytes(self._words[int(tok_id) & 0xFFFF])
        return self.current_scope_u16

    def push_ids(self, ids_bytes) -> None:
        raw = bytes(memoryview(ids_bytes).cast("B")) if not isinstance(ids_bytes, (bytes, bytearray)) else bytes(ids_bytes)
        arr = array("H"); arr.frombytes(raw); words = self._words
        for tid in arr:
            self._push_bytes(words[tid])

    def snapshot(self) -> CCAForest:
        f = cca3_detokenize(self._wire)
        return f._replace(closed=False) if (self._unm is not None and not self._unm.done) else f

    def finish(self) -> CCAForest:
        return self.snapshot()

    def forest(self) -> CCAForest:
        return self.snapshot()


def detokenize_ids_forest(ids_bytes: bytes, vocab_or_bytes: VocabTables | bytes) -> CCAForest:
    vt = get_vocab_tables(vocab_or_bytes)
    if not ids_bytes:
        return cca3_detokenize(b"")
    raw = tensor_bytes(detokenize_ids_view(torch.frombuffer(bytearray(ids_bytes), dtype=torch.uint16), vt))
    if vt.method < 3 or (b"TEXT" not in raw and b"CHAT" not in raw):
        return cca3_detokenize(raw)
    tx = StreamingIDTransducer(vt); tx.push_ids(ids_bytes)
    return tx.finish()


def vocab(ccv1_bytes) -> VocabTables:
    return get_vocab_tables(bytes(ccv1_bytes))


def tokenize_gif_ids(data, book, *, cuts=False, arrival_window: int = 16):
    res = tokenize_gif_ids_fused(bytes(data), book, cuts=bool(cuts), arrival_window=int(arrival_window))
    pair = IdsWithScopes(*res[:2])
    return (pair, res[2]) if cuts else pair


def encode_to_ids_with_scopes(wire, book, *, release_byte: int | None = None):
    res = encode_wire_to_ids_fused(bytes(wire), book, release_byte)
    return IdsWithScopes(*res) if release_byte is None else res


def action_window(wire, book, raw_bytes, release_byte=0) -> ActionWindow:
    ids_b, sc_b, prompt = encode_wire_to_ids_fused(bytes(wire), book, int(release_byte))
    return ActionWindow(ids_b, sc_b, prompt, int(raw_bytes))


def encode_ids(forest, book) -> bytes:
    w = forest.wire if hasattr(forest, "wire") else bytes(forest)
    return encode_wire_to_ids_fused(w, book)[0]


def detokenize_ids(ids, book, *, bind_and_audit=True) -> CCAForest:
    raw = bytes(memoryview(ids).cast("B")) if not isinstance(ids, (bytes, bytearray)) else bytes(ids)
    return detokenize_ids_forest(raw, book)


def detokenize_ids_into(ids, book, target) -> bool:
    f = detokenize_ids(ids, book)
    raw = cca3_detokenize_outer_bytes(f.wire, len(target) + 1)
    if len(raw) != len(target):
        return False
    memoryview(target)[:] = raw
    return True


def encode_content(data, book, *, text: bool) -> bytes:
    vt, raw = get_vocab_tables(book), bytes(data)
    if not raw:
        return b""
    chunks = spelling_intervals_bytes(raw, text and vt.method >= 3, vt.method)
    joined = b"".join(chunks)
    if not joined:
        return b""
    offs, pos = [], 0
    for ch in chunks:
        offs.append((pos, len(ch), 6, 0)); pos += len(ch)
    ids_u16, _, _ = default_engine().encode_spans_viterbi(torch.frombuffer(bytearray(joined), dtype=torch.uint8), torch.tensor(offs, dtype=torch.int32), torch.zeros(len(joined), dtype=torch.uint16), vt, rounds=1)
    return tensor_bytes(ids_u16)


def decode_content(ids, book, *, text: bool) -> bytes:
    vt = get_vocab_tables(book)
    raw_b = bytes(memoryview(ids).cast("B")) if not isinstance(ids, (bytes, bytearray)) else bytes(ids)
    raw = tensor_bytes(detokenize_ids_view(torch.frombuffer(bytearray(raw_b), dtype=torch.uint16), vt))
    return land_unmark(raw)[0] if (text and vt.method >= 3) else raw


def engram_extract_keys(ids_u16, scopes_u16, num_buckets=131072) -> EngramKeys:
    ib = bytes(memoryview(ids_u16).cast("B")) if not isinstance(ids_u16, (bytes, bytearray)) else bytes(ids_u16)
    sb = bytes(memoryview(scopes_u16).cast("B")) if not isinstance(scopes_u16, (bytes, bytearray)) else bytes(scopes_u16)
    k64, b32 = engram_keys_view(torch.frombuffer(bytearray(ib), dtype=torch.uint16), torch.frombuffer(bytearray(sb), dtype=torch.uint16), int(num_buckets))
    return EngramKeys(tensor_bytes(k64[:, :12]), tensor_bytes(k64[:, 12:20]), tensor_bytes(k64[:, 20:24]), tensor_bytes(b32))


class _EngramCursor:
    def __init__(self) -> None:
        self._ids, self._sc = bytearray(), bytearray()

    def reset(self) -> None:
        self._ids.clear(); self._sc.clear()

    def push(self, tok_id: int, scope_u16: int, num_buckets: int = 131072) -> torch.Tensor:
        self._ids.extend(struct.pack("<H", int(tok_id) & 0xFFFF)); self._sc.extend(struct.pack("<H", int(scope_u16) & 0xFFFF))
        return engram_keys_view(torch.frombuffer(self._ids, dtype=torch.uint16), torch.frombuffer(self._sc, dtype=torch.uint16), int(num_buckets))[1][-1]

    def step(self, tok_id: int, scope_u16: int, num_buckets: int = 131072) -> tuple[bytes, bytes, bytes, bytes]:
        self._ids.extend(struct.pack("<H", int(tok_id) & 0xFFFF)); self._sc.extend(struct.pack("<H", int(scope_u16) & 0xFFFF))
        k64, b32 = engram_keys_view(torch.frombuffer(self._ids, dtype=torch.uint16), torch.frombuffer(self._sc, dtype=torch.uint16), int(num_buckets))
        row = k64[-1]
        return tensor_bytes(row[:12]), tensor_bytes(row[12:20]), tensor_bytes(row[20:24]), tensor_bytes(b32[-1])


def id_transducer(book, *, bind_and_audit=True) -> StreamingIDTransducer:
    return StreamingIDTransducer(get_vocab_tables(book))


def engram_cursor() -> _EngramCursor:
    return _EngramCursor()


def _validate_ccv1_entries(pieces: tuple[bytes, ...], scores: tuple[float, ...]) -> None:
    if len(pieces) != len(scores) or not 256 <= len(pieces) <= 65536 or pieces[:256] != _ATOMS or len(set(pieces)) != len(pieces) or not all(map(math.isfinite, scores)):
        raise ValueError("invalid CCV1 entries")


def pack_ccv1(method: int, pieces: tuple[bytes, ...], scores: tuple[float, ...]) -> bytes:
    if method not in (0, 1, 2, 3, 4):
        raise ValueError(f"CCV1 method must be in 0..4, got {method}")
    _validate_ccv1_entries(pieces, scores)
    buf = bytearray(_CCV1_HDR.pack(b"CCV1", method, len(pieces)))
    for w, sc in zip(pieces, scores, strict=True):
        buf.extend(_CCV1_ENTRY.pack(len(w), float(sc))); buf.extend(w)
    return bytes(buf)


def unpack_ccv1(raw: bytes) -> tuple[int, tuple[bytes, ...], tuple[float, ...]]:
    magic, method, count = _CCV1_HDR.unpack_from(raw, 0)
    if magic != b"CCV1" or method not in (0, 1, 2, 3, 4):
        raise ValueError("invalid CCV1 header")
    pos, pieces, scores = _CCV1_HDR.size, [], []
    for _ in range(count):
        wlen, sc = _CCV1_ENTRY.unpack_from(raw, pos); pos += _CCV1_ENTRY.size
        pieces.append(raw[pos:pos + wlen]); scores.append(sc); pos += wlen
    tp, ts = tuple(pieces), tuple(scores); _validate_ccv1_entries(tp, ts)
    return method, tp, ts


def fit_joint(groups, weights=None, config: VocabTrainConfig = _DEFAULT_TRAIN_CONFIG, *, method: int = 3, name: str = "") -> VocabArtifact:
    g_tup = tuple(tuple(bytes(x) for x in g) for g in groups)
    w_tup = tuple(1.0 for _ in g_tup) if weights is None else tuple(float(w) for w in weights)
    vocab_size, max_piece_len, overshoot, em_iters, floor, min_pair_freq = int(config.vocab_size), int(config.max_piece_len), float(config.overshoot), int(config.em_iters), float(config.floor), int(config.min_pair_freq)
    if method == 0 or vocab_size <= 256 or max_piece_len <= 1:
        ccv1_b = pack_ccv1(int(method), _ATOMS, (-6.0,) * 256)
        return VocabArtifact(name or f"raw-256", int(method), 256, 1, ccv1_b, {"seed_size": 256, "em_iters": 0})
    g_chunks: list[tuple[float, bytes, list[tuple[int, int, int, int]]]] = []
    cand_scores: dict[bytes, float] = {}
    max_l = min(64, max(2, max_piece_len))
    for g_docs, gw in zip(g_tup, w_tup):
        if gw <= 0 or not g_docs:
            continue
        eng = default_engine(); vt_tmp = pack_ccv1_tables(pack_ccv1(int(method), _ATOMS, (-6.0,) * 256))
        eng.encode_wires_batch(list(g_docs), vt_tmp); slab = eng.arena.slab_u8
        sm_o, w_o, sp_o = (_M_SMETA + 0x80000, _OFF_WIRE + 0x18000000, _OFF_SPANS + 0x04000000) if method in (3, 4) else (_M_SMETA, _OFF_WIRE, _OFF_SPANS)
        hdr = slab[sm_o:sm_o + 16].view(torch.int32); w_tot, n_sp = int(hdr[0].item()), int(hdr[1].item())
        if w_tot == 0 or n_sp == 0:
            continue
        raw_g = tensor_bytes(slab[w_o:w_o + w_tot])
        sp_l = [tuple(r) for r in slab[sp_o:sp_o + n_sp * 16].view(torch.int32).reshape(n_sp, 4).tolist() if r[1] > 0]
        g_chunks.append((gw, raw_g, sp_l)); scale = gw / max(1, len(raw_g))
        t_u8 = torch.frombuffer(bytearray(raw_g), dtype=torch.uint8)
        for ln in range(2, min(max_l + 1, len(raw_g) + 1)):
            wins = t_u8.unfold(0, ln, 1)
            if method in (3, 4) and ln > 2:
                mid = wins[:, 1:-1]
                wins = wins[~((mid == 0xF5) | (mid == 0xF7) | (mid == 0xF8)).any(dim=1) & ~(wins[:, :-1] == 0xF6).any(dim=1)]
            if wins.numel() == 0:
                continue
            h = torch.zeros(wins.shape[0], dtype=torch.int64)
            for col in range(ln):
                h = splitmix64_tensor(h ^ wins[:, col].to(torch.int64))
            uh, inv, cnts = torch.unique(h, return_inverse=True, return_counts=True)
            keep = cnts >= max(1, min_pair_freq)
            if not bool(keep.any()):
                continue
            first_pos = torch.zeros(uh.numel(), dtype=torch.int64); rev_pos = torch.arange(inv.numel() - 1, -1, -1, dtype=torch.int64)
            first_pos.scatter_(0, inv[rev_pos], rev_pos)
            for ki in keep.nonzero(as_tuple=True)[0].tolist():
                w_b = bytes(wins[int(first_pos[ki].item())].tolist())
                if 0xF9 in w_b and w_b[-1] == 0xF9 and w_b.count(0xF9) % 2 == 1:
                    continue
                cand_scores[w_b] = cand_scores.get(w_b, 0.0) + int(cnts[ki].item()) * (len(w_b) - 1) * scale
    n_comp_target = max(0, vocab_size - 256)
    seed_cap = min(65536 - 256, max(n_comp_target, int(math.ceil(n_comp_target * max(1.0, overshoot)))))
    ranked = sorted(cand_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:seed_cap]
    pieces = list(_ATOMS) + [w for w, _ in ranked]
    tot_mass = sum(cand_scores.values()) + 256.0
    scores = [math.log(max(floor, 1.0 / tot_mass))] * 256 + [math.log(max(floor, sc / tot_mass)) for _, sc in ranked]
    eng = default_engine()
    for _ in range(max(1, em_iters)):
        vt = pack_ccv1_tables(pack_ccv1(2 if method == 1 else int(method), tuple(pieces), tuple(scores)))
        acc = torch.zeros(len(pieces), dtype=torch.float64)
        for gw, raw_g, sp_l in g_chunks:
            ids_t, _, _ = eng.encode_spans_viterbi(torch.frombuffer(bytearray(raw_g), dtype=torch.uint8), torch.tensor(sp_l, dtype=torch.int32), torch.zeros(len(raw_g), dtype=torch.uint16), vt, rounds=1)
            bc = torch.bincount(ids_t.view(torch.int16).to(torch.int64) & 0xFFFF, minlength=len(pieces)).to(torch.float64)
            acc += bc * (gw / max(1.0, float(bc.sum().item())))
        acc[:256] = acc[:256].clamp_min(1e-9)
        if len(pieces) > vocab_size:
            top_i = sorted(torch.topk(acc[256:] * torch.tensor([len(w) - 1 for w in pieces[256:]], dtype=torch.float64), min(n_comp_target, len(pieces) - 256)).indices.tolist())
            pieces = pieces[:256] + [pieces[256 + i] for i in top_i]
            acc = torch.cat((acc[:256], acc[256 + torch.tensor(top_i, dtype=torch.int64)]))
        z = float(acc.sum().item()); scores = [math.log(max(floor, float(v) / z)) for v in acc.tolist()]
    tp, ts = tuple(pieces), tuple(scores); ccv1_b = pack_ccv1(int(method), tp, ts)
    tag = name or f"{ {0:'raw',1:'mingram-last',2:'mingram',3:'clodtok',4:'clodtok-caps'}[int(method)] }-{len(tp)}"
    return VocabArtifact(tag, int(method), len(tp), max(map(len, tp)), ccv1_b, {"seed_size": 256 + len(ranked), "final_size": len(tp), "em_iters": em_iters})


def retie_mingram_last(mingram_ccv1: bytes) -> bytes:
    if len(mingram_ccv1) < 9 or mingram_ccv1[:5] != b"CCV1\x02":
        raise ValueError("expected valid CCV1 bytes")
    return b"CCV1\x01" + mingram_ccv1[5:]


def reference_message(text: str, version: str = "3.0") -> ReferenceMessage:
    import ctok
    return ReferenceMessage(ctok.marked_stream(text, version), tuple(ctok.tokenize(text, version)), ctok.token_count(text, version))
