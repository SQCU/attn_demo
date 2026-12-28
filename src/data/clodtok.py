"""clodtok — vocabulary & ID transducer over ccctok disclosures via fused_views (zero C/C++)."""
from __future__ import annotations
import math, struct
from typing import NamedTuple
import torch
from .ccctok import ROLE_NAMES, detokenize as cca3_detokenize, detokenize_outer_bytes as cca3_detokenize_outer_bytes
from .cca.fused_views import (
    SPAN_ENCLOSURE, SPAN_STREAM, VocabTables, default_engine, detokenize_ids_view,
    encode_wire_to_ids_fused, engram_keys_view, get_vocab_tables, tokenize_gif_ids_fused,
)

VOCAB_METHODS = {"mingram-last": 1, "mingram": 2, "clodtok": 3}
SPELLING = "ccctok/clodtok-2"
_CCV1_HDR, _CCV1_ENTRY = struct.Struct("<4sBI"), struct.Struct("<Id")
_ATOMS: tuple[bytes, ...] = tuple(bytes((i,)) for i in range(256))

IdsWithScopes = NamedTuple("IdsWithScopes", [("ids_u16", bytes), ("scopes_u16", bytes)])
EngramKeys = NamedTuple("EngramKeys", [("serial_keys", bytes), ("enclosure_keys", bytes), ("mixed_keys", bytes), ("buckets_24head", bytes)])
ReferenceMessage = NamedTuple("ReferenceMessage", [("marked", str), ("tokens", tuple[str, ...]), ("count", int)])
ActionWindow = NamedTuple("ActionWindow", [("ids_u16", bytes), ("scopes_u16", bytes), ("prompt_ids", int), ("raw_bytes", int)])


class VocabTrainConfig(NamedTuple):
    vocab_size: int = 768; max_piece_len: int = 12; overshoot: float = 1.15; em_iters: int = 2
    floor: float = 1e-30; docs_per_source: int = 256; max_bytes_per_source: int = 1_048_576; min_pair_freq: int = 2


_DEFAULT_TRAIN_CONFIG = VocabTrainConfig()
VocabArtifact = NamedTuple("VocabArtifact", [("name", str), ("method", int), ("vocab_size", int), ("max_piece_len", int), ("ccv1_bytes", bytes), ("stats", dict)])


def vocab(ccv1_bytes) -> VocabTables:
    return get_vocab_tables(bytes(ccv1_bytes))


def tokenize_gif_ids(data, book, *, cuts=False):
    res = tokenize_gif_ids_fused(bytes(data), book, cuts=bool(cuts))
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


def detokenize_ids(ids, book, *, bind_and_audit=True):
    vt = get_vocab_tables(book)
    ids_t = torch.frombuffer(bytearray(ids), dtype=torch.uint16)
    return cca3_detokenize(bytes(detokenize_ids_view(ids_t, vt)))


def detokenize_ids_into(ids, book, target) -> bool:
    vt = get_vocab_tables(book)
    wire = bytes(detokenize_ids_view(torch.frombuffer(bytearray(ids), dtype=torch.uint16), vt))
    raw = cca3_detokenize_outer_bytes(wire, len(target) + 1)
    if len(raw) != len(target):
        return False
    memoryview(target)[:] = raw
    return True


def land_mark(data, capscode=True) -> bytes:
    raw, out, i, space, apos = bytes(data), bytearray(), 0, False, False
    n = len(raw)
    while i < n:
        b0 = raw[i]
        iw = (65 <= b0 <= 90) or (97 <= b0 <= 122)
        ip = (32 < b0 < 127) and not iw and not (48 <= b0 <= 57)
        if not (iw or ip):
            apos = False
            if 0xF5 <= b0 <= 0xF9:
                out.append(0xF9)
            out.append(b0); i += 1; continue
        a = i
        while i < n:
            c = raw[i]; cw = (65 <= c <= 90) or (97 <= c <= 122); cp = (32 < c < 127) and not cw and not (48 <= c <= 57)
            if (cw != iw) or (cp != ip):
                break
            i += 1
        run = raw[a:i]
        title = (65 <= run[0] <= 90) and all(not (65 <= x <= 90) for x in run[1:])
        all_c = bool(capscode) and len(run) >= 4 and all(65 <= x <= 90 for x in run)
        contr = apos and run in (b"s", b"t", b"d", b"m", b"ll", b"re", b"ve"); apos = (run == b"'")
        left, right = (iw and not contr) or (a > 0 and raw[a - 1] == 32), iw or (i < n and raw[i] == 32)
        if space and left and out:
            out.pop()
        space = False
        if all_c or title:
            out.append(0xF8 if all_c else 0xF7)
        if left:
            out.append(0xF5)
        out.extend(run.lower() if all_c else (bytes((run[0] + 32,)) + run[1:] if title else run))
        if right:
            out.append(0xF6)
        if right and i + 1 < n and raw[i] == 32:
            nx = raw[i + 1]; space = (65 <= nx <= 90) or (97 <= nx <= 122) or ((32 < nx < 127) and not (48 <= nx <= 57))
    return bytes(out)


def land_unmark(data) -> tuple[bytes, bool]:
    raw, out, i, end, one, all_c, ok = bytes(data), bytearray(), 0, False, False, False, True
    n = len(raw)
    while i < n:
        b = raw[i]
        if b in (0xF7, 0xF8):
            one, all_c = (b == 0xF7), (b == 0xF8); i += 1
        elif b == 0xF5:
            if end:
                out.append(32)
            end = False; i += 1
        elif b == 0xF6:
            end = True; one = all_c = False; i += 1
        elif b == 0xF9:
            end = False
            if i + 1 >= n:
                ok = False; break
            out.append(raw[i + 1]); i += 2
        else:
            end = False
            if (one or all_c) and (97 <= b <= 122):
                b -= 32
            one = False; out.append(b); i += 1
    return bytes(out), ok


def encode_content(data, book, *, text: bool) -> bytes:
    vt, raw = get_vocab_tables(book), bytes(data)
    payload = land_mark(raw, capscode=(vt.method == 4)) if (text and vt.method >= 3) else raw
    if not payload:
        return b""
    sp = torch.tensor([[0, len(payload), 6, 0]], dtype=torch.int32)
    ids_u16, _, _ = default_engine().encode_spans_viterbi(torch.frombuffer(bytearray(payload), dtype=torch.uint8), sp, torch.zeros(len(payload), dtype=torch.uint16), vt, rounds=1)
    return bytes(ids_u16.view(torch.uint8))


def decode_content(ids, book, *, text: bool) -> bytes:
    vt = get_vocab_tables(book)
    raw = bytes(detokenize_ids_view(torch.frombuffer(bytearray(ids), dtype=torch.uint16), vt))
    return land_unmark(raw)[0] if (text and vt.method >= 3) else raw


def engram_extract_keys(ids_u16, scopes_u16, num_buckets=131072) -> EngramKeys:
    ids_t = torch.frombuffer(bytearray(ids_u16), dtype=torch.uint16)
    sc_t = torch.frombuffer(bytearray(scopes_u16), dtype=torch.uint16)
    b24 = engram_keys_view(ids_t, sc_t, int(num_buckets)).contiguous()
    return EngramKeys(
        bytes(b24[:, :12].contiguous().view(torch.uint8)),
        bytes(b24[:, 12:20].contiguous().view(torch.uint8)),
        bytes(b24[:, 20:24].contiguous().view(torch.uint8)),
        bytes(b24.view(torch.uint8)),
    )


class _IDTransducer:
    def __init__(self, book, bind_and_audit: bool = True) -> None:
        self._vt, self._ids = get_vocab_tables(book), bytearray()

    def reset(self) -> None:
        self._ids.clear()

    def push_id(self, tok_id: int) -> int:
        self._ids.extend(struct.pack("<H", int(tok_id) & 0xFFFF))
        f = detokenize_ids(self._ids, self._vt)
        return int(f.wscope_u16[-1].item()) if f.wscope_u16.numel() else 0

    def forest(self):
        return detokenize_ids(self._ids, self._vt)


class _EngramCursor:
    def __init__(self) -> None:
        self._ids, self._sc = [], []

    def push(self, tok_id: int, scope_u16: int, num_buckets: int = 131072) -> torch.Tensor:
        self._ids.append(int(tok_id) & 0xFFFF); self._sc.append(int(scope_u16) & 0xFFFF)
        t_i = torch.tensor(self._ids[-4:], dtype=torch.int32).to(torch.uint16)
        t_s = torch.tensor(self._sc[-4:], dtype=torch.int32).to(torch.uint16)
        return engram_keys_view(t_i, t_s, int(num_buckets))[-1]


def id_transducer(book, *, bind_and_audit=True) -> _IDTransducer:
    return _IDTransducer(book, bool(bind_and_audit))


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
    tp, ts = tuple(pieces), tuple(scores)
    _validate_ccv1_entries(tp, ts)
    return method, tp, ts


def retie_mingram_last(mingram_ccv1: bytes) -> bytes:
    if len(mingram_ccv1) < 9 or mingram_ccv1[:5] != b"CCV1\x02":
        raise ValueError("expected valid CCV1 bytes")
    return b"CCV1\x01" + mingram_ccv1[5:]


def reference_message(text: str, version: str = "3.0") -> ReferenceMessage:
    import ctok
    return ReferenceMessage(ctok.marked_stream(text, version), tuple(ctok.tokenize(text, version)), ctok.token_count(text, version))
