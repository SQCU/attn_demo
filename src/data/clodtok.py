"""clodtok — one vocabulary over the independently disclosed intervals of ccctok.

No Python loop sees the corpus bytes, candidate pairs or Viterbi decisions.
The optional ctok reference is isolated from the reversible CCC data path.
"""
from __future__ import annotations

import math
from pathlib import Path
import struct
from typing import NamedTuple

from src.artifact_publication import write_bytes_atomic, write_json_atomic

from .ccctok import ROLE_NAMES, _native

VOCAB_METHODS = {"mingram-last": 1, "mingram": 2, "clodtok": 3}
SPELLING = "ccctok/clodtok-2"


class IdsWithScopes(NamedTuple):
    ids_u16: bytes
    scopes_u16: bytes


class EngramKeys(NamedTuple):
    serial_keys: bytes
    enclosure_keys: bytes
    mixed_keys: bytes
    buckets_24head: bytes


def action_window(wire, vocab, raw_bytes, release_byte=0):
    """Retain the scoped actions of a supplied CCC wire for adjacent training pairs."""
    return _native().cca_action_window(wire, vocab, raw_bytes, release_byte)


def field_tapes(root, *, dictionary="clodtok-768.ccv", holdout_mod=10, originals="", catalog="",
                observation=""):
    """Open an original roster, a field library, or a mixed action catalog."""
    return _native().CCAFieldTapes(str(root), dictionary, holdout_mod, str(originals), str(catalog), observation)


def id_transducer(vocab, *, bind_and_audit=True):
    """Streaming uint16 ID transducer with pre-action scope hash and actor handoff."""
    return _native().CCAIDTransducer(vocab, bind_and_audit)


def engram_cursor():
    """Pre-action 12S / 8E / 4M SplitMix64 Engram key cursor."""
    return _native().CCAEngramCursor()


def vocab(ccv1_bytes):
    """Load a CCV1 dictionary (methods 0..4: Literal, PathPiece-L, MinGram, marked, marked with caps)."""
    table = _native().CCAVocab()
    table.load_ccv1(ccv1_bytes)
    return table


def tokenize_gif_ids(data, vocab, *, cuts=False):
    """Publish field IDs and pre-action scopes. Optional cut offsets count IDs."""
    result = _native().cca_tokenize_gif_ids(data, vocab, cuts)
    pair = IdsWithScopes(*result[:2])
    return (pair, result[2]) if cuts else pair


def encode_content(data, vocab, *, text: bool) -> bytes:
    """Spell one complete byte string with the same rule used inside ccctok."""
    return _native().clodtok_encode_content(data, vocab, text)


def decode_content(ids, vocab, *, text: bool) -> bytes:
    """Expand a standalone field given the same text or binary declaration."""
    return _native().clodtok_decode_content(ids, vocab, text)


def encode_ids(forest, vocab):
    """Tile each disclosed header, metadata, support, value and close span."""
    return _native().cca_encode_ids(forest, vocab)


def encode_to_ids_with_scopes(wire, vocab, *, release_byte: int | None = None
                              ) -> IdsWithScopes | tuple[bytes, bytes, int]:
    """Spell the wire and record the pre-action scope, optionally counting IDs at a release."""
    result = _native().cca_encode_to_ids_with_scopes(wire, vocab, release_byte)
    return IdsWithScopes(*result) if release_byte is None else result


def detokenize_ids(ids, vocab, *, bind_and_audit=True):
    """Read packed uint16 IDs as a CCAForest.

    For trusted tapes, bind_and_audit=False retains the wire, intervals and
    enclosures needed by read_field. It skips per-site arrays and the audit
    of dictionary spelling. Use the default to inspect arbitrary generations.
    """
    return _native().cca_detokenize_ids(ids, vocab, bind_and_audit)


def detokenize_ids_into(ids, vocab, target):
    """Restore byte-tree actions directly to caller storage. Same contract as detokenize_into."""
    return _native().cca_detokenize_into(ids, target, vocab)


def engram_extract_keys(ids_u16, scopes_u16, num_buckets=131072) -> EngramKeys:
    """Extract packed 12S/8E/4M SplitMix64 Engram keys and 24-head bucket indices."""
    serial_k, enc_k, mix_k, buckets = _native().cca_engram_extract_keys(
        ids_u16, scopes_u16, int(num_buckets)
    )
    return EngramKeys(
        serial_keys=serial_k,
        enclosure_keys=enc_k,
        mixed_keys=mix_k,
        buckets_24head=buckets,
    )


def land_mark(data, capscode=True):
    """Reversible UTF-8 Land (0xF5..0xF9) content marker."""
    return _native().cca_land_mark(data, bool(capscode))


def land_unmark(data):
    """Non-throwing inverse of `land_mark`, returning (bytes, well_formed)."""
    return _native().cca_land_unmark(data)


_CCV1_HDR = struct.Struct("<4sBI")
_CCV1_ENTRY = struct.Struct("<Id")
_ATOMS: tuple[bytes, ...] = tuple(bytes((i,)) for i in range(256))


class VocabTrainConfig(NamedTuple):
    vocab_size: int = 768
    max_piece_len: int = 12
    overshoot: float = 1.15
    em_iters: int = 2
    floor: float = 1e-30
    docs_per_source: int = 256
    max_bytes_per_source: int = 1_048_576
    min_pair_freq: int = 2


_DEFAULT_TRAIN_CONFIG = VocabTrainConfig()


class VocabArtifact(NamedTuple):
    name: str
    method: int
    vocab_size: int
    max_piece_len: int
    ccv1_bytes: bytes
    stats: dict


def _validate_ccv1_entries(pieces: tuple[bytes, ...], scores: tuple[float, ...]) -> None:
    if len(pieces) != len(scores) or not 256 <= len(pieces) <= 65536:
        raise ValueError("CCV1 requires 256..65536 scored entries")
    if pieces[:256] != _ATOMS or len(set(pieces)) != len(pieces):
        raise ValueError("CCV1 requires ordered byte atoms followed by unique compounds")
    if not all(map(math.isfinite, scores)):
        raise ValueError("CCV1 scores must be finite")


def pack_ccv1(method: int, pieces: tuple[bytes, ...], scores: tuple[float, ...]) -> bytes:
    """Serialize (method, pieces, scores) to exact CCV1 binary format for Vocab::load_ccv1."""
    if method not in (0, 1, 2, 3, 4):
        raise ValueError(f"CCV1 method must be in 0..4, got {method}")
    _validate_ccv1_entries(pieces, scores)
    buf = bytearray()
    buf.extend(_CCV1_HDR.pack(b"CCV1", method, len(pieces)))
    for w, sc in zip(pieces, scores, strict=True):
        if not (1 <= len(w) <= 128):
            raise ValueError(f"CCV1 piece length must be in [1, 128], got {len(w)}")
        buf.extend(_CCV1_ENTRY.pack(len(w), float(sc)))
        buf.extend(w)
    return bytes(buf)


def unpack_ccv1(raw: bytes) -> tuple[int, tuple[bytes, ...], tuple[float, ...]]:
    """Deserialize CCV1 binary bytes into (method, pieces, scores)."""
    if len(raw) < _CCV1_HDR.size:
        raise ValueError("truncated CCV1 header")
    magic, method, count = _CCV1_HDR.unpack_from(raw, 0)
    if magic != b"CCV1" or method not in (0, 1, 2, 3, 4) or not (256 <= count <= 65536):
        raise ValueError(f"invalid CCV1 header: magic={magic!r} method={method} count={count}")
    pos = _CCV1_HDR.size
    pieces: list[bytes] = []
    scores: list[float] = []
    for _ in range(count):
        if pos + _CCV1_ENTRY.size > len(raw):
            raise ValueError("truncated CCV1 entry header")
        wlen, sc = _CCV1_ENTRY.unpack_from(raw, pos)
        pos += _CCV1_ENTRY.size
        if wlen == 0 or wlen > 128 or pos + wlen > len(raw):
            raise ValueError(f"invalid CCV1 entry length {wlen}")
        pieces.append(raw[pos : pos + wlen])
        scores.append(sc)
        pos += wlen
    if pos != len(raw):
        raise ValueError("trailing bytes in CCV1 file")
    entries = tuple(pieces), tuple(scores)
    _validate_ccv1_entries(*entries)
    return method, *entries


def retie_mingram_last(mingram_ccv1: bytes) -> bytes:
    """Create the exact-count method=1 twin (mingram-last.ccv) with identical pieces & scores."""
    if len(mingram_ccv1) < 9 or mingram_ccv1[:5] != b"CCV1\x02":
        raise ValueError("expected valid CCV1 bytes")
    return b"CCV1\x01" + mingram_ccv1[5:]


class ReferenceMessage(NamedTuple):
    marked: str
    tokens: tuple[str, ...]
    count: int


def reference_message(text: str, version: str = "3.0") -> ReferenceMessage:
    """Land's ctok==1.4.0 reconstruction including its own normalization and frame."""
    import ctok
    return ReferenceMessage(ctok.marked_stream(text, version), tuple(ctok.tokenize(text, version)),
                            ctok.token_count(text, version))


def reference_dictionary(version: str = "3.0") -> bytes:
    """Import Land's measured content pieces into CCV1. No lossy message normalization."""
    from ctok.constants import BOW_G, EOW_G, SHIFT_G, CAPS_G, TURN_GLYPHS
    from ctok.main import _family, _model

    source = _model(_family(version))
    markers = {c: bytes((245 + i,)) for i, c in enumerate((BOW_G, EOW_G, SHIFT_G, CAPS_G))}
    pieces = {b"".join(markers.get(c) or c.encode() for c in t)
              for t in source.vocab if not TURN_GLYPHS.intersection(t)}
    pieces.update(bytes.fromhex(prefix) for prefix in source.bytes.tokens)
    words = _ATOMS + tuple(sorted(w for w in pieces if len(w) > 1))
    return pack_ccv1(4 if source.allcaps_min else 3, words, (0.0,) * len(words))


def fit(groups, weights, *, name="clodtok", config=_DEFAULT_TRAIN_CONFIG, workers=8) -> VocabArtifact:
    """Fit one book. Groups map source names to ordered batches of complete training wires."""
    if name == "mingram-last":
        raise ValueError("derive mingram-last from the fitted mingram book with retie_mingram_last")
    names = tuple(weights)
    if config.docs_per_source <= 0:
        raise ValueError("docs_per_source must be positive")
    method = VOCAB_METHODS[name]
    raw, seed_size, sources, roles, controls, shared = _native().clodtok_fit(
        tuple(groups[k][:config.docs_per_source] for k in names), tuple(weights.values()), method, config.vocab_size,
        config.max_piece_len, config.overshoot, config.em_iters, config.floor, config.min_pair_freq,
        workers, config.max_bytes_per_source,
    )
    book = vocab(raw)
    source_fields = ("documents", "wire_bytes", "atoms", "ids", "weight")
    role_fields = ("wire_bytes", "atoms", "intervals", "ids", "compound_ids", "marked_compound_ids")
    stats = {
        "seed_vocab_size": seed_size,
        "sources": {k: dict(zip(source_fields, row, strict=True))
                    for k, row in zip(names, sources, strict=True)},
        "roles": {ROLE_NAMES[k]: dict(zip(role_fields, row, strict=True)) for k, row in roles.items()},
        "distinct_structural_compounds": controls,
        "also_used_in_values": shared,
    }
    return VocabArtifact(name, method, book.size, book.max_len, raw, stats)


def fit_joint(groups, weights, *, config=_DEFAULT_TRAIN_CONFIG, workers=8) -> dict[str, VocabArtifact]:
    """Use the same source draws and physical vocabulary budget for both rewrites."""
    books = {name: fit(groups, weights, name=name, config=config, workers=workers)
             for name in ("mingram", "clodtok")}
    plain = books["mingram"]
    books["mingram-last"] = plain._replace(
        name="mingram-last", method=1, ccv1_bytes=retie_mingram_last(plain.ccv1_bytes),
        stats={"retied_from": f"mingram-{config.vocab_size}.ccv"},
    )
    return books


def publish(books: dict[str, VocabArtifact], out_dir, *, config: VocabTrainConfig) -> None:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    summary = {"spelling": SPELLING, "config": config._asdict()}
    for name, book in books.items():
        path = directory / f"{name}-{config.vocab_size}.ccv"
        write_bytes_atomic(path, book.ccv1_bytes)
        summary[name] = {"method": book.method, "vocab_size": book.vocab_size,
                         "max_piece_len": book.max_piece_len, "stats": book.stats}
    write_json_atomic(directory / "vocab_training_summary.json", summary, indent=2)
