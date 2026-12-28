"""ccctok — causal closure collapsing tokenizer. The CCA3 wire is independent of the dictionary."""
from __future__ import annotations

import importlib

SPAN_VALUES_KIND = 6
ROLE_NAMES = {3: "header", 4: "metadata", 5: "support", SPAN_VALUES_KIND: "values", 7: "close"}
_UINT64_MASK = (1 << 64) - 1


def encode_varint(value: int) -> bytes:
    """Encode one unsigned int64 as canonical LEB128 varint bytes."""

    remaining = int(value)
    if remaining < 0 or remaining > _UINT64_MASK:
        raise ValueError(f"varint value out of uint64 range: {value}")
    out = bytearray()
    while True:
        byte = remaining & 0x7F
        remaining >>= 7
        if remaining:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def read_varint(stream, *, max_val: int = _UINT64_MASK) -> int:
    """Decode one canonical unsigned LEB128 varint from a binary stream."""

    value = 0
    shift = 0
    while True:
        raw = stream.read(1)
        if not raw:
            raise EOFError("truncated varint")
        byte = raw[0]
        if shift > 63 or (shift == 63 and byte > 1):
            raise ValueError("varint exceeds uint64 range")
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            if shift > 0 and byte == 0:
                raise ValueError("non-canonical overlong varint")
            if value > max_val:
                raise ValueError(f"varint {value} exceeds maximum {max_val}")
            return value
        shift += 7


def zigzag_decode(value: int) -> int:
    """Decode one standard unsigned zigzag value to signed int."""

    u = int(value)
    return (u >> 1) ^ -(u & 1)


def _native():
    return importlib.import_module("_enclosure")


def tokenize(data, kind_tag=0x45545942, prior_bytes=None):
    """Encode raw bytes via CCA3 void-algebra 64-ary bit-vector pyramid (optional BIT_PRIOR_XOR)."""
    return _native().cca_tokenize_bytes(data, kind_tag, prior_bytes)


def tokenize_stages(kind_tag, meta, stages, nest_chain=False, *, progressive_bitplanes=False,
                    min_plane=0, release_fraction=None):
    """Encode sibling stages and optionally report a cut between complete sibling enclosures."""
    return _native().cca_tokenize_stages(
        kind_tag, meta, stages, bool(nest_chain), bool(progressive_bitplanes),
        int(min_plane), release_fraction,
    )


def tokenize_bitplanes(kind_tag, meta, dense, min_plane=0):
    """Encode dense int64 coefficients into 1-byte-marked progressive CCA3 bit-planes."""
    return _native().cca_tokenize_bitplanes(kind_tag, meta, dense, int(min_plane))


def encode_stream(kind_tag, shared_meta, arrivals, progressive_bitplanes=False, min_plane=0, close_stream=True):
    """Encode a shared root, one enclosure per arrival, and one child per stage."""
    return _native().cca_encode_stream(
        kind_tag, shared_meta, arrivals, bool(progressive_bitplanes), int(min_plane), bool(close_stream)
    )


def tokenize_spans(data, spans, kind_tag=0x4E415053, *, retain_tags=False):
    """Encode preorder spans (lo, hi, parent, tag), using 0xffffffff for a root.
    retain_tags keeps the parser's four-byte roles in the inherited environment.
    """
    return _native().cca_tokenize_spans(data, spans, kind_tag, retain_tags)


def tokenize_gif_field(data, *, cuts=False):
    """Parse the displayed field and clock into sparse CCA3 bytes.

    With cuts, also return (stage, end_byte) pairs for complete joint layers.
    The original GIF transport remains a separate, byte-exact tokenize_spans observation.
    """
    return _native().cca_tokenize_gif_field(data, cuts)


def read_field(wire, *, through=(1 << 64) - 1, key_only=False):
    """Read committed HC01 layers from bytes or a decoded forest. displays() yields BGRA8."""
    return _native().cca_read_field(wire, int(through), bool(key_only))


def detokenize(wire):
    """Total POD pushdown transducer over all V* returning a flat preorder CCAForest."""
    return _native().cca_detokenize(wire)


def detokenize_into(wire, target):
    """Restore a complete byte tree to a writable byte buffer of exactly the source size.

    Return True on exact restoration. Discard the buffer contents on False.
    Use detokenize for arbitrary prefixes and read_field for HC01 observations.
    """
    return _native().cca_detokenize_into(wire, target)


def detokenize_outer_bytes(wire, limit=64 << 20):
    """Non-throwing total outer-byte recovery over all V* capped at `limit` bytes."""
    return _native().cca_detokenize_outer_bytes(wire, int(limit))


def close_ancestors(forest, keep_mask):
    """Close over enclosure ancestors and inherited bit-plane prerequisites."""
    return _native().cca_close_ancestors(forest, list(map(bool, keep_mask)))


def beam(forest, keep_mask):
    """Zero-edit Bricken beam: prune unkept subtrees by contiguous byte-slice deletion."""
    return _native().cca_beam(forest, list(map(bool, keep_mask)))


def transducer():
    """Incremental streaming CCA3 POD pushdown transducer."""
    return _native().CCATransducer()


def stream_writer(write_magic=True):
    """Incremental CCA3 Bricken-pervasion stream writer."""
    return _native().CCAStreamWriter(bool(write_magic))
