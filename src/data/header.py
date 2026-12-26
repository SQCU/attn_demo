"""Single public surface for CCA3 void-algebra tokenization and continuous models.

Byte and closure tokenization uses the Python standard library and the native
CCA3 core (`_enclosure`) alone. Continuous neural basis exports are loaded
lazily from `_basis_header` only when requested.
"""
from __future__ import annotations

import importlib
from typing import NamedTuple


class IdsWithScopes(NamedTuple):
    ids_u16: bytes
    scopes_u16: bytes


class EngramKeys(NamedTuple):
    serial_keys: bytes
    enclosure_keys: bytes
    mixed_keys: bytes
    buckets_24head: bytes


_BRIDGE_EXPORTS = (
    "FieldGeometry",
    "lower_field_to_cca2",
    "restore_field_from_cca2",
    "lower_product_refinement_to_cca2",
    "restore_product_refinement_from_cca2",
    "RefinementHierarchy",
    "dyadic_analyze_hierarchy",
    "dyadic_synthesize_hierarchy",
    "lower_chirplet_description_to_cca2",
    "restore_chirplet_description_from_cca2",
)

_ZTC_EXPORTS = (
    "RMS_MODE_CAUSAL_WINDOW",
    "causal_window_rms",
    "verify_blackwell_nesting",
    "verify_blackwell_nesting_rows",
    "apply_epsilon_ztc",
    "compute_critical_epsilon_rows",
    "document_row_l2_rms",
)

_PUBLIC_CCA = (
    "IdsWithScopes",
    "EngramKeys",
    "tokenize",
    "tokenize_stages",
    "tokenize_bitplanes",
    "encode_stream",
    "tokenize_spans",
    "detokenize",
    "detokenize_outer_bytes",
    "beam",
    "close_ancestors",
    "transducer",
    "stream_writer",
    "id_transducer",
    "engram_cursor",
    "vocab",
    "encode_ids",
    "encode_to_ids_with_scopes",
    "detokenize_ids",
    "engram_extract_keys",
    "land_mark",
    "land_unmark",
    *_BRIDGE_EXPORTS,
    *_ZTC_EXPORTS,
)


def _native():
    return importlib.import_module("_enclosure")


def tokenize(data, kind_tag=0x45545942, prior_bytes=None):
    """Encode raw bytes via CCA3 void-algebra 64-ary bit-vector pyramid (optional BIT_PRIOR_XOR)."""
    return _native().cca_tokenize_bytes(data, kind_tag, prior_bytes)


def tokenize_stages(kind_tag, meta, stages, nest_chain=False, *, progressive_bitplanes=False,
                    min_plane=0):
    """Encode sibling stages, optionally as independent progressive bit-plane enclosures."""
    return _native().cca_tokenize_stages(
        kind_tag, meta, stages, bool(nest_chain), bool(progressive_bitplanes),
        int(min_plane),
    )


def tokenize_bitplanes(kind_tag, meta, dense, min_plane=0):
    """Encode dense int64 coefficients into 1-byte-marked progressive CCA3 bit-planes."""
    return _native().cca_tokenize_bitplanes(kind_tag, meta, dense, int(min_plane))


def encode_stream(kind_tag, shared_meta, arrivals, progressive_bitplanes=False, min_plane=0, close_stream=True):
    """Encode a shared root, one enclosure per arrival, and one child per stage."""
    return _native().cca_encode_stream(
        kind_tag, shared_meta, arrivals, bool(progressive_bitplanes), int(min_plane), bool(close_stream)
    )


def tokenize_spans(data, spans, kind_tag=0x4E415053):
    """Encode byte spans [(lo, hi, parent, tag), ...] into a true nested CCA3 enclosure tree."""
    return _native().cca_tokenize_spans(data, spans, kind_tag)


def detokenize(wire):
    """Total POD pushdown transducer over all V* returning a flat preorder CCAForest."""
    return _native().cca_detokenize(wire)


def detokenize_outer_bytes(wire, limit=64 << 20):
    """Non-throwing total outer-byte recovery over all V* capped at `limit` bytes."""
    return _native().cca_detokenize_outer_bytes(wire, int(limit))


def close_ancestors(forest, keep_mask):
    """Close over enclosure ancestors and inherited bit-plane prerequisites."""
    return _native().cca_close_ancestors(forest, [int(bool(x)) for x in keep_mask])


def beam(forest, keep_mask):
    """Zero-edit Bricken beam: prune unkept subtrees by contiguous byte-slice deletion."""
    return _native().cca_beam(forest, [int(bool(x)) for x in keep_mask])


def transducer():
    """Incremental streaming CCA3 POD pushdown transducer."""
    return _native().CCATransducer()


def stream_writer(write_magic=True):
    """Incremental CCA3 Bricken-pervasion stream writer."""
    return _native().CCAStreamWriter(bool(write_magic))


def id_transducer(vocab):
    """Streaming uint16 ID transducer with pre-action scope hash and actor handoff."""
    return _native().CCAIDTransducer(vocab)


def engram_cursor():
    """Pre-action 12S / 8E / 4M SplitMix64 Engram key cursor."""
    return _native().CCAEngramCursor()


def vocab(ccv1_bytes):
    """Load a CCV1 dictionary (methods 0..4: Literal, PathPiece-L, MinGram, Land, Land47)."""
    table = _native().CCAVocab()
    table.load_ccv1(ccv1_bytes)
    return table


def encode_ids(forest, vocab):
    """Tile SPAN_VALUES segments of a canonical CCAForest into packed uint16 IDs."""
    return _native().cca_encode_ids(forest, vocab)


def encode_to_ids_with_scopes(wire, vocab) -> IdsWithScopes:
    """Encode CCA3 wire to packed (ids_u16, scopes_u16) with strictly pre-action scope hashes."""
    ids_u16, scopes_u16 = _native().cca_encode_to_ids_with_scopes(wire, vocab)
    return IdsWithScopes(ids_u16=ids_u16, scopes_u16=scopes_u16)


def detokenize_ids(ids, vocab):
    """Total detokenization of packed uint16 IDs through a CCAVocab into a CCAForest."""
    return _native().cca_detokenize_ids(ids, vocab)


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


def __getattr__(name):
    if name.startswith("_") and name != "__all__":
        raise AttributeError(name)
    if name in _BRIDGE_EXPORTS:
        from .cca import refinement_bridge as bridge
        val = getattr(bridge, name)
        globals()[name] = val
        return val
    if name in _ZTC_EXPORTS:
        from .cca import epsilon_ztc_pass as ztc
        val = getattr(ztc, name)
        globals()[name] = val
        return val
    from . import _basis_header as module
    if name == "__all__":
        return list(dict.fromkeys([*_PUBLIC_CCA, *module.__all__]))
    value = getattr(module, name)
    globals()[name] = value
    return value
