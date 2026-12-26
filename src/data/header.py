"""Single public surface for CCA2 byte/closure tokenization and continuous models.

Byte and closure tokenization uses the Python standard library and the native
CCA2 core (`_enclosure`) alone. Continuous neural basis exports are loaded
lazily from `_basis_header` only when requested.
"""
from __future__ import annotations

import importlib

_PUBLIC_CCA = (
    "tokenize",
    "tokenize_stages",
    "tokenize_bitplanes",
    "encode_stream",
    "tokenize_spans",
    "detokenize",
    "beam",
    "beam_sites",
    "close_ancestors",
    "transducer",
    "vocab",
    "encode_ids",
    "detokenize_ids",
    "FieldGeometry",
    "lower_field_to_cca2",
    "restore_field_from_cca2",
    "lower_product_refinement_to_cca2",
    "restore_product_refinement_from_cca2",
    "apply_epsilon_ztc",
    "compute_critical_epsilon_rows",
    "document_row_l2_rms",
)


def _native():
    return importlib.import_module("_enclosure")


def tokenize(data, kind_tag=0x45545942):
    """Encode raw bytes via the CCA2 64-ary bit-vector pyramid algebra."""
    return _native().cca_tokenize_bytes(data, kind_tag)


def tokenize_stages(kind_tag, meta, stages):
    """Encode causal int64 stages via the CCA2 bit-vector pyramid and zigzag packing."""
    return _native().cca_tokenize_stages(kind_tag, meta, stages)


def tokenize_bitplanes(kind_tag, meta, dense, stride=0, min_plane=0):
    """Encode dense int64 coefficients into in-wire MSB-first progressive CCA2 bit-planes."""
    return _native().cca_tokenize_bitplanes(kind_tag, meta, dense, int(stride), int(min_plane))


def encode_stream(releases, progressive_bitplanes=False, min_plane=0, close_stream=True):
    """Encode multi-release streaming CCA2 wire with 2-byte 0x01 0x00 header inheritance."""
    return _native().cca_encode_stream(releases, bool(progressive_bitplanes), int(min_plane), bool(close_stream))


def tokenize_spans(data, spans, kind_tag=0x4E415053):
    """Encode byte spans [(lo, hi, parent, tag), ...] into a CCA2 publication."""
    return _native().cca_tokenize_spans(data, spans, kind_tag)


def detokenize(wire):
    """Total POD pushdown transducer over all V* returning a flat preorder CCAForest."""
    return _native().cca_detokenize(wire)


def close_ancestors(forest, keep_mask, record_idx=0):
    """Compute downward ancestor closure C = down(keep_mask) over a record's stage DAG."""
    return _native().cca_close_ancestors(forest, record_idx, [int(bool(x)) for x in keep_mask])


def beam(forest, keep_mask, drop_pruned=True, ext_shift_r=64, record_idx=0):
    """Bricken beam: zero-tree-prune unrequested subtrees directly on a CCA1 Forest."""
    return _native().cca_beam_stages(
        forest, [int(bool(x)) for x in keep_mask], bool(drop_pruned), int(ext_shift_r), int(record_idx)
    )


def beam_sites(forest, stage_modes, keep_sites, ext_shift_r=64, record_idx=0):
    """Coordinate-level Bricken beam with exact ROI retention and exterior deadzone shift r."""
    return _native().cca_beam_sites(
        forest, [int(m) for m in stage_modes], keep_sites, int(ext_shift_r), int(record_idx)
    )


def transducer():
    """Incremental streaming CCA1 POD pushdown transducer."""
    return _native().CCATransducer()


def vocab(ccv1_bytes):
    """Load a CCV1 dictionary for band-limited tropical (min, +) tiling."""
    table = _native().CCAVocab()
    table.load_ccv1(ccv1_bytes)
    return table


def encode_ids(forest, vocab):
    """Tile SPAN_VALUES segments of a canonical CCAForest into packed uint16 IDs."""
    return _native().cca_encode_ids(forest, vocab)


def detokenize_ids(ids, vocab):
    """Total detokenization of packed uint16 IDs through a CCAVocab into a CCAForest."""
    return _native().cca_detokenize_ids(ids, vocab)


def __getattr__(name):
    if name.startswith("_") and name != "__all__":
        raise AttributeError(name)
    if name in (
        "FieldGeometry", "lower_field_to_cca2", "restore_field_from_cca2",
        "lower_product_refinement_to_cca2", "restore_product_refinement_from_cca2",
    ):
        from .cca import refinement_bridge as bridge
        val = getattr(bridge, name)
        globals()[name] = val
        return val
    if name in ("apply_epsilon_ztc", "compute_critical_epsilon_rows", "document_row_l2_rms"):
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
