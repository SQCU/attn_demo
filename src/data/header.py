"""Single public surface for CCA1 byte/closure tokenization and continuous models.

Byte and closure tokenization uses the Python standard library and the native
CCA1 core (`_enclosure`) alone. Continuous neural basis exports are loaded
lazily from `_basis_header` only when requested.
"""
from __future__ import annotations

import importlib

_PUBLIC_CCA = (
    "tokenize",
    "tokenize_stages",
    "tokenize_spans",
    "detokenize",
    "transducer",
    "vocab",
    "encode_ids",
    "detokenize_ids",
)


def _native():
    return importlib.import_module("_enclosure")


def tokenize(data, kind_tag=0x45545942):
    """Encode raw bytes via the CCA1 64-ary bit-vector pyramid algebra."""
    return _native().cca_tokenize_bytes(data, kind_tag)


def tokenize_stages(kind_tag, meta, stages):
    """Encode causal int64 stages via the CCA1 bit-vector pyramid and zigzag packing."""
    return _native().cca_tokenize_stages(kind_tag, meta, stages)


def tokenize_spans(data, spans, kind_tag=0x4E415053):
    """Encode byte spans [(lo, hi, parent, tag), ...] into a CCA1 publication."""
    return _native().cca_tokenize_spans(data, spans, kind_tag)


def detokenize(wire):
    """Total POD pushdown transducer over all V* returning a flat preorder CCAForest."""
    return _native().cca_detokenize(wire)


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
    from . import _basis_header as module
    if name == "__all__":
        return list(dict.fromkeys([*_PUBLIC_CCA, *module.__all__]))
    value = getattr(module, name)
    globals()[name] = value
    return value
