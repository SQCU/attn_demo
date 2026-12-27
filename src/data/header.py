"""Single public surface for ccctok, clodtok and continuous models.

ccctok owns the CCA3 wire. clodtok owns its vocabulary and ID stream.
Both use the same native extension (`_enclosure`). Continuous neural basis exports are loaded
lazily from `_basis_header` only when requested.
"""
from __future__ import annotations

from . import ccctok, clodtok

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

_CORPUS_EXPORTS = (
    "REPO_ROOT", "DEFAULT_CURRICULUM_PATH", "DEFAULT_VOCAB_DIR", "MODALITY_ORDER",
    "LiveCorpusLoader", "LiveDocument", "PackedBatch", "OctetRecord", "SampledDocument",
)

_BYTE_EXPORTS = (
    "tokenize", "tokenize_stages", "tokenize_bitplanes", "encode_stream",
    "tokenize_spans", "tokenize_gif_field", "read_field", "detokenize", "detokenize_into", "detokenize_outer_bytes", "beam",
    "close_ancestors", "transducer", "stream_writer",
)
_ID_EXPORTS = (
    "IdsWithScopes", "EngramKeys", "field_tapes", "id_transducer", "engram_cursor", "vocab",
    "tokenize_gif_ids", "action_window", "encode_ids", "encode_to_ids_with_scopes", "detokenize_ids", "detokenize_ids_into", "engram_extract_keys",
    "land_mark", "land_unmark",
)
_PUBLIC_CCA = (
    "ccctok", "clodtok", *_BYTE_EXPORTS, *_ID_EXPORTS, *_BRIDGE_EXPORTS,
    *_ZTC_EXPORTS, *_CORPUS_EXPORTS,
)


def __getattr__(name):
    if name.startswith("_") and name != "__all__":
        raise AttributeError(name)
    if name in _BYTE_EXPORTS:
        module = ccctok
    elif name in _ID_EXPORTS:
        module = clodtok
    elif name in _CORPUS_EXPORTS:
        from .cca import live_corpus_loader as module
    elif name in _BRIDGE_EXPORTS:
        from .cca import refinement_bridge as module
    elif name in _ZTC_EXPORTS:
        from .cca import epsilon_ztc_pass as module
    else:
        from . import _basis_header as module
    if name == "__all__":
        return list(dict.fromkeys([*_PUBLIC_CCA, *module.__all__]))
    value = getattr(module, name)
    globals()[name] = value
    return value
