"""Single public surface for CCA3 void-algebra tokenization and continuous models.

Byte and closure tokenization uses the Python standard library and the native
CCA3 core (`_enclosure`) alone. Continuous neural basis exports are loaded
lazily from `_basis_header` only when requested.
"""
from __future__ import annotations

from . import ccctok, clodtok
from .ccctok import (
    beam, close_ancestors, detokenize, detokenize_outer_bytes, encode_stream, stream_writer,
    tokenize, tokenize_bitplanes, tokenize_spans, tokenize_stages, transducer,
)
from .clodtok import (
    EngramKeys, IdsWithScopes, detokenize_ids, encode_ids, encode_to_ids_with_scopes,
    engram_cursor, engram_extract_keys, id_transducer, land_mark, land_unmark, vocab,
)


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
    "ccctok",
    "clodtok",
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
