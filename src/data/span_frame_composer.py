"""Canonical composition and packing of span-frames.

Pure functions over the span-frame contract types: composing documents in
canonical order, ragged-packing documents, verifying canonical order, and
rent-audit accounting.  No file I/O; nothing here touches the model graph.

Conventions followed (refining `docs/causal-span-frame-grammar.md`):

- ``SpanFrame.support`` and ``.rows`` are serialized COARSEST scale first.
  Analysis helpers return details FINEST first; ``sparse_rows_from_details``
  already reverses, so this module treats stored order as serialization
  order and never reorders scales.
- ``header[HEADER_TEMPORAL_SCALE]``: 0 = temporal approximation or not
  applicable; 1 = coarsest temporal detail scale; larger = finer.
  ``header[HEADER_TEMPORAL_ORDINAL]`` indexes cells within a temporal
  scale, ascending time.
- ``header[HEADER_TABLE_CLASS]`` describes the DATA ROWS.  The
  ``.approximation`` band's table class is implied by modality (spatial
  vs audio approximation).
- Canonical document order: sort span-frames by (pts_microseconds,
  modality, temporal_scale, temporal_ordinal), stable.
"""

import torch

import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _Path
def _shared(name):
    if name in _sys.modules:
        return _sys.modules[name]
    spec = _ilu.spec_from_file_location(name, _Path(__file__).resolve().parent / (name + '.py'))
    module = _ilu.module_from_spec(spec)
    _sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
span_frame_types = _shared('span_frame_types')

Document = span_frame_types.Document
SpanFrame = span_frame_types.SpanFrame
SpanPack = span_frame_types.SpanPack

HEADER_MODALITY = span_frame_types.HEADER_MODALITY
HEADER_PTS_MICROSECONDS = span_frame_types.HEADER_PTS_MICROSECONDS
HEADER_TEMPORAL_SCALE = span_frame_types.HEADER_TEMPORAL_SCALE
HEADER_TEMPORAL_ORDINAL = span_frame_types.HEADER_TEMPORAL_ORDINAL


def _canonical_key(span_frame: SpanFrame) -> tuple[int, int, int, int]:
    """Canonical sort key (pts, modality, temporal_scale, temporal_ordinal).

    Read straight from the frame's integer header words; the modality
    ordinal is a declared stable constant so identical content always
    serializes identically.
    """

    header = span_frame.header
    return (
        int(header[HEADER_PTS_MICROSECONDS]),
        int(header[HEADER_MODALITY]),
        int(header[HEADER_TEMPORAL_SCALE]),
        int(header[HEADER_TEMPORAL_ORDINAL]),
    )


def compose_document(span_frames: list) -> Document:
    """Stable-sort span-frames by the canonical key and return a Document.

    Python's ``sorted`` is stable, so span-frames sharing a full key keep
    their arrival order.
    """

    return Document(span_frames=tuple(sorted(span_frames, key=_canonical_key)))


def pack_documents(documents: list) -> SpanPack:
    """Ragged-concatenate documents into one SpanPack.

    ``document_offsets`` holds the start index of each document's first
    span-frame in the concatenated tuple, plus the final total, as an
    int64 tensor of length ``len(documents) + 1``.
    """

    span_frames: list[SpanFrame] = []
    offsets: list[int] = [0]  # FORCED: packs start at span-frame index zero.
    for document in documents:
        span_frames.extend(document.span_frames)
        offsets.append(len(span_frames))
    return SpanPack(
        span_frames=tuple(span_frames),
        document_offsets=torch.tensor(offsets, dtype=torch.int64),
    )


def verify_canonical(document: Document) -> dict:
    """Report canonical-order compliance for one document.

    Counts one violation per adjacent span-frame pair whose canonical key
    decreases, plus one per support ordinal tensor that is not sorted
    ascending.  Returns ``{"ordered": bool, "frames": int,
    "violations": int}``; ``ordered`` is true exactly when no violation
    was found.
    """

    violations = 0
    keys = [_canonical_key(span_frame) for span_frame in document.span_frames]
    for previous, current in zip(keys, keys[1:]):
        if current < previous:
            violations += 1
    for span_frame in document.span_frames:
        for ordinals in span_frame.support:
            if ordinals.numel() > 1 and bool((ordinals[1:] < ordinals[:-1]).any()):
                violations += 1
    return {
        "ordered": violations == 0,
        "frames": len(document.span_frames),
        "violations": violations,
    }


def accounting(document: Document) -> dict:
    """Rent audit: per-span-frame and total token-carrier counts.

    Per span-frame: ``header_words`` (header tensor length),
    ``support_ordinals`` (retained cell ordinals summed over scales),
    ``data_rows`` (retained coefficient bricks), and
    ``approximation_cells`` (always-retained approximation band cells;
    single-channel content, so element count equals cell count).  Returns
    ``{"span_frames": [per-frame dicts], "totals": summed dict}``.
    """

    per_span_frame: list[dict] = []
    totals = {
        "header_words": 0,
        "support_ordinals": 0,
        "data_rows": 0,
        "approximation_cells": 0,
    }
    for span_frame in document.span_frames:
        entry = {
            "header_words": int(span_frame.header.numel()),
            "support_ordinals": sum(
                int(ordinals.numel()) for ordinals in span_frame.support
            ),
            "data_rows": int(span_frame.rows.shape[0]),
            "approximation_cells": int(span_frame.approximation.numel()),
        }
        per_span_frame.append(entry)
        for key in totals:
            totals[key] += entry[key]
    return {"span_frames": per_span_frame, "totals": totals}
