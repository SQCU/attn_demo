"""Route a SpanPack's contents to embedding-table classes.

Pack assembly step 4 of `docs/causal-span-frame-grammar.md`: spans with
qualitatively different statistics get their own embedding tables, so
this module splits a pack into per-table-class concatenations plus index
maps that recover each span-frame's slice, and audits the word rent.

Conventions honored here (refining the shared contract):

- ``SpanFrame.support`` and ``.rows`` are serialized COARSEST scale
  first; analysis helpers return details FINEST first, and
  ``sparse_rows_from_details`` already reverses.  Routing preserves the
  serialized order verbatim.
- ``header[HEADER_TEMPORAL_SCALE]``: 0 means temporal approximation or
  not applicable; 1 is the coarsest temporal detail scale; larger is
  finer.  ``header[HEADER_TEMPORAL_ORDINAL]`` indexes cells within a
  temporal scale, ascending time.
- ``header[HEADER_TABLE_CLASS]`` describes the DATA ROWS of the frame.
  The ``.approximation`` band's table class is implied by modality:
  audio frames route it to TABLE_AUDIO_APPROXIMATION, spatial (image and
  video) frames to TABLE_SPATIAL_APPROXIMATION.
- Canonical document order sorts span-frames by (pts_microseconds,
  modality, temporal_scale, temporal_ordinal), stable; packs arrive in
  that order and routing keeps pack order inside every class.

Every data-row class map lists every frame whose header declares that
class, including zero-row hold frames (holds cost metadata only), so the
maps account for the whole pack.  Approximation maps list only frames
that own an approximation band (non-empty tensor), because ownership is
what places a frame in an approximation class.

Everything here is source or export side; nothing touches the model
graph.  Pure functions; float64 content rows, int64 headers and maps.
"""

import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _Path
from typing import NamedTuple

import torch


def _shared(name):
    if name in _sys.modules:
        return _sys.modules[name]
    spec = _ilu.spec_from_file_location(name, _Path(__file__).resolve().parent / (name + '.py'))
    module = _ilu.module_from_spec(spec)
    _sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


span_frame_types = _shared('span_frame_types')

# FORCED: (span_frame_index, start, count) triple per mapped frame.
FRAME_MAP_WIDTH = 3

# FORCED: Haar detail bricks stack (lh, hl, hh) per cell, matching
# span_frame_types.sparse_rows_from_details; temporal increments reuse
# the same brick over per-frame coefficient documents.
SPATIAL_DETAIL_BRICK_WIDTH = 3
TEMPORAL_DETAIL_BRICK_WIDTH = 3

# FORCED: single-channel pilot stalk width for audio rows.
AUDIO_DETAIL_BRICK_WIDTH = 1

# FORCED: SpanFrame.approximation is flattened row-major [cells, 1].
APPROXIMATION_BRICK_WIDTH = 1

# FORCED: canonical empty-row width per data-row table class.
ROW_CLASS_WIDTHS = {
    span_frame_types.TABLE_SPATIAL_DETAIL: SPATIAL_DETAIL_BRICK_WIDTH,
    span_frame_types.TABLE_TEMPORAL_DETAIL: TEMPORAL_DETAIL_BRICK_WIDTH,
    span_frame_types.TABLE_AUDIO_DETAIL: AUDIO_DETAIL_BRICK_WIDTH,
}

# FORCED: canonical empty-row width per approximation table class.
APPROXIMATION_CLASS_WIDTHS = {
    span_frame_types.TABLE_SPATIAL_APPROXIMATION: APPROXIMATION_BRICK_WIDTH,
    span_frame_types.TABLE_AUDIO_APPROXIMATION: APPROXIMATION_BRICK_WIDTH,
}

# FORCED: content table classes carrying a (rows, frame_map) pair, in
# ascending table-class order for stable routed-dict iteration.
CONTENT_TABLE_CLASSES = (
    span_frame_types.TABLE_SPATIAL_APPROXIMATION,
    span_frame_types.TABLE_SPATIAL_DETAIL,
    span_frame_types.TABLE_TEMPORAL_DETAIL,
    span_frame_types.TABLE_AUDIO_APPROXIMATION,
    span_frame_types.TABLE_AUDIO_DETAIL,
)


class RoutedTable(NamedTuple):
    """One table class's concatenated rows plus its per-frame index map.

    ``rows`` concatenates the class's blocks in pack order, shape
    [total, width] float64.  ``frame_map`` is int64 [frames_in_class,
    FRAME_MAP_WIDTH] of (span_frame_index, start, count); ``start`` and
    ``count`` slice ``rows`` for that span-frame.
    """

    rows: torch.Tensor
    frame_map: torch.Tensor


def _concatenated(entries: list, width: int) -> RoutedTable:
    """Fold (frame_index, block) entries into a RoutedTable.

    Zero-size blocks contribute a map triple with count 0 and no rows,
    so degenerate hold frames stay visible without shaping constraints
    on their placeholder tensors.
    """

    triples: list[list[int]] = []
    blocks: list[torch.Tensor] = []
    start = 0
    for frame_index, block in entries:
        count = int(block.shape[0]) if block.numel() else 0
        triples.append([frame_index, start, count])
        if count:
            blocks.append(block)
        start += count
    rows = (
        torch.cat(blocks, dim=0)
        if blocks
        else torch.empty(0, width, dtype=torch.float64)
    )
    frame_map = (
        torch.tensor(triples, dtype=torch.int64)
        if triples
        else torch.empty(0, FRAME_MAP_WIDTH, dtype=torch.int64)
    )
    return RoutedTable(rows=rows, frame_map=frame_map)


def route_tables(pack: span_frame_types.SpanPack) -> dict:
    """Split ``pack`` into per-table-class concatenations and maps.

    Returns a dict keyed by table class id: TABLE_METADATA maps to all
    header words concatenated as int64 [frames, HEADER_WORDS]; every
    other class maps to a RoutedTable.  Data rows route by
    header[HEADER_TABLE_CLASS]; approximation bands route by modality.
    Empty classes yield empty tensors of the canonical shapes.
    """

    frames = pack.span_frames
    headers = (
        torch.stack([frame.header for frame in frames], dim=0)
        if frames
        else torch.empty(0, span_frame_types.HEADER_WORDS, dtype=torch.int64)
    )
    entries: dict[int, list] = {table_class: [] for table_class in CONTENT_TABLE_CLASSES}
    for frame_index, frame in enumerate(frames):
        row_class = int(frame.header[span_frame_types.HEADER_TABLE_CLASS])
        entries[row_class].append((frame_index, frame.rows))
        if frame.approximation.numel():
            modality = int(frame.header[span_frame_types.HEADER_MODALITY])
            approximation_class = (
                span_frame_types.TABLE_AUDIO_APPROXIMATION
                if modality == span_frame_types.MODALITY_AUDIO
                else span_frame_types.TABLE_SPATIAL_APPROXIMATION
            )
            entries[approximation_class].append((frame_index, frame.approximation))
    widths = dict(ROW_CLASS_WIDTHS)
    widths.update(APPROXIMATION_CLASS_WIDTHS)
    routed: dict = {span_frame_types.TABLE_METADATA: headers}
    for table_class in CONTENT_TABLE_CLASSES:
        routed[table_class] = _concatenated(entries[table_class], widths[table_class])
    return routed


def table_accounting(routed: dict) -> dict:
    """Count words, rows, and cells per table class: the rent audit.

    Returns a dict keyed by table class id, each value a dict of
    ``words`` (scalar tokens transmitted), ``rows`` (table rows), and
    ``cells`` (coefficient cells; one per content row, none for
    metadata), plus a ``"totals"`` entry summing all classes.
    """

    headers = routed[span_frame_types.TABLE_METADATA]
    frame_count = int(headers.shape[0])
    accounting: dict = {
        span_frame_types.TABLE_METADATA: {
            'words': frame_count * span_frame_types.HEADER_WORDS,
            'rows': frame_count,
            # FORCED: headers carry no coefficient cells.
            'cells': 0,
        },
    }
    for table_class in CONTENT_TABLE_CLASSES:
        table = routed[table_class]
        row_count = int(table.rows.shape[0])
        width = int(table.rows.shape[1])
        accounting[table_class] = {
            'words': row_count * width,
            'rows': row_count,
            'cells': row_count,
        }
    accounting['totals'] = {
        'words': sum(entry['words'] for entry in accounting.values()),
        'rows': sum(entry['rows'] for entry in accounting.values()),
        'cells': sum(entry['cells'] for entry in accounting.values()),
    }
    return accounting
