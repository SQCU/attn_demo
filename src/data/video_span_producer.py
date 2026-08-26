"""Video span-frame producer: temporal binary Haar per frame block.

Turns a list of [H, W] float64 frames into video span-frames per
`docs/causal-span-frame-grammar.md`.  Frames are grouped into dyadic
temporal blocks holding the largest power-of-two frame count whose
duration fits inside ``MAX_ROOT_SPAN_MICROSECONDS`` (at 24 fps this is
8 frames; FORCED cap per the 500ms root-span directive); any trailing
partial block is dropped.  Each frame in a block is spatially analyzed
with ``span_frame_types.haar2_analyze``, then the identity-gauge
temporal orthonormal Haar runs coefficient-wise across the block:
every spatial band (the approximation and every detail subband at
every scale) is treated as a length-2^m time series per cell and
reduced by binary butterflies (``temporal_low = (a + b) *
ORTHONORMAL_SCALE``, ``temporal_high = (a - b) * ORTHONORMAL_SCALE``,
recursing on the lows).  Each block thus yields one
temporal-approximation coefficient document plus temporal-detail
documents at temporal scales 1 (coarsest) through m (finest) holding
1, 2, ..., 2^(m - 1) cells; every temporal cell becomes one
``SpanFrame``.

Conventions recorded from the shared contract:

- ``SpanFrame.support`` and ``.rows`` are serialized COARSEST scale
  first.  Analysis helpers return details FINEST first, and
  ``sparse_rows_from_details`` already performs the reversal.
- ``header[HEADER_TEMPORAL_SCALE]``: 0 means temporal approximation or
  not applicable; 1 is the coarsest temporal detail scale; larger is
  finer.  ``header[HEADER_TEMPORAL_ORDINAL]`` indexes cells within a
  temporal scale, ascending time.
- ``header[HEADER_TABLE_CLASS]`` describes the DATA ROWS.  The
  ``.approximation`` band's table class is implied by modality, so the
  temporal-approximation cell's data rows carry
  ``TABLE_SPATIAL_DETAIL`` and temporal-detail cells carry
  ``TABLE_TEMPORAL_DETAIL``.
- Every span-frame of one temporal block carries the BLOCK start in
  its PTS word (the grammar's presentation-time block); the cell's own
  start time is block PTS plus temporal_ordinal times the cell span,
  and the duration word remains the cell span.
- Canonical document order sorts span-frames by (pts_microseconds,
  modality, temporal_scale, temporal_ordinal), stable.
"""

import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _Path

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

# REFERENCE: SI microseconds per second.
_MICROSECONDS_PER_SECOND = 1_000_000
# FORCED: binary temporal Haar tree branching factor.
_TEMPORAL_BRANCH = 2
# REFERENCE: haar2_level emits the (lh, hl, hh) subband triple.
_SUBBANDS = 3
# FORCED: single-channel content in this build.
_CHANNELS = 1


def _frame_pts(pts_microseconds: int, fps: int, frame_index: int) -> int:
    """Presentation time of the frame ``frame_index`` past stream start.

    Exact rational frame times are floored to integer microseconds, so
    durations computed as PTS differences never drift.
    """

    return pts_microseconds + (frame_index * _MICROSECONDS_PER_SECOND) // fps


def _frames_per_block(fps: int) -> int:
    """Largest power-of-two frame count spanning at most one root span."""

    # FORCED: dyadic block sizes grow from a single frame.
    block = 1
    while (
        block * _TEMPORAL_BRANCH * _MICROSECONDS_PER_SECOND
        <= span_frame_types.MAX_ROOT_SPAN_MICROSECONDS * fps
    ):
        block *= _TEMPORAL_BRANCH
    return block


def _temporal_butterflies(
    stack: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Binary orthonormal Haar over dim 0, recursing on the lows.

    Returns the single temporal-approximation slice and the temporal
    highs per pass, FINEST temporal scale first; pass ``p`` (1-based)
    holds the cells of temporal scale ``m - p + 1``, ascending time.
    """

    highs: list[torch.Tensor] = []
    current = stack
    while current.shape[0] > 1:
        low = (current[0::2] + current[1::2]) * span_frame_types.ORTHONORMAL_SCALE
        high = (current[0::2] - current[1::2]) * span_frame_types.ORTHONORMAL_SCALE
        highs.append(high)
        current = low
    return current[0], highs


def _document_span_frame(
    approximation: torch.Tensor,
    details: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    header: torch.Tensor,
    epsilon: float,
    samples: int,
) -> 'span_frame_types.SpanFrame':
    """Sparsify one temporal cell's coefficient document into a frame."""

    energy = approximation.square().sum()
    for lh, hl, hh in details:
        energy = energy + lh.square().sum() + hl.square().sum() + hh.square().sum()
    # REFERENCE: Parseval document RMS, matching
    # sparse_haar_coefficients.sparse_parseval_rms's energy-per-sample law.
    rms = float(torch.sqrt(energy / float(samples)))
    maxima = span_frame_types.descendant_maxima_2d(details)
    masks = span_frame_types.keep_masks_2d(maxima, rms, epsilon)
    support, rows = span_frame_types.sparse_rows_from_details(details, masks)
    return span_frame_types.SpanFrame(
        header=header,
        support=support,
        rows=rows,
        approximation=approximation.reshape(-1, _CHANNELS),
    )


def _canonical_key(frame: 'span_frame_types.SpanFrame') -> tuple[int, int, int, int]:
    """Canonical document order key from the shared contract."""

    header = frame.header
    return (
        int(header[span_frame_types.HEADER_PTS_MICROSECONDS]),
        int(header[span_frame_types.HEADER_MODALITY]),
        int(header[span_frame_types.HEADER_TEMPORAL_SCALE]),
        int(header[span_frame_types.HEADER_TEMPORAL_ORDINAL]),
    )


def produce_video_spans(
    frames: list[torch.Tensor],
    fps: int,
    pts_microseconds: int,
    epsilon: float,
    levels: int,
) -> list['span_frame_types.SpanFrame']:
    """Produce canonical video span-frames from [H, W] float64 frames.

    Frames are grouped into dyadic temporal blocks sized by
    ``_frames_per_block``; a trailing partial block is dropped.  Each
    temporal cell of each block becomes one ``SpanFrame`` whose own
    Parseval RMS gates coefficient retention at ``epsilon``, and the
    result is sorted into canonical document order.
    """

    block_frames = _frames_per_block(fps)
    block_count = len(frames) // block_frames
    span_frames: list['span_frame_types.SpanFrame'] = []
    for block_index in range(block_count):
        base = block_index * block_frames
        analyses = [
            span_frame_types.haar2_analyze(frames[base + offset], levels)
            for offset in range(block_frames)
        ]
        height, width = frames[base].shape
        samples = height * width
        approx_stack = torch.stack(
            [approximation for approximation, _ in analyses],
            dim=0,
        )
        approx_low, approx_highs = _temporal_butterflies(approx_stack)
        detail_lows: list[tuple[torch.Tensor, ...]] = []
        detail_highs: list[list[list[torch.Tensor]]] = []
        for scale_index in range(levels):
            band_lows: list[torch.Tensor] = []
            band_highs: list[list[torch.Tensor]] = []
            for band_index in range(_SUBBANDS):
                stack = torch.stack(
                    [
                        analyses[offset][1][scale_index][band_index]
                        for offset in range(block_frames)
                    ],
                    dim=0,
                )
                low, highs = _temporal_butterflies(stack)
                band_lows.append(low)
                band_highs.append(highs)
            detail_lows.append(tuple(band_lows))
            detail_highs.append(band_highs)
        block_start = _frame_pts(pts_microseconds, fps, base)
        block_end = _frame_pts(pts_microseconds, fps, base + block_frames)
        header = span_frame_types.make_header(
            modality=span_frame_types.MODALITY_VIDEO,
            pts_microseconds=block_start,
            duration_microseconds=block_end - block_start,
            extent_0=height,
            extent_1=width,
            depth=levels,
            rate=fps,
            # FORCED: 0 marks the temporal approximation cell.
            temporal_scale=0,
            temporal_ordinal=0,
            table_class=span_frame_types.TABLE_SPATIAL_DETAIL,
        )
        span_frames.append(
            _document_span_frame(approx_low, detail_lows, header, epsilon, samples)
        )
        passes = len(approx_highs)
        for temporal_scale in range(1, passes + 1):
            highs_index = passes - temporal_scale
            cell_frames = block_frames >> (temporal_scale - 1)
            cells = approx_highs[highs_index].shape[0]
            for temporal_ordinal in range(cells):
                start_frame = base + temporal_ordinal * cell_frames
                cell_start = _frame_pts(pts_microseconds, fps, start_frame)
                cell_end = _frame_pts(
                    pts_microseconds,
                    fps,
                    start_frame + cell_frames,
                )
                cell_details = [
                    tuple(
                        detail_highs[scale_index][band_index][highs_index][temporal_ordinal]
                        for band_index in range(_SUBBANDS)
                    )
                    for scale_index in range(levels)
                ]
                cell_header = span_frame_types.make_header(
                    modality=span_frame_types.MODALITY_VIDEO,
                    pts_microseconds=block_start,
                    duration_microseconds=cell_end - cell_start,
                    extent_0=height,
                    extent_1=width,
                    depth=levels,
                    rate=fps,
                    temporal_scale=temporal_scale,
                    temporal_ordinal=temporal_ordinal,
                    table_class=span_frame_types.TABLE_TEMPORAL_DETAIL,
                )
                span_frames.append(
                    _document_span_frame(
                        approx_highs[highs_index][temporal_ordinal],
                        cell_details,
                        cell_header,
                        epsilon,
                        samples,
                    )
                )
    span_frames.sort(key=_canonical_key)
    return span_frames
