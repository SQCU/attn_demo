"""Terminal export: span-frame ``Document`` -> reconstructed signals.

This module is the per-modality terminal export inverse of the causal
span-frame grammar (`docs/causal-span-frame-grammar.md`, module 5 of the
required data-preparation set).  It is export side only; nothing here
touches the model graph.

Block-causal contract (FORCED: user directive of 2026-08-20): blocks are
processed strictly in ascending PTS order, and a later block is never
touched while an earlier block is being reconstructed.  Bidirectional
mixing exists only inside one export block, whose root span is bounded
by ``MAX_ROOT_SPAN_MICROSECONDS``, so worst-case export latency equals
one root span.

Conventions honored here, refining the shared contract:

- ``SpanFrame.support`` and ``.rows`` are serialized COARSEST scale
  first; ``span_frame_types.details_from_sparse_rows`` consumes exactly
  that order and returns dense detail grids FINEST first, which is the
  order ``haar2_synthesize`` consumes.
- ``header[HEADER_TEMPORAL_SCALE]``: 0 means temporal approximation or
  not applicable; 1 is the coarsest temporal detail scale; larger is
  finer.  ``header[HEADER_TEMPORAL_ORDINAL]`` indexes cells within a
  temporal scale, ascending time.
- ``header[HEADER_TABLE_CLASS]`` describes the DATA ROWS; the
  ``.approximation`` band's table class is implied by modality.
- Canonical document order is the stable sort by ``(pts_microseconds,
  modality, temporal_scale, temporal_ordinal)``; grouping below keys on
  ``(pts, modality)`` and iterates groups in that same lexicographic
  order.

Audio synthesis is delegated to the sibling module
``audio_span_producer`` via the shared loader; its
``synthesize_audio_span(span_frame)`` reads its depth from the span
header (the header is authoritative) and returns the
reconstructed sample tensor for one root span.

Times are integer microseconds; content is single-channel float64.
"""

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

import torch

# REFERENCE: a coefficient-domain frame document is the approximation
# plane plus dense detail planes (lh, hl, hh) ordered finest first.
CoefficientDocument = tuple[
    torch.Tensor,
    list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
]


def _coefficient_document(frame: span_frame_types.SpanFrame) -> CoefficientDocument:
    """Scatter one span-frame back to its dense coefficient document.

    ``support`` arrives coarsest scale first, exactly as
    ``details_from_sparse_rows`` expects; the returned details list is
    finest first.  The ``.approximation`` band is reshaped row-major to
    its dyadic grid.
    """

    header = frame.header
    extent_0 = int(header[span_frame_types.HEADER_EXTENT_0].item())
    extent_1 = int(header[span_frame_types.HEADER_EXTENT_1].item())
    depth = int(header[span_frame_types.HEADER_DEPTH].item())
    # REFERENCE: each Haar level halves each axis, so the approximation
    # grid is the extent shifted right by the analysis depth.
    approximation = frame.approximation.reshape(extent_0 >> depth, extent_1 >> depth)
    # REFERENCE: the finest detail grid is half the frame extent (shift
    # by 1), the first Haar split's output resolution.
    details = span_frame_types.details_from_sparse_rows(
        frame.support,
        frame.rows,
        extent_0 >> 1,
        extent_1 >> 1,
        depth,
    )
    return approximation, details


def _synthesize_image(frame: span_frame_types.SpanFrame) -> torch.Tensor:
    """Reconstruct one still-image span-frame to its [H, W] field."""

    approximation, details = _coefficient_document(frame)
    return span_frame_types.haar2_synthesize(approximation, details)


def _temporal_butterfly_inverse(
    low: CoefficientDocument,
    high: CoefficientDocument,
) -> tuple[CoefficientDocument, CoefficientDocument]:
    """Invert one orthonormal temporal butterfly on coefficient documents.

    ``(low + high) * ORTHONORMAL_SCALE`` and ``(low - high) *
    ORTHONORMAL_SCALE`` recover the earlier and later member of the pair,
    applied plane-wise across the approximation band and every detail
    plane.
    """

    scale = span_frame_types.ORTHONORMAL_SCALE
    low_approximation, low_details = low
    high_approximation, high_details = high
    first_approximation = (low_approximation + high_approximation) * scale
    second_approximation = (low_approximation - high_approximation) * scale
    first_details: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    second_details: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for low_planes, high_planes in zip(low_details, high_details):
        first_details.append(tuple(
            (low_plane + high_plane) * scale
            for low_plane, high_plane in zip(low_planes, high_planes)
        ))
        second_details.append(tuple(
            (low_plane - high_plane) * scale
            for low_plane, high_plane in zip(low_planes, high_planes)
        ))
    return (first_approximation, first_details), (second_approximation, second_details)


def _synthesize_video_block(
    frames: list[span_frame_types.SpanFrame],
) -> list[torch.Tensor]:
    """Reconstruct one temporal block of video cells to its [H, W] frames.

    Each temporal cell is scattered to its coefficient document (kept in
    the coefficient domain), the temporal butterflies are inverted coarse
    to fine, and each recovered per-frame document is spatially
    synthesized.  Cell pairing follows the header convention: at temporal
    scale ``s`` the detail cell of ordinal ``i`` pairs with the ``i``-th
    running low, ascending time.
    """

    documents: dict[tuple[int, int], CoefficientDocument] = {}
    for frame in frames:
        temporal_scale = int(frame.header[span_frame_types.HEADER_TEMPORAL_SCALE].item())
        temporal_ordinal = int(frame.header[span_frame_types.HEADER_TEMPORAL_ORDINAL].item())
        documents[(temporal_scale, temporal_ordinal)] = _coefficient_document(frame)
    # REFERENCE: temporal scale 0 is the temporal approximation cell;
    # scales 1 and up are detail scales, coarsest first.
    detail_scales = sorted({scale for scale, _ in documents if scale > 0})
    lows: list[CoefficientDocument] = [documents[(0, 0)]]
    for temporal_scale in detail_scales:
        next_lows: list[CoefficientDocument] = []
        for temporal_ordinal, low in enumerate(lows):
            high = documents[(temporal_scale, temporal_ordinal)]
            first, second = _temporal_butterfly_inverse(low, high)
            next_lows.append(first)
            next_lows.append(second)
        lows = next_lows
    return [
        span_frame_types.haar2_synthesize(approximation, details)
        for approximation, details in lows
    ]


def export_document(
    document: span_frame_types.Document,
) -> dict:
    """Reconstruct every signal of ``document``, block-causally.

    Span-frames are grouped by ``(modality, block start pts)`` and the
    groups are processed strictly in ascending PTS order; no later block
    is touched while an earlier block is being reconstructed.  Returns a
    dict with keys ``'images'`` (list of ``(pts, [H, W] tensor)``),
    ``'audio'`` (list of ``(pts, samples tensor)`` per root span, PTS
    order), and ``'video'`` (list of ``(pts, list of [H, W] frames)``
    per temporal block).
    """

    groups: dict[tuple[int, int], list[span_frame_types.SpanFrame]] = {}
    for frame in document.span_frames:
        pts_microseconds = int(frame.header[span_frame_types.HEADER_PTS_MICROSECONDS].item())
        modality = int(frame.header[span_frame_types.HEADER_MODALITY].item())
        groups.setdefault((pts_microseconds, modality), []).append(frame)
    images: list[tuple[int, torch.Tensor]] = []
    audio: list[tuple[int, torch.Tensor]] = []
    video: list[tuple[int, list[torch.Tensor]]] = []
    # Sorting on (pts, modality) walks blocks strictly in PTS order with
    # the declared modality ordinal as tiebreak, matching canonical
    # document order; each block is fully reconstructed before any later
    # block is touched (block-causal contract).
    for pts_microseconds, modality in sorted(groups):
        block = groups[(pts_microseconds, modality)]
        if modality == span_frame_types.MODALITY_IMAGE:
            for frame in block:
                images.append((pts_microseconds, _synthesize_image(frame)))
        elif modality == span_frame_types.MODALITY_AUDIO:
            audio_span_producer = _shared('audio_span_producer')
            for frame in block:
                audio.append((
                    pts_microseconds,
                    audio_span_producer.synthesize_audio_span(frame),
                ))
        else:
            video.append((pts_microseconds, _synthesize_video_block(block)))
    return {'images': images, 'audio': audio, 'video': video}
