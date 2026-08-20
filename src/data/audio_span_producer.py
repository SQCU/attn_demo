"""Mono audio samples to audio span-frames under the causal grammar.

Implements the audio instance of `docs/causal-span-frame-grammar.md`:
one span-frame per root span of 2^k samples whose duration does not
exceed ``MAX_ROOT_SPAN_MICROSECONDS``, emitted in PTS order.  The 1-D
orthonormal Haar analysis is implemented locally (identity gauge only):
per split, low = (even + odd) * ORTHONORMAL_SCALE and high =
(even - odd) * ORTHONORMAL_SCALE, recursing on low, so analysis details
are FINEST first internally.  Serialization follows the shared contract:
``SpanFrame.support`` and ``.rows`` are ordered COARSEST scale first,
rows have shape [K, 1], and the approximation band is always fully
retained in ``.approximation`` with shape [cells, 1].

Retention uses one document-wide rms computed over all coefficients of
all emitted spans (approximation plus details; by Parseval this equals
the rms of the covered samples under the orthonormal convention).
Detail cells survive where the descendant-closed maximum magnitude up
the binary tree (pairwise amax pooling, finest to coarsest) exceeds
rms * epsilon.

Header conventions recorded here per the contract: modality is
``MODALITY_AUDIO``; ``HEADER_TABLE_CLASS`` is ``TABLE_AUDIO_DETAIL``,
describing the DATA ROWS (the approximation band's table class is
implied by modality); ``HEADER_TEMPORAL_SCALE`` is 0 (temporal
approximation / not applicable) and ``HEADER_TEMPORAL_ORDINAL`` is the
root-span index, ascending time; ``HEADER_EXTENT_0`` is the span sample
count, ``HEADER_EXTENT_1`` is 0 (single-channel content),
``HEADER_DEPTH`` is the Haar scale count, ``HEADER_RATE`` is the sample
rate.  PTS and duration are exact integer microseconds: span i starts at
pts_microseconds + floor(i * span_samples * 1e6 / sample_rate) and its
duration is the difference of consecutive exact starts, so no rounding
drift accumulates.  Canonical document order over the returned list is
already satisfied (single modality, ascending PTS).

Pilot limitation: a trailing partial root span (fewer samples than one
root span) is DROPPED, not padded or emitted.

Source side only; nothing here touches the model graph.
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

SpanFrame = span_frame_types.SpanFrame

# REFERENCE: SI conversion, microseconds per second.
MICROSECONDS_PER_SECOND = 1_000_000

# REFERENCE: binary Haar tree branching factor.
_BRANCH = 2


def _root_span_samples(sample_rate: int) -> int:
    """Largest power-of-two sample count not exceeding the root-span cap.

    Compares ``length * MICROSECONDS_PER_SECOND`` against
    ``MAX_ROOT_SPAN_MICROSECONDS * sample_rate`` in exact integers, so
    the FORCED contract cap is honored without float rounding.
    """

    length = 1  # FORCED: smallest admissible power-of-two span length.
    while length * _BRANCH * MICROSECONDS_PER_SECOND <= (
        span_frame_types.MAX_ROOT_SPAN_MICROSECONDS * sample_rate
    ):
        length *= _BRANCH
    return length


def haar1_analyze(
    span: torch.Tensor,
    levels: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Local 1-D orthonormal Haar analysis; details list FINEST first.

    Identity gauge only.  Each split takes even/odd sample pairs to
    low = (even + odd) * ORTHONORMAL_SCALE and high =
    (even - odd) * ORTHONORMAL_SCALE, recursing on low.
    """

    details: list[torch.Tensor] = []
    current = span
    for _ in range(levels):
        even = current[0::2]
        odd = current[1::2]
        details.append((even - odd) * span_frame_types.ORTHONORMAL_SCALE)
        current = (even + odd) * span_frame_types.ORTHONORMAL_SCALE
    return current, details


def _descendant_maxima_1d(details: list[torch.Tensor]) -> list[torch.Tensor]:
    """Descendant-closed max magnitude per cell, finest first.

    Pairwise amax pooling propagates each cell's maximum up the binary
    tree so every kept coarse cell dominates its retained descendants.
    """

    maxima: list[torch.Tensor] = []
    running: torch.Tensor | None = None
    for detail in details:
        magnitude = detail.abs()
        if running is not None:
            pooled = running.view(-1, _BRANCH).amax(dim=1)
            magnitude = torch.maximum(magnitude, pooled)
        running = magnitude
        maxima.append(magnitude)
    return maxima


def produce_audio_spans(
    samples: torch.Tensor,
    sample_rate: int,
    pts_microseconds: int,
    epsilon: float,
    scale_count: int,
) -> list[SpanFrame]:
    """Serialize mono samples as one audio SpanFrame per root span.

    ``samples`` is flattened and cast to float64 (FORCED: contract
    dtype).  A trailing partial root span is dropped in this pilot.  The
    retention threshold is one document-wide rms * epsilon over all
    coefficients of all emitted spans.
    """

    signal = samples.reshape(-1).to(torch.float64)
    span_samples = _root_span_samples(sample_rate)
    span_count = signal.shape[0] // span_samples

    analyses: list[tuple[torch.Tensor, list[torch.Tensor]]] = []
    coefficient_blocks: list[torch.Tensor] = []
    for index in range(span_count):
        span = signal[index * span_samples : (index + 1) * span_samples]
        approximation, details = haar1_analyze(span, scale_count)
        analyses.append((approximation, details))
        coefficient_blocks.append(approximation)
        coefficient_blocks.extend(details)

    rms = (
        torch.cat(coefficient_blocks).square().mean().sqrt().item()
        if coefficient_blocks
        else 0.0  # FORCED: unused; no spans means no thresholding.
    )
    threshold = rms * epsilon

    frames: list[SpanFrame] = []
    for index, (approximation, details) in enumerate(analyses):
        maxima = _descendant_maxima_1d(details)
        support_blocks: list[torch.Tensor] = []
        row_blocks: list[torch.Tensor] = []
        for detail, maximum in zip(reversed(details), reversed(maxima)):
            ordinals = (
                (maximum > threshold).nonzero(as_tuple=False).reshape(-1)
            )
            support_blocks.append(ordinals)
            row_blocks.append(detail[ordinals].reshape(-1, 1))
        rows = (
            torch.cat(row_blocks, dim=0)
            if row_blocks
            else torch.empty(0, 1, dtype=torch.float64)
        )
        span_start = pts_microseconds + (
            index * span_samples * MICROSECONDS_PER_SECOND
        ) // sample_rate
        span_end = pts_microseconds + (
            (index + 1) * span_samples * MICROSECONDS_PER_SECOND
        ) // sample_rate
        header = span_frame_types.make_header(
            span_frame_types.MODALITY_AUDIO,
            span_start,
            span_end - span_start,
            span_samples,
            0,  # FORCED: extent_1 unused, single-channel content.
            scale_count,
            sample_rate,
            0,  # FORCED: temporal approximation / not applicable.
            index,
            span_frame_types.TABLE_AUDIO_DETAIL,
        )
        frames.append(
            SpanFrame(
                header=header,
                support=tuple(support_blocks),
                rows=rows,
                approximation=approximation.reshape(-1, 1),
            )
        )
    return frames


def synthesize_audio_span(frame: SpanFrame) -> torch.Tensor:
    """Exact inverse of one audio span-frame back to samples.

    The analysis depth is read from the span header's depth word, which
    is authoritative; no caller-supplied depth participates.  Scatters
    the coarsest-first support/rows into dense per-scale detail arrays
    (unretained cells are zero), then applies the inverse Haar
    butterflies coarsest to finest: even = (low + high) *
    ORTHONORMAL_SCALE, odd = (low - high) * ORTHONORMAL_SCALE.
    """

    span_samples = int(frame.header[span_frame_types.HEADER_EXTENT_0].item())
    scale_count = int(frame.header[span_frame_types.HEADER_DEPTH].item())
    approximation_cells = span_samples >> scale_count
    current = frame.approximation.reshape(-1)
    cursor = 0
    for scale_index, ordinals in enumerate(frame.support):
        cells = approximation_cells << scale_index
        high = torch.zeros(cells, dtype=torch.float64)
        block = frame.rows[cursor : cursor + ordinals.shape[0]]
        cursor += ordinals.shape[0]
        high[ordinals] = block[:, 0]
        low = current
        merged = torch.empty(cells * _BRANCH, dtype=torch.float64)
        merged[0::2] = (low + high) * span_frame_types.ORTHONORMAL_SCALE
        merged[1::2] = (low - high) * span_frame_types.ORTHONORMAL_SCALE
        current = merged
    return current
