"""Pure algebra and query compilation for the H3 anime reference campaign.

Media decoding, durable storage, and API transport live at the tool boundary.
This module owns only the accelerator-resident temporal statistic, the declared
hierarchical sampling measure, and the balanced one-pass query addresses.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from typing import Any, Mapping, NamedTuple, Sequence

import torch
import torch.nn.functional as functional


class CandidateWindowGrid(NamedTuple):
    start_frames: torch.Tensor
    middle_frames: torch.Tensor
    end_frames: torch.Tensor
    frame_offsets: torch.Tensor
    analysis_fps: float
    window_frame_count: int
    stride_frame_count: int


class TemporalWindowMetrics(NamedTuple):
    score: torch.Tensor
    covariance_trace: torch.Tensor
    leading_mass: torch.Tensor
    effective_rank: torch.Tensor
    lag_correlation: torch.Tensor
    maximum_step_ratio: torch.Tensor


class ReferenceMeasure(NamedTuple):
    collection_id: str
    media_id: str
    source_path: str
    relative_path: str
    duration_seconds: float
    source_fps: float
    source_width: int
    source_height: int
    source_bytes: int
    grid: CandidateWindowGrid
    metrics: TemporalWindowMetrics


class BalancedSpanSchedule(NamedTuple):
    span_id: str
    collection_id: str
    media_id: str
    source_path: str
    relative_path: str
    source_duration_seconds: float
    source_fps: float
    source_width: int
    source_height: int
    source_bytes: int
    candidate_index: int
    start_frame: int
    middle_frame: int
    end_frame: int
    start_seconds: float
    middle_seconds: float
    end_seconds: float
    stratum_ordinal: int
    stratum_candidate_begin: int
    stratum_candidate_end: int
    eligible_count: int
    conditional_inclusion_probability: float
    covariance_score: float
    covariance_trace: float
    leading_mass: float
    effective_rank: float
    lag_correlation: float
    maximum_step_ratio: float


class SemanticDirective(NamedTuple):
    directive_id: str
    semantic_relation: str
    instruction: str


class QueryAxes(NamedTuple):
    presentations: tuple[str, ...]
    block_sentence_counts: tuple[int, ...]
    directives: tuple[SemanticDirective, ...]
    output_formats: tuple[str, ...]


class QueryRequest(NamedTuple):
    query_id: str
    span_id: str
    collection_id: str
    media_id: str
    presentation_id: str
    directive_id: str
    semantic_relation: str
    length_pair_ordinal: int
    descriptive_sentence_count: int
    requesting_sentence_count: int
    output_format: str
    sampling_seed: int
    system_prompt: str
    user_prompt: str
    prompt_sha256: str
    anchor_paths: tuple[str, ...]
    anchor_sha256: tuple[str, ...]
    source_path: str
    start_seconds: float
    middle_seconds: float
    end_seconds: float


_QUERY_SYSTEM = (
    "You are writing one multimodal query for a video synthesis model. Study "
    "the supplied images together as ordered temporal evidence. Decide what "
    "the sequence means, then decide what video should be synthesized in the "
    "requested semantic relationship to that meaning. You may use as much "
    "private autoregressive deliberation as is useful before committing to the "
    "answer. The final payload has exactly two contiguous blocks: descriptive "
    "first and requesting second. Each block is a list of complete sentence "
    "strings in the requested transport format."
)


_OUTPUT_FORMAT_INSTRUCTIONS = {
    "yaml": (
        "Emit one valid YAML mapping with exactly two keys in this order: "
        "descriptive, then requesting. Each value is a YAML sequence of "
        "double-quoted sentence strings. Do not use a document preamble, tags, "
        "comments, or a Markdown code fence. Repeat each list-item line to the "
        "requested count, using this literal envelope:\n"
        'descriptive:\n  - "<complete sentence>"\n'
        'requesting:\n  - "<complete sentence>"'
    ),
    "xml": (
        "Emit one valid XML <response> element containing exactly one "
        "<descriptive> element followed by exactly one <requesting> element. "
        "Each block contains only <sentence> elements, one complete sentence "
        "per element. Escape XML text and emit no declaration, attributes, "
        "comments, or Markdown code fence. Repeat the sentence element to the "
        "requested count, using this literal envelope:\n"
        "<response>\n<descriptive>\n<sentence>complete sentence</sentence>\n"
        "</descriptive>\n<requesting>\n<sentence>complete sentence</sentence>\n"
        "</requesting>\n</response>"
    ),
    "markdown": (
        "Emit Markdown with exactly the heading ## Descriptive, its unordered "
        "list of sentence strings, then the heading ## Requesting and its "
        "unordered list of sentence strings. Every list item begins with '- ' "
        "and contains one complete sentence. Emit no other headings, prose, "
        "metadata, or code fence. Repeat each list-item line to the requested "
        "count, using this literal envelope:\n"
        "## Descriptive\n- <complete sentence>\n"
        "## Requesting\n- <complete sentence>"
    ),
    "json": (
        "Emit one valid JSON object with exactly two keys in this order: "
        '"descriptive", then "requesting". Each value is an array of JSON '
        "strings with one complete sentence per element. Emit no Markdown code "
        "fence or surrounding commentary. Repeat the array element to the "
        "requested count, using this literal envelope:\n"
        '{"descriptive":["<complete sentence>"],'
        '"requesting":["<complete sentence>"]}'
    ),
    "tagged_text": (
        "Emit exactly [DESCRIPTIVE] on its own line, then one '- ' list item "
        "per descriptive sentence, then [/DESCRIPTIVE] on its own line, then "
        "[REQUESTING] on its own line, one '- ' list item per requesting "
        "sentence, and [/REQUESTING] on its own line. Repeat each list-item "
        "line to the requested count and emit nothing else, using this literal "
        "envelope:\n[DESCRIPTIVE]\n- <complete sentence>\n[/DESCRIPTIVE]\n"
        "[REQUESTING]\n- <complete sentence>\n[/REQUESTING]"
    ),
}


def _digest(*parts: object, size: int = 16) -> str:
    payload = "\0".join(str(part) for part in parts).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=size).hexdigest()


def _seed(campaign_seed: int, *parts: object) -> int:
    return int(_digest(campaign_seed, *parts, size=8), 16) & 0x7FFF_FFFF_FFFF_FFFF


def _balanced_counts(
    total: int,
    identifiers: Sequence[str],
    campaign_seed: int,
    namespace: str,
) -> dict[str, int]:
    quotient, remainder = divmod(total, len(identifiers))
    remainder_order = tuple(
        sorted(
            identifiers,
            key=lambda value: _digest(
                campaign_seed, namespace, value, size=8
            ),
        )
    )
    promoted = frozenset(remainder_order[:remainder])
    return {
        identifier: quotient + int(identifier in promoted)
        for identifier in identifiers
    }


def construct_candidate_window_grid(
    frame_count: int,
    analysis_fps: float,
    window_seconds: float,
    stride_seconds: float,
    device: torch.device | str,
) -> CandidateWindowGrid:
    """Construct exact inclusive start/middle/end coordinates on one device."""

    window_intervals = int(round(window_seconds * analysis_fps))
    stride_frames = int(round(stride_seconds * analysis_fps))
    start = torch.arange(
        0,
        frame_count - window_intervals,
        stride_frames,
        dtype=torch.int64,
        device=device,
    )
    offsets = torch.arange(
        window_intervals + 1, dtype=torch.int64, device=device
    )
    return CandidateWindowGrid(
        start_frames=start,
        middle_frames=start + window_intervals // 2,
        end_frames=start + window_intervals,
        frame_offsets=offsets,
        analysis_fps=analysis_fps,
        window_frame_count=window_intervals + 1,
        stride_frame_count=stride_frames,
    )


def _visual_features(rgb_frames: torch.Tensor) -> torch.Tensor:
    normalized = rgb_frames.permute(0, 3, 1, 2).to(torch.float32) / 255.0
    feature_rows = 8
    feature_columns = 8
    padded = functional.pad(
        normalized,
        (
            0,
            (-normalized.shape[-1]) % feature_columns,
            0,
            (-normalized.shape[-2]) % feature_rows,
        ),
        mode="replicate",
    )
    pooled = functional.adaptive_avg_pool2d(
        padded, (feature_rows, feature_columns)
    )
    horizontal = pooled[:, :, :, 1:] - pooled[:, :, :, :-1]
    vertical = pooled[:, :, 1:, :] - pooled[:, :, :-1, :]
    color_mean = normalized.mean(dim=(2, 3))
    color_spread = normalized.std(dim=(2, 3), correction=0)
    edge_energy = torch.cat(
        (
            horizontal.square().mean(dim=(2, 3)),
            vertical.square().mean(dim=(2, 3)),
        ),
        dim=1,
    )
    return torch.cat(
        (
            pooled.flatten(1),
            color_mean,
            color_spread,
            edge_energy,
        ),
        dim=1,
    )


def _power_step(gram: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    product = torch.matmul(gram, vector.unsqueeze(-1)).squeeze(-1)
    return product / product.norm(dim=1, keepdim=True).clamp_min(1.0e-12)


def _metric_batch(
    features: torch.Tensor,
    starts: torch.Tensor,
    offsets: torch.Tensor,
) -> TemporalWindowMetrics:
    indices = starts[:, None] + offsets[None, :]
    windows = features.index_select(0, indices.flatten()).reshape(
        starts.shape[0], offsets.shape[0], features.shape[1]
    )
    centered = windows - windows.mean(dim=1, keepdim=True)
    gram = torch.matmul(centered, centered.transpose(1, 2)) / features.shape[1]
    trace = gram.diagonal(dim1=1, dim2=2).sum(dim=1).clamp_min(1.0e-12)
    initial = torch.full(
        (gram.shape[0], gram.shape[1]),
        1.0 / math.sqrt(gram.shape[1]),
        dtype=gram.dtype,
        device=gram.device,
    )
    vector = _power_step(gram, initial)
    vector = _power_step(gram, vector)
    vector = _power_step(gram, vector)
    vector = _power_step(gram, vector)
    leading = torch.einsum("bi,bij,bj->b", vector, gram, vector)
    leading_mass = (leading / trace).clamp(0.0, 1.0)
    effective_rank = trace.square() / gram.square().sum(dim=(1, 2)).clamp_min(
        1.0e-12
    )
    left = centered[:, :-1]
    right = centered[:, 1:]
    lag_numerator = (left * right).sum(dim=(1, 2))
    lag_denominator = (
        left.square().sum(dim=(1, 2))
        * right.square().sum(dim=(1, 2))
    ).sqrt().clamp_min(1.0e-12)
    lag = (lag_numerator / lag_denominator).clamp(-1.0, 1.0)
    step_energy = (windows[:, 1:] - windows[:, :-1]).square().mean(dim=2)
    maximum_step_ratio = step_energy.max(dim=1).values / step_energy.mean(
        dim=1
    ).clamp_min(1.0e-12)
    continuity = ((lag + 1.0) * 0.5).clamp_min(1.0e-4)
    score = (
        trace
        * (0.5 + leading_mass)
        * continuity
        / (1.0 + maximum_step_ratio)
    )
    return TemporalWindowMetrics(
        score=score,
        covariance_trace=trace,
        leading_mass=leading_mass,
        effective_rank=effective_rank,
        lag_correlation=lag,
        maximum_step_ratio=maximum_step_ratio,
    )


def _concatenate_metrics(
    parts: Sequence[TemporalWindowMetrics],
) -> TemporalWindowMetrics:
    return TemporalWindowMetrics(
        *(
            torch.cat(tuple(getattr(part, field) for part in parts), dim=0)
            for field in TemporalWindowMetrics._fields
        )
    )


def temporal_window_metrics(
    rgb_frames: torch.Tensor,
    grid: CandidateWindowGrid,
    batch_size: int,
) -> TemporalWindowMetrics:
    """Measure every candidate with accelerator-only tensor operations."""

    features = _visual_features(rgb_frames)
    batch_bounds = tuple(
        (begin, min(begin + batch_size, grid.start_frames.shape[0]))
        for begin in range(0, grid.start_frames.shape[0], batch_size)
    )
    parts = tuple(
        _metric_batch(
            features,
            grid.start_frames[begin:end],
            grid.frame_offsets,
        )
        for begin, end in batch_bounds
    )
    return _concatenate_metrics(parts)


def construct_reference_measure(
    collection_id: str,
    media_id: str,
    source_path: str,
    relative_path: str,
    duration_seconds: float,
    source_fps: float,
    source_width: int,
    source_height: int,
    source_bytes: int,
    grid: CandidateWindowGrid,
    metrics: TemporalWindowMetrics,
) -> ReferenceMeasure:
    return ReferenceMeasure(
        collection_id,
        media_id,
        source_path,
        relative_path,
        duration_seconds,
        source_fps,
        source_width,
        source_height,
        source_bytes,
        grid,
        metrics,
    )


def _span_from_candidate(
    measure: ReferenceMeasure,
    candidate_index: int,
    stratum_ordinal: int,
    stratum_begin: int,
    stratum_end: int,
    eligible_count: int,
    campaign_seed: int,
) -> BalancedSpanSchedule:
    grid = measure.grid
    metrics = measure.metrics
    start = int(grid.start_frames[candidate_index].item())
    middle = int(grid.middle_frames[candidate_index].item())
    end = int(grid.end_frames[candidate_index].item())
    span_id = "h3span-" + _digest(
        campaign_seed,
        measure.collection_id,
        measure.media_id,
        stratum_ordinal,
        candidate_index,
        size=12,
    )
    return BalancedSpanSchedule(
        span_id=span_id,
        collection_id=measure.collection_id,
        media_id=measure.media_id,
        source_path=measure.source_path,
        relative_path=measure.relative_path,
        source_duration_seconds=measure.duration_seconds,
        source_fps=measure.source_fps,
        source_width=measure.source_width,
        source_height=measure.source_height,
        source_bytes=measure.source_bytes,
        candidate_index=candidate_index,
        start_frame=start,
        middle_frame=middle,
        end_frame=end,
        start_seconds=start / grid.analysis_fps,
        middle_seconds=middle / grid.analysis_fps,
        end_seconds=end / grid.analysis_fps,
        stratum_ordinal=stratum_ordinal,
        stratum_candidate_begin=stratum_begin,
        stratum_candidate_end=stratum_end,
        eligible_count=eligible_count,
        conditional_inclusion_probability=1.0 / eligible_count,
        covariance_score=float(metrics.score[candidate_index].item()),
        covariance_trace=float(
            metrics.covariance_trace[candidate_index].item()
        ),
        leading_mass=float(metrics.leading_mass[candidate_index].item()),
        effective_rank=float(metrics.effective_rank[candidate_index].item()),
        lag_correlation=float(
            metrics.lag_correlation[candidate_index].item()
        ),
        maximum_step_ratio=float(
            metrics.maximum_step_ratio[candidate_index].item()
        ),
    )


def _schedule_measure(
    measure: ReferenceMeasure,
    draw_count: int,
    eligible_quantile: float,
    campaign_seed: int,
) -> tuple[BalancedSpanSchedule, ...]:
    candidate_count = int(measure.grid.start_frames.shape[0])
    boundaries = tuple(
        (ordinal * candidate_count) // draw_count
        for ordinal in range(draw_count + 1)
    )
    schedules: list[BalancedSpanSchedule] = []
    for ordinal, (begin, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        stratum_scores = measure.metrics.score[begin:end]
        eligible_count = max(
            1, int(math.ceil((1.0 - eligible_quantile) * (end - begin)))
        )
        eligible = torch.topk(
            stratum_scores, k=eligible_count, largest=True, sorted=True
        ).indices
        draw = _seed(
            campaign_seed,
            "window",
            measure.collection_id,
            measure.media_id,
            ordinal,
        ) % eligible_count
        candidate_index = begin + int(eligible[draw].item())
        schedules.append(
            _span_from_candidate(
                measure,
                candidate_index,
                ordinal,
                begin,
                end,
                eligible_count,
                campaign_seed,
            )
        )
    return tuple(schedules)


def construct_balanced_span_schedule(
    measures: Sequence[ReferenceMeasure],
    target_span_count: int,
    eligible_quantile: float,
    seed: int,
) -> tuple[BalancedSpanSchedule, ...]:
    """Apply equal source, equal file, then stratified high-covariance draws."""

    by_collection: dict[str, list[ReferenceMeasure]] = defaultdict(list)
    for measure in measures:
        by_collection[measure.collection_id].append(measure)
    collection_ids = tuple(sorted(by_collection))
    collection_counts = _balanced_counts(
        target_span_count, collection_ids, seed, "collection"
    )
    schedules: list[BalancedSpanSchedule] = []
    for collection_id in collection_ids:
        collection_measures = tuple(
            sorted(by_collection[collection_id], key=lambda item: item.media_id)
        )
        file_counts = _balanced_counts(
            collection_counts[collection_id],
            tuple(measure.media_id for measure in collection_measures),
            seed,
            f"file:{collection_id}",
        )
        schedules.extend(
            schedule
            for measure in collection_measures
            for schedule in _schedule_measure(
                measure,
                file_counts[measure.media_id],
                eligible_quantile,
                seed,
            )
        )
    return tuple(sorted(schedules, key=lambda item: item.span_id))


def construct_query_axes(mapping: Mapping[str, Any]) -> QueryAxes:
    return QueryAxes(
        presentations=tuple(str(value) for value in mapping["presentations"]),
        block_sentence_counts=tuple(
            int(value) for value in mapping["block_sentence_counts"]
        ),
        directives=tuple(
            SemanticDirective(
                directive_id=str(value["directive_id"]),
                semantic_relation=str(value["semantic_relation"]),
                instruction=str(value["instruction"]),
            )
            for value in mapping["directives"]
        ),
        output_formats=tuple(str(value) for value in mapping["output_formats"]),
    )


def _presentation_anchors(
    span: Mapping[str, Any], presentation_id: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    positions = (0, 2) if presentation_id == "start_end" else (0, 1, 2)
    paths = tuple(str(span["anchor_paths"][index]) for index in positions)
    hashes = tuple(str(span["anchor_sha256"][index]) for index in positions)
    return paths, hashes


_PRESENTATION_INSTRUCTIONS = {
    "start_end": (
        "Two images are supplied. The first is the beginning of one contiguous "
        "three-second video span and the second is its end; the temporal middle "
        "is deliberately unshown. Infer the intervening action from those "
        "ordered endpoints."
    ),
    "start_middle_end": (
        "Three images are supplied in temporal order from one contiguous "
        "three-second video span: beginning, temporal middle, then end. Read "
        "them as one sequence rather than three unrelated still images."
    ),
}


def _keyed_permutation(
    values: Sequence[Any],
    campaign_seed: int,
    namespace: str,
    *coordinates: object,
) -> tuple[Any, ...]:
    indexed = tuple(enumerate(values))
    return tuple(
        value
        for _, value in sorted(
            indexed,
            key=lambda item: (
                _digest(
                    campaign_seed,
                    namespace,
                    *coordinates,
                    item[0],
                    item[1],
                    size=16,
                ),
                item[0],
            ),
        )
    )


def _query_prompt(
    presentation_id: str,
    directive: SemanticDirective,
    descriptive_sentence_count: int,
    requesting_sentence_count: int,
    output_format: str,
) -> str:
    return (
        f"{_PRESENTATION_INSTRUCTIONS[presentation_id]}\n\n"
        "The descriptive block tells the downstream MiniMax H3 model what this "
        "input image sequence means. Write exactly "
        f"{descriptive_sentence_count} complete sentence strings that form a "
        "coherent interpretation of the visible subjects, setting, temporal "
        "change, implied action, and salient audiovisual meaning. Ground the "
        "interpretation in the supplied images, but do not reduce it to an "
        "inventory of frames.\n\n"
        "The requesting block tells MiniMax H3 what video to synthesize relative "
        "to that interpretation. Write exactly "
        f"{requesting_sentence_count} complete sentence strings that together "
        "form concrete video-synthesis guidance. Apply this semantic relation "
        "between the interpreted input and requested output: "
        f"{directive.instruction}\n\n"
        "Privately reason back and forth between the visual interpretation and "
        "the counterfactual request for as long as useful before emitting the "
        "final blocks. Do not expose scratch work as a third block. The final "
        "payload must not echo query, span, collection, media, presentation, or "
        "directive identifiers; filenames; hashes; timestamps; image ordinals "
        "or role labels; sentence-count fields; schema versions; or other "
        "experimental metadata. The only labels may be the two transport-level "
        "block names required below.\n\n"
        f"{_OUTPUT_FORMAT_INSTRUCTIONS[output_format]}"
    )


def _request(
    *,
    span: Mapping[str, Any],
    presentation_id: str,
    directive: SemanticDirective,
    length_pair_ordinal: int,
    descriptive_sentence_count: int,
    requesting_sentence_count: int,
    output_format: str,
    campaign_seed: int,
    anchor_paths: tuple[str, ...],
    anchor_sha256: tuple[str, ...],
) -> QueryRequest:
    user_prompt = _query_prompt(
        presentation_id,
        directive,
        descriptive_sentence_count,
        requesting_sentence_count,
        output_format,
    )
    query_id = "h3query-" + _digest(
        campaign_seed,
        span["span_id"],
        presentation_id,
        directive.directive_id,
        length_pair_ordinal,
        descriptive_sentence_count,
        requesting_sentence_count,
        output_format,
        size=16,
    )
    prompt_sha256 = hashlib.sha256(
        "\0".join((_QUERY_SYSTEM, user_prompt)).encode("utf-8")
    ).hexdigest()
    return QueryRequest(
        query_id=query_id,
        span_id=str(span["span_id"]),
        collection_id=str(span["collection_id"]),
        media_id=str(span["media_id"]),
        presentation_id=presentation_id,
        directive_id=directive.directive_id,
        semantic_relation=directive.semantic_relation,
        length_pair_ordinal=length_pair_ordinal,
        descriptive_sentence_count=descriptive_sentence_count,
        requesting_sentence_count=requesting_sentence_count,
        output_format=output_format,
        sampling_seed=_seed(campaign_seed, "sampling", query_id),
        system_prompt=_QUERY_SYSTEM,
        user_prompt=user_prompt,
        prompt_sha256=prompt_sha256,
        anchor_paths=anchor_paths,
        anchor_sha256=anchor_sha256,
        source_path=str(span["source_path"]),
        start_seconds=float(span["start_seconds"]),
        middle_seconds=float(span["middle_seconds"]),
        end_seconds=float(span["end_seconds"]),
    )


def compile_query_requests(
    spans: Sequence[Mapping[str, Any]],
    query_axes: QueryAxes | Mapping[str, Any],
    campaign_seed: int,
) -> tuple[QueryRequest, ...]:
    """Compile the forty one-pass, two-block requests for every span."""

    axes = (
        query_axes
        if isinstance(query_axes, QueryAxes)
        else construct_query_axes(query_axes)
    )
    requests: list[QueryRequest] = []
    for span in spans:
        for presentation_id in axes.presentations:
            anchor_paths, anchor_sha256 = _presentation_anchors(
                span, presentation_id
            )
            for directive in axes.directives:
                descriptive_counts = _keyed_permutation(
                    axes.block_sentence_counts,
                    campaign_seed,
                    "descriptive-counts",
                    span["span_id"],
                    presentation_id,
                    directive.directive_id,
                )
                requesting_counts = _keyed_permutation(
                    axes.block_sentence_counts,
                    campaign_seed,
                    "requesting-counts",
                    span["span_id"],
                    presentation_id,
                    directive.directive_id,
                )
                output_formats = _keyed_permutation(
                    axes.output_formats,
                    campaign_seed,
                    "output-formats",
                    span["span_id"],
                    presentation_id,
                    directive.directive_id,
                )
                requests.extend(
                    _request(
                        span=span,
                        presentation_id=presentation_id,
                        directive=directive,
                        length_pair_ordinal=length_pair_ordinal,
                        descriptive_sentence_count=descriptive_sentence_count,
                        requesting_sentence_count=requesting_sentence_count,
                        output_format=output_format,
                        campaign_seed=campaign_seed,
                        anchor_paths=anchor_paths,
                        anchor_sha256=anchor_sha256,
                    )
                    for length_pair_ordinal, (
                        descriptive_sentence_count,
                        requesting_sentence_count,
                        output_format,
                    ) in enumerate(
                        zip(
                            descriptive_counts,
                            requesting_counts,
                            output_formats,
                        )
                    )
                )
    return tuple(requests)
