"""Pure algebra and query compilation for the H3 anime reference campaign.

Media decoding, durable storage, and API transport live at the tool boundary.
This module owns only the accelerator-resident temporal statistic, the declared
hierarchical sampling measure, and the stable mixed-radix query addresses.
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


class ContinuationDirective(NamedTuple):
    directive_id: str
    instruction: str


class QueryAxes(NamedTuple):
    presentations: tuple[str, ...]
    sentence_counts: tuple[int, ...]
    directives: tuple[ContinuationDirective, ...]
    observation_rollout_radix: int
    continuation_rollout_radix: int
    materialized_continuations_per_span: int


class QueryRequest(NamedTuple):
    query_id: str
    phase: str
    span_id: str
    collection_id: str
    media_id: str
    presentation_id: str
    parent_query_id: str
    directive_id: str
    sentence_count: int
    rollout_ordinal: int
    sampling_seed: int
    system_prompt: str
    prefix_prompt: str
    suffix_prompt: str
    prompt_sha256: str
    anchor_paths: tuple[str, ...]
    anchor_sha256: tuple[str, ...]
    source_path: str
    start_seconds: float
    middle_seconds: float
    end_seconds: float


class ContinuationCompilation(NamedTuple):
    requests: tuple[QueryRequest, ...]
    unresolved_parent_query_ids: tuple[str, ...]


_OBSERVATION_SYSTEM = (
    "Reason from ordered visual evidence literally and temporally. Separate "
    "what each anchor visibly establishes from the transition you infer. Do "
    "not identify a series or production and do not invent unsupported events. "
    "Return only the object required by the supplied JSON schema."
)
_CONTINUATION_SYSTEM = (
    "Reason from ordered reference frames and their structured factual "
    "annotation, then write a concrete audiovisual continuation. Preserve the "
    "established initial facts, follow the requested intervention exactly, and "
    "return only the object required by the supplied JSON schema."
)


def _digest(*parts: object, size: int = 16) -> str:
    payload = "\0".join(str(part) for part in parts).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=size).hexdigest()


def _seed(campaign_seed: int, *parts: object) -> int:
    return int(_digest(campaign_seed, *parts, size=8), 16) & 0x7FFF_FFFF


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
        sentence_counts=tuple(int(value) for value in mapping["sentence_counts"]),
        directives=tuple(
            ContinuationDirective(
                directive_id=str(value["directive_id"]),
                instruction=str(value["instruction"]),
            )
            for value in mapping["directives"]
        ),
        observation_rollout_radix=int(mapping["observation_rollout_radix"]),
        continuation_rollout_radix=int(mapping["continuation_rollout_radix"]),
        materialized_continuations_per_span=int(
            mapping["materialized_continuations_per_span"]
        ),
    )


def _presentation_anchors(
    span: Mapping[str, Any], presentation_id: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    positions = (0, 2) if presentation_id == "start_end" else (0, 1, 2)
    paths = tuple(str(span["anchor_paths"][index]) for index in positions)
    hashes = tuple(str(span["anchor_sha256"][index]) for index in positions)
    return paths, hashes


def _request(
    *,
    phase: str,
    span: Mapping[str, Any],
    presentation_id: str,
    parent_query_id: str,
    directive_id: str,
    sentence_count: int,
    rollout_ordinal: int,
    campaign_seed: int,
    system_prompt: str,
    prefix_prompt: str,
    suffix_prompt: str,
    anchor_paths: tuple[str, ...],
    anchor_sha256: tuple[str, ...],
) -> QueryRequest:
    query_id = "h3query-" + _digest(
        campaign_seed,
        phase,
        span["span_id"],
        presentation_id,
        parent_query_id,
        directive_id,
        sentence_count,
        rollout_ordinal,
        size=16,
    )
    prompt_sha256 = hashlib.sha256(
        "\0".join((system_prompt, prefix_prompt, suffix_prompt)).encode(
            "utf-8"
        )
    ).hexdigest()
    return QueryRequest(
        query_id=query_id,
        phase=phase,
        span_id=str(span["span_id"]),
        collection_id=str(span["collection_id"]),
        media_id=str(span["media_id"]),
        presentation_id=presentation_id,
        parent_query_id=parent_query_id,
        directive_id=directive_id,
        sentence_count=sentence_count,
        rollout_ordinal=rollout_ordinal,
        sampling_seed=_seed(campaign_seed, "sampling", query_id),
        system_prompt=system_prompt,
        prefix_prompt=prefix_prompt,
        suffix_prompt=suffix_prompt,
        prompt_sha256=prompt_sha256,
        anchor_paths=anchor_paths,
        anchor_sha256=anchor_sha256,
        source_path=str(span["source_path"]),
        start_seconds=float(span["start_seconds"]),
        middle_seconds=float(span["middle_seconds"]),
        end_seconds=float(span["end_seconds"]),
    )


def compile_observation_requests(
    spans: Sequence[Mapping[str, Any]],
    query_axes: QueryAxes,
    campaign_seed: int,
) -> tuple[QueryRequest, ...]:
    """Compile exactly one factual request per span/presentation pair."""

    requests: list[QueryRequest] = []
    for span in spans:
        for presentation_id in query_axes.presentations:
            anchor_paths, anchor_sha256 = _presentation_anchors(
                span, presentation_id
            )
            anchor_roles = (
                ("start", "end")
                if len(anchor_paths) == 2
                else ("start", "middle", "end")
            )
            sentence_count = query_axes.sentence_counts[
                _seed(
                    campaign_seed,
                    "observation-sentences",
                    span["span_id"],
                    presentation_id,
                )
                % len(query_axes.sentence_counts)
            ]
            requests.append(
                _request(
                    phase="observation",
                    span=span,
                    presentation_id=presentation_id,
                    parent_query_id="",
                    directive_id="factual_observation",
                    sentence_count=sentence_count,
                    rollout_ordinal=0,
                    campaign_seed=campaign_seed,
                    system_prompt=_OBSERVATION_SYSTEM,
                    prefix_prompt=(
                        "The supplied images are ordered temporal anchors from "
                        "one contiguous three-second span. "
                    ),
                    suffix_prompt=(
                        "Populate anchor_observations using exactly the role "
                        f"keys {', '.join(anchor_roles)}; then "
                        "temporal_inference, then sentences. In exactly "
                        f"{sentence_count} sentence-array elements, describe the "
                        "starting state, ending state, visible subjects, setting, "
                        "composition, art treatment, and only the motion supported "
                        "between the anchors. Each element must be one complete "
                        "sentence."
                    ),
                    anchor_paths=anchor_paths,
                    anchor_sha256=anchor_sha256,
                )
            )
    return tuple(requests)


def _successful_results(
    observation_results: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    ordered = sorted(
        (
            result
            for result in observation_results
            if str(result["status"]) == "success"
            and str(result["parsed_text"]).strip()
        ),
        key=lambda result: (
            str(result["query_id"]),
            str(result["completed_at"]),
        ),
    )
    return {str(result["query_id"]): result for result in ordered}


def compile_continuation_requests(
    observation_requests: Sequence[Mapping[str, Any]],
    observation_results: Sequence[Mapping[str, Any]],
    query_axes: QueryAxes | Mapping[str, Any],
    campaign_seed: int,
) -> ContinuationCompilation:
    """Compile twenty variants per successful factual parent.

    Missing parents remain explicit addresses in ``unresolved_parent_query_ids``;
    they are never converted into fabricated continuation prompts.
    """

    axes = (
        query_axes
        if isinstance(query_axes, QueryAxes)
        else construct_query_axes(query_axes)
    )
    successes = _successful_results(observation_results)
    unresolved = tuple(
        str(request["query_id"])
        for request in observation_requests
        if str(request["query_id"]) not in successes
    )
    resolved = tuple(
        (parent, successes[str(parent["query_id"])])
        for parent in observation_requests
        if str(parent["query_id"]) in successes
    )
    requests: list[QueryRequest] = []
    for parent, result in resolved:
        parent_id = str(parent["query_id"])
        factual = str(
            result.get("structured_response_json", result["parsed_text"])
        ).strip()
        span = {
            **dict(parent),
            "anchor_paths": tuple(parent["anchor_paths"]),
            "anchor_sha256": tuple(parent["anchor_sha256"]),
        }
        prefix = (
            "The ordered anchors have this factual annotation object:\n"
            f"{factual}\n\nPreserve those initial facts. "
        )
        for directive in axes.directives:
            for sentence_count in axes.sentence_counts:
                requests.append(
                    _request(
                        phase="continuation",
                        span=span,
                        presentation_id=str(parent["presentation_id"]),
                        parent_query_id=parent_id,
                        directive_id=directive.directive_id,
                        sentence_count=sentence_count,
                        rollout_ordinal=0,
                        campaign_seed=campaign_seed,
                        system_prompt=_CONTINUATION_SYSTEM,
                        prefix_prompt=prefix,
                        suffix_prompt=(
                            f"{directive.instruction} Populate retained_facts, "
                            "then continuation_outline, then sentences. Write "
                            f"exactly {sentence_count} sentence-array elements, "
                            "each containing one complete sentence."
                        ),
                        anchor_paths=tuple(
                            str(value) for value in parent["anchor_paths"]
                        ),
                        anchor_sha256=tuple(
                            str(value) for value in parent["anchor_sha256"]
                        ),
                    )
                )
    return ContinuationCompilation(tuple(requests), unresolved)
