"""Causal GT/estimator meta-sampling over sparse coefficient cursors."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import torch

from .sparse_coefficient_store import SparseCoefficientCursor
from .sparse_multilod import SparseCoefficientRows, SparseMultiLODDocument


SparseFrontierEstimator = Callable[
    [int, SparseCoefficientRows],
    torch.Tensor,
]


@dataclass(frozen=True, slots=True)
class SparseFrontierSamplingConfig:
    """Bounded policy for progressively exposing one sparse document."""

    exact_prefix_scale_count: int
    maximum_scale_count: int
    maximum_content_events: int
    sampling_temperature: float
    category_count: int = 16


@dataclass(frozen=True, slots=True)
class SparseFrontierSamplingTrace:
    """Differentiable predictions and sparse GT labels from visited rows."""

    scale_logits: tuple[torch.Tensor, ...]
    scale_target_masks: tuple[torch.Tensor, ...]
    scale_sampled_masks: tuple[torch.Tensor, ...]
    scale_estimator_selections: tuple[torch.Tensor, ...]
    scale_estimator_probabilities: tuple[float, ...]
    ground_truth_input_events: int
    executed_events: int
    scale_ground_truth_event_counts: tuple[int, ...]
    scale_capacities: tuple[int, ...]

    @property
    def estimator_probability(self) -> float:
        """Compatibility summary: trust at the deepest visited scale."""

        return self.scale_estimator_probabilities[-1]


@dataclass(frozen=True, slots=True)
class SampledSparseFrontier:
    document: SparseMultiLODDocument
    trace: SparseFrontierSamplingTrace


def estimator_probability_from_perplexity(
    perplexity: float,
    *,
    category_count: int,
) -> float:
    """Map uniform-to-certain estimator quality onto GT-to-model sampling."""

    if category_count <= 1:
        raise ValueError("category_count must exceed one")
    return min(
        1.0,
        max(
            0.0,
            (category_count - float(perplexity)) / (category_count - 1),
        ),
    )


def _sample_masks(
    logits: torch.Tensor,
    *,
    temperature: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if logits.ndim != 2:
        raise ValueError("frontier logits must have shape [events, categories]")
    if temperature <= 0.0:
        return logits.argmax(dim=-1).to(torch.uint8)
    probabilities = torch.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(
        probabilities,
        1,
        generator=generator,
    ).squeeze(-1).to(torch.uint8)


def _truncate_masks(
    parent_scale: int,
    parent_ordinals: torch.Tensor,
    masks: torch.Tensor,
    child_capacity: int,
    maximum_children: int,
) -> torch.Tensor:
    """Keep a Morton-prefix of proposed edges using only four slots per row."""

    maximum_children = max(0, maximum_children)
    if parent_scale == 0:
        live = masks.bitwise_and(1).ne(0) & parent_ordinals.lt(child_capacity)
        admitted = live.nonzero().flatten()[:maximum_children]
        result = torch.zeros_like(masks)
        result[admitted] = 1
        return result
    slots = torch.arange(4, dtype=torch.int64, device=masks.device)
    live = masks[:, None].to(torch.int64).bitwise_and(
        torch.ones_like(slots)[None, :] << slots
    ).ne(0) & (
        parent_ordinals[:, None] * 4 + slots[None, :]
    ).lt(child_capacity)
    edges = live.nonzero()[:maximum_children]
    result = torch.zeros_like(masks, dtype=torch.int64)
    if edges.shape[0]:
        result.scatter_add_(
            0,
            edges[:, 0],
            torch.ones_like(edges[:, 1]) << edges[:, 1],
        )
    return result.to(torch.uint8)


def _execution_rows(
    rows: SparseCoefficientRows,
    sampled_masks: torch.Tensor,
) -> SparseCoefficientRows:
    return replace(rows, successor_masks=sampled_masks)


def sample_sparse_frontier(
    cursor: SparseCoefficientCursor,
    estimator: SparseFrontierEstimator,
    config: SparseFrontierSamplingConfig,
    *,
    estimator_perplexity: float | Sequence[float],
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> SampledSparseFrontier:
    """Materialize only the sampled frontier and one-step sparse GT labels.

    Every visible input row is supervised with its stored successor mask.  GT
    routing is forced through the short exact prefix.  Beyond it, each row is
    independently routed by either GT or the estimator according to estimator
    perplexity.  Only selected child ordinals are gathered; labels for the
    deepest visible rows are therefore the sole one-level lookahead.
    """

    maximum_scales = min(
        config.maximum_scale_count,
        len(cursor.header.scales),
    )
    if maximum_scales <= 0 or config.maximum_content_events <= 0:
        raise ValueError("frontier limits must admit at least one scale and event")
    perplexities = (
        (float(estimator_perplexity),) * maximum_scales
        if isinstance(estimator_perplexity, int | float)
        else tuple(float(value) for value in estimator_perplexity)
    )
    rows = cursor.roots(device=device)
    if rows.event_count > config.maximum_content_events:
        rows = replace(
            rows,
            values=rows.values[: config.maximum_content_events],
            ordinals=rows.ordinals[: config.maximum_content_events],
            valid_counts=rows.valid_counts[: config.maximum_content_events],
            significant=rows.significant[: config.maximum_content_events],
            successor_masks=rows.successor_masks[: config.maximum_content_events],
        )

    execution_scales: list[SparseCoefficientRows] = []
    logits_by_scale: list[torch.Tensor] = []
    targets_by_scale: list[torch.Tensor] = []
    samples_by_scale: list[torch.Tensor] = []
    selections_by_scale: list[torch.Tensor] = []
    probabilities_by_scale: list[float] = []
    ground_truth_input_events = 0
    executed_events = 0

    for scale in range(maximum_scales):
        probability = estimator_probability_from_perplexity(
            perplexities[min(scale, len(perplexities) - 1)],
            category_count=config.category_count,
        )
        logits = estimator(scale, rows)
        if logits.shape != (rows.event_count, config.category_count):
            raise ValueError(
                "frontier estimator returned a shape inconsistent with rows "
                "and category_count"
            )
        targets = rows.successor_masks.to(torch.uint8)
        proposed = _sample_masks(
            logits,
            temperature=config.sampling_temperature,
            generator=generator,
        )
        if scale == 0:
            proposed = proposed.bitwise_and(1)
        force_ground_truth = scale + 1 < config.exact_prefix_scale_count
        if force_ground_truth:
            selections = torch.zeros(
                rows.event_count,
                dtype=torch.bool,
                device=rows.values.device,
            )
        else:
            selections = torch.rand(
                rows.event_count,
                device=rows.values.device,
                generator=generator,
            ).lt(probability)
        sampled = torch.where(selections, proposed, targets)
        remaining = config.maximum_content_events - executed_events - rows.event_count
        can_advance = scale + 1 < maximum_scales and remaining > 0
        execution_masks = (
            _truncate_masks(
                scale,
                rows.ordinals,
                sampled,
                cursor.header.scales[scale + 1].capacity,
                remaining,
            )
            if can_advance
            else torch.zeros_like(sampled)
        )

        execution_scales.append(_execution_rows(rows, execution_masks))
        logits_by_scale.append(logits)
        targets_by_scale.append(targets)
        samples_by_scale.append(execution_masks)
        selections_by_scale.append(selections)
        probabilities_by_scale.append(probability)
        ground_truth_input_events += int((~selections).sum())
        executed_events += rows.event_count
        if not can_advance or not execution_masks.ne(0).any():
            break
        rows = cursor.advance(
            scale,
            rows,
            execution_masks,
            device=device,
        ).successor_rows

    document_rms = torch.tensor(
        cursor.header.document_rms,
        dtype=torch.float32,
        device=torch.device(device),
    )
    document = SparseMultiLODDocument(
        layout=cursor.header.layout,
        scales=tuple(execution_scales),
        document_rms=document_rms,
        relative_epsilon=cursor.header.relative_epsilon,
        source_parameters=cursor.header.source_parameters,
    )
    return SampledSparseFrontier(
        document=document,
        trace=SparseFrontierSamplingTrace(
            scale_logits=tuple(logits_by_scale),
            scale_target_masks=tuple(targets_by_scale),
            scale_sampled_masks=tuple(samples_by_scale),
            scale_estimator_selections=tuple(selections_by_scale),
            scale_estimator_probabilities=tuple(probabilities_by_scale),
            ground_truth_input_events=ground_truth_input_events,
            executed_events=executed_events,
            scale_ground_truth_event_counts=tuple(
                scale.event_count for scale in cursor.header.scales
            ),
            scale_capacities=tuple(
                scale.capacity for scale in cursor.header.scales
            ),
        ),
    )


__all__ = [
    "SampledSparseFrontier",
    "SparseFrontierEstimator",
    "SparseFrontierSamplingConfig",
    "SparseFrontierSamplingTrace",
    "estimator_probability_from_perplexity",
    "sample_sparse_frontier",
]
