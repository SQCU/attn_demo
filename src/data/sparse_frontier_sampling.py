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


def _selected_child_ordinals(
    parent_scale: int,
    parent_ordinals: torch.Tensor,
    successor_masks: torch.Tensor,
    child_capacity: int,
) -> torch.Tensor:
    """Lower selected edges without transferring each document separately."""

    if parent_scale == 0:
        requested = parent_ordinals[
            successor_masks.bitwise_and(1).ne(0)
        ]
    else:
        slots = torch.arange(
            4,
            dtype=torch.int64,
            device=parent_ordinals.device,
        )
        live = (
            successor_masks[:, None]
            .bitwise_and(torch.ones_like(slots)[None, :] << slots)
            .ne(0)
        )
        requested = (
            parent_ordinals[:, None] * 4 + slots[None, :]
        )[live]
    return requested[requested.lt(child_capacity)]


def _pack_estimator_rows(
    rows: tuple[SparseCoefficientRows, ...],
) -> SparseCoefficientRows:
    """Pack same-scale rows for one estimator launch without padding."""

    return SparseCoefficientRows(
        values=torch.cat(tuple(value.values for value in rows)),
        ordinals=torch.cat(tuple(value.ordinals for value in rows)),
        valid_counts=torch.cat(tuple(value.valid_counts for value in rows)),
        significant=torch.cat(tuple(value.significant for value in rows)),
        successor_masks=torch.cat(
            tuple(value.successor_masks for value in rows)
        ),
        capacity=sum(value.capacity for value in rows),
    )


def sample_sparse_frontiers(
    cursors: Sequence[SparseCoefficientCursor],
    estimator: SparseFrontierEstimator,
    config: SparseFrontierSamplingConfig,
    *,
    estimator_perplexity: float | Sequence[float],
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> tuple[SampledSparseFrontier, ...]:
    """Materialize independent frontiers with one estimator launch per scale.

    Every visible input row is supervised with its stored successor mask.  GT
    routing is forced through the short exact prefix.  Beyond it, each row is
    independently routed by either GT or the estimator according to estimator
    perplexity.  Only selected child ordinals are gathered; labels for the
    deepest visible rows are therefore the sole one-level lookahead.  Packing
    is scale-major only for the shallow estimator call; documents remain
    independently sampled, unpadded, and bounded by their own event budgets.
    """

    if not cursors:
        return ()
    maximum_scales_by_document = tuple(
        min(config.maximum_scale_count, len(cursor.header.scales))
        for cursor in cursors
    )
    if min(maximum_scales_by_document) <= 0 or config.maximum_content_events <= 0:
        raise ValueError("frontier limits must admit at least one scale and event")
    maximum_scales = max(maximum_scales_by_document)
    perplexities = (
        (float(estimator_perplexity),) * maximum_scales
        if isinstance(estimator_perplexity, int | float)
        else tuple(float(value) for value in estimator_perplexity)
    )
    current_rows: list[SparseCoefficientRows | None] = []
    for cursor in cursors:
        rows = cursor.roots(device=device)
        if rows.event_count > config.maximum_content_events:
            rows = replace(
                rows,
                values=rows.values[: config.maximum_content_events],
                ordinals=rows.ordinals[: config.maximum_content_events],
                valid_counts=rows.valid_counts[: config.maximum_content_events],
                significant=rows.significant[: config.maximum_content_events],
                successor_masks=(
                    rows.successor_masks[: config.maximum_content_events]
                ),
            )
        current_rows.append(rows)

    document_count = len(cursors)
    execution_scales: list[list[SparseCoefficientRows]] = [
        [] for _ in cursors
    ]
    logits_by_scale: list[list[torch.Tensor]] = [[] for _ in cursors]
    targets_by_scale: list[list[torch.Tensor]] = [[] for _ in cursors]
    samples_by_scale: list[list[torch.Tensor]] = [[] for _ in cursors]
    selections_by_scale: list[list[torch.Tensor]] = [[] for _ in cursors]
    probabilities_by_scale: list[list[float]] = [[] for _ in cursors]
    executed_events = [0] * document_count

    for scale in range(maximum_scales):
        active_documents = tuple(
            document
            for document, rows in enumerate(current_rows)
            if rows is not None
            and scale < maximum_scales_by_document[document]
        )
        if not active_documents:
            break
        active_rows = tuple(
            current_rows[document] for document in active_documents
        )
        packed_rows = _pack_estimator_rows(active_rows)
        packed_logits = estimator(scale, packed_rows)
        counts = tuple(rows.event_count for rows in active_rows)
        if packed_logits.shape != (
            sum(counts),
            config.category_count,
        ):
            raise ValueError(
                "frontier estimator returned a shape inconsistent with rows "
                "and category_count"
            )
        logits_parts = packed_logits.split(counts)
        probability = estimator_probability_from_perplexity(
            perplexities[min(scale, len(perplexities) - 1)],
            category_count=config.category_count,
        )
        requested_parts = []
        advancing_documents = []
        for document, rows, logits in zip(
            active_documents,
            active_rows,
            logits_parts,
            strict=True,
        ):
            targets = rows.successor_masks.to(torch.uint8)
            proposed = _sample_masks(
                logits,
                temperature=config.sampling_temperature,
                generator=generator,
            )
            if scale == 0:
                proposed = proposed.bitwise_and(1)
            force_ground_truth = (
                scale + 1 < config.exact_prefix_scale_count
            )
            selections = (
                torch.zeros(
                    rows.event_count,
                    dtype=torch.bool,
                    device=rows.values.device,
                )
                if force_ground_truth
                else torch.rand(
                    rows.event_count,
                    device=rows.values.device,
                    generator=generator,
                ).lt(probability)
            )
            sampled = torch.where(selections, proposed, targets)
            remaining = (
                config.maximum_content_events
                - executed_events[document]
                - rows.event_count
            )
            can_advance = (
                scale + 1 < maximum_scales_by_document[document]
                and remaining > 0
            )
            execution_masks = (
                _truncate_masks(
                    scale,
                    rows.ordinals,
                    sampled,
                    cursors[document].header.scales[scale + 1].capacity,
                    remaining,
                )
                if can_advance
                else torch.zeros_like(sampled)
            )
            execution_scales[document].append(
                _execution_rows(rows, execution_masks)
            )
            logits_by_scale[document].append(logits)
            targets_by_scale[document].append(targets)
            samples_by_scale[document].append(execution_masks)
            selections_by_scale[document].append(selections)
            probabilities_by_scale[document].append(probability)
            executed_events[document] += rows.event_count
            current_rows[document] = None
            if can_advance:
                requested_parts.append(
                    _selected_child_ordinals(
                        scale,
                        rows.ordinals,
                        execution_masks,
                        cursors[document]
                        .header.scales[scale + 1]
                        .capacity,
                    )
                )
                advancing_documents.append(document)

        if requested_parts:
            request_counts = tuple(part.shape[0] for part in requested_parts)
            packed_requests = torch.cat(tuple(requested_parts)).to(
                device="cpu",
                dtype=torch.int64,
            )
            start = 0
            for document, count in zip(
                advancing_documents,
                request_counts,
                strict=True,
            ):
                stop = start + count
                if count:
                    current_rows[document] = cursors[document].gather(
                        scale + 1,
                        packed_requests[start:stop],
                        device=device,
                    )
                start = stop

    frontiers = []
    for document, cursor in enumerate(cursors):
        frontiers.append(SampledSparseFrontier(
            document=SparseMultiLODDocument(
                layout=cursor.header.layout,
                scales=tuple(execution_scales[document]),
                document_rms=torch.tensor(
                    cursor.header.document_rms,
                    dtype=torch.float32,
                    device=torch.device(device),
                ),
                relative_epsilon=cursor.header.relative_epsilon,
                source_parameters=cursor.header.source_parameters,
            ),
            trace=SparseFrontierSamplingTrace(
                scale_logits=tuple(logits_by_scale[document]),
                scale_target_masks=tuple(targets_by_scale[document]),
                scale_sampled_masks=tuple(samples_by_scale[document]),
                scale_estimator_selections=tuple(
                    selections_by_scale[document]
                ),
                scale_estimator_probabilities=tuple(
                    probabilities_by_scale[document]
                ),
                executed_events=executed_events[document],
                scale_ground_truth_event_counts=tuple(
                    value.event_count for value in cursor.header.scales
                ),
                scale_capacities=tuple(
                    value.capacity for value in cursor.header.scales
                ),
            ),
        ))
    return tuple(frontiers)


def sample_sparse_frontier(
    cursor: SparseCoefficientCursor,
    estimator: SparseFrontierEstimator,
    config: SparseFrontierSamplingConfig,
    *,
    estimator_perplexity: float | Sequence[float],
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> SampledSparseFrontier:
    """Single-document compatibility wrapper over packed sampling."""

    return sample_sparse_frontiers(
        (cursor,),
        estimator,
        config,
        estimator_perplexity=estimator_perplexity,
        device=device,
        generator=generator,
    )[0]


__all__ = [
    "SampledSparseFrontier",
    "SparseFrontierEstimator",
    "SparseFrontierSamplingConfig",
    "SparseFrontierSamplingTrace",
    "estimator_probability_from_perplexity",
    "sample_sparse_frontier",
    "sample_sparse_frontiers",
]
