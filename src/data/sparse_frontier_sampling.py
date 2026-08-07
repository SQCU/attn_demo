"""Causal GT/estimator meta-sampling over sparse coefficient cursors."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math

import torch

from .sparse_coefficient_store import SparseResidentCoefficientCursor
from .sparse_multilod import SparseCoefficientRows, SparseMultiLODDocument


@dataclass(frozen=True, slots=True)
class SparseFrontierEstimatorSequence:
    """Document-major causal coefficient prefix and current-row queries.

    The prefix contains every row visited before and at the current scale. A
    frontier estimator therefore predicts successors from the same
    coarse-to-fine Morton sequence available to the full codec; it is not a
    rowwise classifier over an isolated scale.
    """

    row_groups: tuple[SparseCoefficientRows, ...]
    row_group_sequence_indices: tuple[torch.Tensor, ...]
    row_group_scales: tuple[int, ...]
    scale_ids: torch.Tensor
    input_scales: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    query_indices: torch.Tensor
    conditions: torch.Tensor

    @property
    def row_count(self) -> int:
        return self.scale_ids.shape[0]


SparseFrontierEstimator = Callable[
    [SparseFrontierEstimatorSequence],
    torch.Tensor,
]


@dataclass(frozen=True, slots=True)
class SparseFrontierSamplingConfig:
    """Policy for progressively exposing one sparse document."""

    exact_prefix_scale_count: int
    maximum_scale_count: int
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
    executed_rows: int
    scale_executed_row_counts: tuple[int, ...]
    scale_ground_truth_row_counts: tuple[int, ...]
    scale_ground_truth_capacities: tuple[int, ...]
    scale_ground_truth_squared_sums: tuple[float, ...]
    scale_ground_truth_valid_counts: tuple[int, ...]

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
        raise ValueError("frontier logits must have shape [rows, categories]")
    if temperature <= 0.0:
        return logits.argmax(dim=-1).to(torch.uint8)
    probabilities = torch.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(
        probabilities,
        1,
        generator=generator,
    ).squeeze(-1).to(torch.uint8)


def _geometry_valid_masks(
    parent_scale: int,
    parent_ordinals: torch.Tensor,
    masks: torch.Tensor,
    child_capacity: int,
) -> torch.Tensor:
    """Clear only successor bits outside the coefficient geometry."""

    if parent_scale == 0:
        return (
            masks.bitwise_and(1)
            * parent_ordinals.lt(child_capacity).to(masks.dtype)
        )
    slots = torch.arange(4, dtype=torch.int64, device=masks.device)
    valid = (
        parent_ordinals[:, None] * 4 + slots[None, :]
    ).lt(child_capacity)
    valid_bits = (
        valid.to(torch.int64) * (torch.ones_like(slots) << slots)[None, :]
    ).sum(dim=1)
    return masks.to(torch.int64).bitwise_and(valid_bits).to(torch.uint8)


def _execution_rows(
    rows: SparseCoefficientRows,
    sampled_masks: torch.Tensor,
) -> SparseCoefficientRows:
    return replace(rows, successor_masks=sampled_masks)


def _child_ordinal_candidates(
    parent_scale: int,
    parent_ordinals: torch.Tensor,
    successor_masks: torch.Tensor,
    child_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fixed-capacity child addresses and their device-side live flags."""

    if parent_scale == 0:
        return (
            parent_ordinals,
            successor_masks.bitwise_and(1).ne(0)
            & parent_ordinals.lt(child_capacity),
        )
    slots = torch.arange(
        4,
        dtype=torch.int64,
        device=parent_ordinals.device,
    )
    candidates = (
        parent_ordinals[:, None] * 4 + slots[None, :]
    ).reshape(-1)
    live = (
        successor_masks[:, None]
        .bitwise_and(torch.ones_like(slots)[None, :] << slots)
        .ne(0)
        .reshape(-1)
    )
    return candidates, live & candidates.lt(child_capacity)


def _pack_estimator_sequence(
    active_documents: tuple[int, ...],
    current_rows: tuple[SparseCoefficientRows, ...],
    execution_scales: list[list[SparseCoefficientRows]],
    cursors: Sequence[SparseResidentCoefficientCursor],
) -> SparseFrontierEstimatorSequence:
    """Pack complete independent causal prefixes without document padding."""

    row_groups = []
    row_group_sequence_indices = []
    row_group_scales = []
    scale_parts_by_document = []
    input_scale_parts_by_document = []
    query_parts = []
    condition_parts = []
    offsets = [0]
    for document, frontier in zip(
        active_documents,
        current_rows,
        strict=True,
    ):
        prefix = (*execution_scales[document], frontier)
        prefix_count = sum(rows.row_count for rows in prefix)
        query_start = offsets[-1] + prefix_count - frontier.row_count
        document_position = offsets[-1]
        document_scale_parts = []
        document_input_scale_parts = []
        for scale, rows in enumerate(prefix):
            statistics = cursors[document].header.scales[scale]
            reciprocal_rms = (
                1.0
                if statistics.valid_scalar_count == 0
                or statistics.squared_sum == 0.0
                else math.sqrt(
                    statistics.valid_scalar_count / statistics.squared_sum
                )
            )
            row_groups.append(rows)
            row_group_scales.append(scale)
            row_group_sequence_indices.append(torch.arange(
                document_position,
                document_position + rows.row_count,
                dtype=torch.int64,
                device=rows.values.device,
            ))
            document_position += rows.row_count
            document_scale_parts.append(torch.full(
                (rows.row_count,),
                scale,
                dtype=torch.int64,
                device=rows.values.device,
            ))
            document_input_scale_parts.append(torch.full(
                (rows.row_count, 1),
                reciprocal_rms,
                dtype=torch.float32,
                device=rows.values.device,
            ))
        scale_parts_by_document.append(torch.cat(tuple(document_scale_parts)))
        input_scale_parts_by_document.append(torch.cat(
            tuple(document_input_scale_parts)
        ))
        query_parts.append(torch.arange(
            query_start,
            query_start + frontier.row_count,
            dtype=torch.int64,
            device=frontier.values.device,
        ))
        condition_parts.append(torch.full(
            (frontier.row_count, 1),
            math.log(cursors[document].header.relative_epsilon),
            dtype=torch.float32,
            device=frontier.values.device,
        ))
        offsets.append(offsets[-1] + prefix_count)
    device = row_groups[0].values.device
    document_offsets = torch.tensor(
        offsets,
        dtype=torch.int64,
        device=device,
    )
    counts = document_offsets.diff()
    positions = torch.arange(
        offsets[-1],
        dtype=torch.int64,
        device=device,
    ) - torch.repeat_interleave(
        document_offsets[:-1],
        counts,
        output_size=offsets[-1],
    )
    return SparseFrontierEstimatorSequence(
        row_groups=tuple(row_groups),
        row_group_sequence_indices=tuple(row_group_sequence_indices),
        row_group_scales=tuple(row_group_scales),
        scale_ids=torch.cat(tuple(scale_parts_by_document)),
        input_scales=torch.cat(tuple(input_scale_parts_by_document)),
        document_offsets=document_offsets,
        positions=positions,
        query_indices=torch.cat(tuple(query_parts)),
        conditions=torch.cat(tuple(condition_parts)),
    )


def sample_sparse_frontiers(
    cursors: Sequence[SparseResidentCoefficientCursor],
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
    independently sampled and unpadded. No storage-count budget changes a
    sampled tree or suppresses a geometrically valid successor.
    """

    if not cursors:
        return ()
    maximum_scales_by_document = tuple(
        min(config.maximum_scale_count, len(cursor.header.scales))
        for cursor in cursors
    )
    if min(maximum_scales_by_document) <= 0:
        raise ValueError("frontier policy must admit at least one scale")
    maximum_scales = max(maximum_scales_by_document)
    perplexities = (
        (float(estimator_perplexity),) * maximum_scales
        if isinstance(estimator_perplexity, int | float)
        else tuple(float(value) for value in estimator_perplexity)
    )
    if len(perplexities) < maximum_scales:
        raise ValueError(
            "frontier policy requires one measured perplexity for every "
            "admitted scale"
        )
    current_rows: list[SparseCoefficientRows | None] = []
    for cursor in cursors:
        current_rows.append(cursor.roots(device=device))

    document_count = len(cursors)
    execution_scales: list[list[SparseCoefficientRows]] = [
        [] for _ in cursors
    ]
    logits_by_scale: list[list[torch.Tensor]] = [[] for _ in cursors]
    targets_by_scale: list[list[torch.Tensor]] = [[] for _ in cursors]
    samples_by_scale: list[list[torch.Tensor]] = [[] for _ in cursors]
    selections_by_scale: list[list[torch.Tensor]] = [[] for _ in cursors]
    probabilities_by_scale: list[list[float]] = [[] for _ in cursors]
    executed_rows = [0] * document_count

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
        estimator_sequence = _pack_estimator_sequence(
            active_documents,
            active_rows,
            execution_scales,
            cursors,
        )
        counts = tuple(rows.row_count for rows in active_rows)
        packed_logits = estimator(estimator_sequence)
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
            perplexities[scale],
            category_count=config.category_count,
        )
        advancing_documents = []
        child_candidates = []
        child_documents = []
        child_live = []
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
                    rows.row_count,
                    dtype=torch.bool,
                    device=rows.values.device,
                )
                if force_ground_truth
                else torch.rand(
                    rows.row_count,
                    device=rows.values.device,
                    generator=generator,
                ).lt(probability)
            )
            sampled = torch.where(selections, proposed, targets)
            can_advance = (
                scale + 1 < maximum_scales_by_document[document]
            )
            execution_masks = (
                _geometry_valid_masks(
                    scale,
                    rows.ordinals,
                    sampled,
                    cursors[document].header.scales[scale + 1].capacity,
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
            executed_rows[document] += rows.row_count
            current_rows[document] = None
            if can_advance:
                candidates, live = _child_ordinal_candidates(
                    scale,
                    rows.ordinals,
                    execution_masks,
                    cursors[document]
                    .header.scales[scale + 1]
                    .capacity,
                )
                advancing_documents.append(document)
                child_candidates.append(candidates)
                child_documents.append(
                    torch.full_like(candidates, document)
                )
                child_live.append(live)

        if advancing_documents:
            # Eager ragged tensors need one host-visible length realization per
            # scale. Keeping a fixed 4K active-mask frontier would recursively
            # retain inactive children at every deeper scale; eliminating this
            # last realization requires a custom device-counted ragged kernel.
            request_counts_tensor = torch.stack(tuple(
                live.to(torch.int64).sum() for live in child_live
            ))
            request_counts = tuple(
                int(value) for value in request_counts_tensor.tolist()
            )
            packed_records = torch.stack((
                torch.cat(tuple(child_documents)),
                torch.cat(tuple(child_candidates)),
            ), dim=-1)[torch.cat(tuple(child_live))]
            gathered_rows = cursors[
                advancing_documents[0]
            ].batch.gather_packed_policy(
                scale + 1,
                packed_records[:, 1],
                packed_records[:, 0],
                advancing_documents,
                request_counts,
            )
            for document, count, rows in zip(
                advancing_documents,
                request_counts,
                gathered_rows,
                strict=True,
            ):
                if count:
                    current_rows[document] = rows

    frontiers = []
    for document, cursor in enumerate(cursors):
        frontiers.append(SampledSparseFrontier(
            document=SparseMultiLODDocument(
                layout=cursor.header.layout,
                scales=tuple(execution_scales[document]),
                ground_truth_scale_squared_sums=torch.tensor(
                    tuple(
                        scale.squared_sum for scale in cursor.header.scales
                    ),
                    dtype=torch.float32,
                    device=torch.device(device),
                ),
                ground_truth_scale_valid_counts=torch.tensor(
                    tuple(
                        scale.valid_scalar_count
                        for scale in cursor.header.scales
                    ),
                    dtype=torch.int64,
                    device=torch.device(device),
                ),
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
                executed_rows=executed_rows[document],
                scale_executed_row_counts=tuple(
                    rows.row_count for rows in execution_scales[document]
                ),
                scale_ground_truth_row_counts=tuple(
                    value.row_count for value in cursor.header.scales
                ),
                scale_ground_truth_capacities=tuple(
                    value.capacity for value in cursor.header.scales
                ),
                scale_ground_truth_squared_sums=tuple(
                    value.squared_sum for value in cursor.header.scales
                ),
                scale_ground_truth_valid_counts=tuple(
                    value.valid_scalar_count for value in cursor.header.scales
                ),
            ),
        ))
    return tuple(frontiers)


def sample_sparse_frontier(
    cursor: SparseResidentCoefficientCursor,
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
    "SparseFrontierEstimatorSequence",
    "SparseFrontierSamplingConfig",
    "SparseFrontierSamplingTrace",
    "estimator_probability_from_perplexity",
    "sample_sparse_frontier",
    "sample_sparse_frontiers",
]
