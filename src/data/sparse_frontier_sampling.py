"""Causal GT/estimator meta-sampling over sparse coefficient cursors."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math

import torch

from .sparse_coefficient_store import SparseResidentCoefficientCursor
from .sparse_multilod import SparseCoefficientRows, SparseMultiLODDocument
from .sparse_multilod import (
    PackedSparseCoefficientScale,
    SparseCoefficientTokenLayout,
    SparseMultiLODBatch,
)


@dataclass(slots=True)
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
    geometry_headers: torch.Tensor
    scale_ids: torch.Tensor
    sequence_ordinals: torch.Tensor
    input_scales: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    query_indices: torch.Tensor
    conditions: torch.Tensor

    @property
    def row_count(self) -> int:
        return self.scale_ids.shape[0]


@dataclass(slots=True)
class SparseFrontierEstimatorStep:
    """Append-only causal rows for one on-policy frontier decision."""

    row_groups: tuple[SparseCoefficientRows, ...]
    row_group_scales: tuple[int, ...]
    row_group_document_ids: tuple[torch.Tensor, ...]
    row_group_positions: tuple[torch.Tensor, ...]
    row_group_input_scales: tuple[torch.Tensor, ...]
    geometry_headers: torch.Tensor
    document_content_counts: torch.Tensor
    conditions: torch.Tensor

    @property
    def row_count(self) -> int:
        return sum(rows.row_count for rows in self.row_groups)


@dataclass(slots=True)
class SparseFrontierEstimatorStepResult:
    """Current-row logits and the estimator-owned differentiable prefix."""

    logits: torch.Tensor
    state: object


SparseFrontierEstimator = Callable[
    ...,
    torch.Tensor | SparseFrontierEstimatorStepResult,
]


@dataclass(slots=True)
class SparseFrontierSamplingConfig:
    """Policy for progressively exposing one sparse document."""

    maximum_scale_count: int
    sampling_temperature: float
    category_count: int = 16


@dataclass(slots=True)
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

@dataclass(slots=True)
class SampledSparseFrontier:
    document: SparseMultiLODDocument
    trace: SparseFrontierSamplingTrace


@dataclass(slots=True)
class SparseFrontierSamplingTraceBatch:
    """Scale-packed A-policy supervision; no per-document Python traces."""

    scale_logits: tuple[torch.Tensor, ...]
    scale_target_masks: tuple[torch.Tensor, ...]
    scale_sampled_masks: tuple[torch.Tensor, ...]
    scale_estimator_selections: tuple[torch.Tensor, ...]
    scale_estimator_probabilities: tuple[float, ...]
    executed_rows: int
    document_scale_executed_row_counts: tuple[tuple[int, ...], ...]
    document_scale_ground_truth_row_counts: tuple[tuple[int, ...], ...]
    document_scale_ground_truth_capacities: tuple[tuple[int, ...], ...]
    document_scale_ground_truth_squared_sums: tuple[tuple[float, ...], ...]
    document_scale_ground_truth_valid_counts: tuple[tuple[int, ...], ...]


@dataclass(slots=True)
class SampledSparseFrontierBatch:
    """One A execution view plus its corpus sparse target."""

    execution_coefficients: SparseMultiLODBatch
    ground_truth_coefficients: SparseMultiLODBatch
    token_layout: SparseCoefficientTokenLayout | None
    trace: SparseFrontierSamplingTraceBatch

    @property
    def document_count(self) -> int:
        return self.execution_coefficients.document_count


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

    geometry_headers = []
    scale_members: list[list[tuple[
        SparseCoefficientRows,
        int,
        float,
    ]]] = []
    query_starts = []
    query_counts = []
    query_conditions = []
    offsets = [0]
    for document, frontier in zip(
        active_documents,
        current_rows,
        strict=True,
    ):
        prefix = (*execution_scales[document], frontier)
        layout = cursors[document].header.layout
        geometry_headers.append((
            layout.height,
            layout.width,
            layout.levels,
            layout.cells_per_brick,
            len(cursors[document].header.scales),
        ))
        prefix_count = sum(rows.row_count for rows in prefix)
        query_start = offsets[-1] + prefix_count - frontier.row_count
        document_position = offsets[-1]
        for scale, rows in enumerate(prefix):
            while len(scale_members) <= scale:
                scale_members.append([])
            statistics = cursors[document].header.scales[scale]
            reciprocal_rms = (
                1.0
                if statistics.valid_scalar_count == 0
                or statistics.squared_sum == 0.0
                else math.sqrt(
                    statistics.valid_scalar_count / statistics.squared_sum
                )
            )
            scale_members[scale].append((
                rows,
                document_position,
                reciprocal_rms,
            ))
            document_position += rows.row_count
        query_starts.append(query_start)
        query_counts.append(frontier.row_count)
        query_conditions.append(
            math.log(cursors[document].header.relative_epsilon)
        )
        offsets.append(offsets[-1] + prefix_count)
    device = current_rows[0].values.device

    def packed_positions(starts: list[int], counts: list[int]) -> torch.Tensor:
        count_tensor = torch.tensor(counts, dtype=torch.int64, device=device)
        group_offsets = torch.cat((
            count_tensor.new_zeros(1),
            count_tensor.cumsum(0),
        ))
        total = int(sum(counts))
        group_ids = torch.repeat_interleave(
            torch.arange(len(counts), dtype=torch.int64, device=device),
            count_tensor,
            output_size=total,
        )
        return (
            torch.tensor(starts, dtype=torch.int64, device=device).index_select(
                0, group_ids
            )
            + torch.arange(total, dtype=torch.int64, device=device)
            - group_offsets[:-1].index_select(0, group_ids)
        )

    row_groups = []
    row_group_sequence_indices = []
    row_group_scales = []
    scale_ids = torch.empty(offsets[-1], dtype=torch.int64, device=device)
    sequence_ordinals = torch.empty(
        offsets[-1], dtype=torch.int64, device=device
    )
    input_scales = torch.empty(
        (offsets[-1], 1), dtype=torch.float32, device=device
    )
    for scale, members in enumerate(scale_members):
        rows = tuple(member[0] for member in members)
        counts = [member.row_count for member in rows]
        indices = packed_positions(
            [member[1] for member in members],
            counts,
        )
        packed_rows = SparseCoefficientRows(
            values=torch.cat(tuple(member.values for member in rows)),
            ordinals=torch.cat(tuple(member.ordinals for member in rows)),
            valid_counts=torch.cat(tuple(
                member.valid_counts for member in rows
            )),
            significant=torch.cat(tuple(
                member.significant for member in rows
            )),
            successor_masks=torch.cat(tuple(
                member.successor_masks for member in rows
            )),
            capacity=max(member.capacity for member in rows),
        )
        reciprocal_rms = torch.tensor(
            [member[2] for member in members],
            dtype=torch.float32,
            device=device,
        ).repeat_interleave(
            torch.tensor(counts, dtype=torch.int64, device=device),
            output_size=sum(counts),
        )[:, None]
        scale_ids.index_fill_(0, indices, scale)
        sequence_ordinals.index_copy_(0, indices, packed_rows.ordinals)
        input_scales.index_copy_(0, indices, reciprocal_rms)
        row_groups.append(packed_rows)
        row_group_sequence_indices.append(indices)
        row_group_scales.append(scale)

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
        geometry_headers=torch.tensor(
            geometry_headers,
            dtype=torch.float32,
            device=device,
        ),
        scale_ids=scale_ids,
        sequence_ordinals=sequence_ordinals,
        input_scales=input_scales,
        document_offsets=document_offsets,
        positions=positions,
        query_indices=packed_positions(query_starts, query_counts),
        conditions=torch.tensor(
            query_conditions,
            dtype=torch.float32,
            device=device,
        ).repeat_interleave(
            torch.tensor(query_counts, dtype=torch.int64, device=device),
            output_size=sum(query_counts),
        )[:, None],
    )


def sample_sparse_frontiers(
    cursors: Sequence[SparseResidentCoefficientCursor],
    estimator: SparseFrontierEstimator,
    config: SparseFrontierSamplingConfig,
    *,
    estimator_perplexity: float | Sequence[float],
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> SampledSparseFrontierBatch:
    """Materialize independent frontiers with one estimator launch per scale.

    Every visible input row is supervised with its stored successor mask. Each
    row is independently routed by either GT or the estimator according to
    estimator perplexity. Only selected child ordinals are gathered; labels for the
    deepest visible rows are therefore the sole one-level lookahead. Prefixes
    are document-major, independently sampled, and unpadded. No storage-count
    budget changes a
    sampled tree or suppresses a geometrically valid successor.
    """

    if not cursors:
        raise ValueError("frontier sampling requires at least one cursor")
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
    packed_logits_by_scale = []
    packed_targets_by_scale = []
    packed_samples_by_scale = []
    packed_selections_by_scale = []
    probabilities_by_scale = []
    executed_rows = [0] * document_count
    packed_execution_scales = []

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
        # A is shallow and is retired before the autoencoder graph is built.
        # Retain its activations so backward does not execute every growing
        # causal prefix for a second time.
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
        packed_targets = torch.cat(tuple(
            rows.successor_masks for rows in active_rows
        )).to(torch.uint8)
        packed_ordinals = torch.cat(tuple(
            rows.ordinals for rows in active_rows
        ))
        proposed = _sample_masks(
            packed_logits,
            temperature=config.sampling_temperature,
            generator=generator,
        )
        if scale == 0:
            proposed = proposed.bitwise_and(1)
        selections = torch.rand(
            packed_logits.shape[0],
            device=packed_logits.device,
            generator=generator,
        ).lt(probability)
        sampled = torch.where(selections, proposed, packed_targets)
        packed_logits_by_scale.append(packed_logits)
        packed_targets_by_scale.append(packed_targets)
        packed_samples_by_scale.append(sampled)
        packed_selections_by_scale.append(selections)
        probabilities_by_scale.append(probability)
        count_tensor = torch.tensor(
            counts,
            dtype=torch.int64,
            device=packed_logits.device,
        )
        active_document_tensor = torch.tensor(
            active_documents,
            dtype=torch.int64,
            device=packed_logits.device,
        )
        row_documents = active_document_tensor.repeat_interleave(
            count_tensor,
            output_size=sum(counts),
        )
        can_advance_by_document = tuple(
            scale + 1 < maximum_scales_by_document[document]
            for document in active_documents
        )
        child_capacities = torch.tensor(tuple(
            cursors[document].header.scales[scale + 1].capacity
            if can_advance else 0
            for document, can_advance in zip(
                active_documents,
                can_advance_by_document,
                strict=True,
            )
        ), dtype=torch.int64, device=packed_logits.device).repeat_interleave(
            count_tensor,
            output_size=sum(counts),
        )
        if scale == 0:
            execution_masks = (
                sampled.bitwise_and(1)
                * packed_ordinals.lt(child_capacities).to(sampled.dtype)
            )
        else:
            slots = torch.arange(
                4, dtype=torch.int64, device=packed_logits.device
            )
            children = packed_ordinals[:, None] * 4 + slots[None]
            valid = children.lt(child_capacities[:, None])
            valid_bits = (
                valid.to(torch.int64)
                * (torch.ones_like(slots) << slots)[None]
            ).sum(dim=1)
            execution_masks = sampled.to(torch.int64).bitwise_and(
                valid_bits
            ).to(torch.uint8)
        target_parts = packed_targets.split(counts)
        execution_parts = execution_masks.split(counts)
        selection_parts = selections.split(counts)
        packed_current_rows = estimator_sequence.row_groups[scale]
        document_row_counts = [0] * document_count
        for document, count in zip(active_documents, counts, strict=True):
            document_row_counts[document] = count
        full_counts = count_tensor.new_zeros(document_count).index_copy(
            0,
            active_document_tensor,
            count_tensor,
        )
        packed_execution_scales.append(PackedSparseCoefficientScale(
            values=packed_current_rows.values,
            ordinals=packed_current_rows.ordinals,
            valid_counts=packed_current_rows.valid_counts,
            significant=packed_current_rows.significant,
            # Labels remain corpus topology; source execution is represented
            # by the sparse rows and their packed addresses.
            successor_masks=packed_current_rows.successor_masks,
            document_offsets=torch.cat((
                full_counts.new_zeros(1),
                full_counts.cumsum(0),
            )),
            document_row_counts=tuple(document_row_counts),
            document_capacities=tuple(
                cursors[document].header.scales[scale].capacity
                if scale < maximum_scales_by_document[document]
                else 0
                for document in range(document_count)
            ),
        ))
        advancing_documents = []
        for document, rows, logits, targets, execution, selected, can_advance in zip(
            active_documents,
            active_rows,
            logits_parts,
            target_parts,
            execution_parts,
            selection_parts,
            can_advance_by_document,
            strict=True,
        ):
            execution_scales[document].append(
                _execution_rows(rows, execution)
            )
            executed_rows[document] += rows.row_count
            current_rows[document] = None
            if can_advance:
                advancing_documents.append(document)

        if advancing_documents:
            # Eager ragged tensors need one host-visible length realization per
            # scale. Keeping a fixed 4K active-mask frontier would recursively
            # retain inactive children at every deeper scale; eliminating this
            # last realization requires a custom device-counted ragged kernel.
            if scale == 0:
                candidates = packed_ordinals
                candidate_documents = row_documents
                live = execution_masks.bitwise_and(1).ne(0)
            else:
                slots = torch.arange(
                    4, dtype=torch.int64, device=packed_logits.device
                )
                candidates = (
                    packed_ordinals[:, None] * 4 + slots[None]
                ).reshape(-1)
                candidate_documents = row_documents[:, None].expand(
                    -1, 4
                ).reshape(-1)
                live = (
                    execution_masks[:, None]
                    .bitwise_and(torch.ones_like(slots)[None] << slots)
                    .ne(0)
                    .reshape(-1)
                )
            all_request_counts = torch.bincount(
                candidate_documents[live],
                minlength=document_count,
            )
            advancing_tensor = torch.tensor(
                advancing_documents,
                dtype=torch.int64,
                device=packed_logits.device,
            )
            request_counts_tensor = all_request_counts.index_select(
                0, advancing_tensor
            )
            request_counts = tuple(
                int(value) for value in request_counts_tensor.tolist()
            )
            packed_records = torch.stack((
                candidate_documents[live],
                candidates[live],
            ), dim=-1)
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

    header_scale_count = max(len(cursor.header.scales) for cursor in cursors)
    full_ground_truth_squared_sums = torch.tensor(
        tuple(tuple(
            cursor.header.scales[scale].squared_sum
            if scale < len(cursor.header.scales)
            else 0.0
            for scale in range(header_scale_count)
        ) for cursor in cursors),
        dtype=torch.float32,
        device=torch.device(device),
    )
    full_ground_truth_valid_counts = torch.tensor(
        tuple(tuple(
            cursor.header.scales[scale].valid_scalar_count
            if scale < len(cursor.header.scales)
            else 0
            for scale in range(header_scale_count)
        ) for cursor in cursors),
        dtype=torch.int64,
        device=torch.device(device),
    )
    document_rms = torch.tensor(
        tuple(cursor.header.document_rms for cursor in cursors),
        dtype=torch.float32,
        device=torch.device(device),
    )
    while len(packed_execution_scales) < maximum_scales:
        scale = len(packed_execution_scales)
        reference = cursors[0].batch.scales[scale]
        empty_counts = torch.zeros(
            document_count,
            dtype=torch.int64,
            device=torch.device(device),
        )
        packed_execution_scales.append(PackedSparseCoefficientScale(
            values=reference.values[:0],
            ordinals=reference.ordinals[:0],
            valid_counts=reference.valid_counts[:0],
            significant=reference.significant[:0],
            successor_masks=reference.successor_masks[:0],
            document_offsets=torch.cat((
                empty_counts.new_zeros(1),
                empty_counts.cumsum(0),
            )),
            document_row_counts=(0,) * document_count,
            document_capacities=tuple(
                cursors[document].header.scales[scale].capacity
                if scale < maximum_scales_by_document[document]
                else 0
                for document in range(document_count)
            ),
        ))
    admitted_scale_slots = torch.arange(
        len(packed_execution_scales),
        dtype=torch.int64,
        device=torch.device(device),
    )[None, :].lt(torch.tensor(
        maximum_scales_by_document,
        dtype=torch.int64,
        device=torch.device(device),
    )[:, None])
    batch_ground_truth_squared_sums = (
        full_ground_truth_squared_sums[:, :len(packed_execution_scales)]
        * admitted_scale_slots.to(torch.float32)
    )
    batch_ground_truth_valid_counts = (
        full_ground_truth_valid_counts[:, :len(packed_execution_scales)]
        * admitted_scale_slots.to(torch.int64)
    )
    coefficients = SparseMultiLODBatch(
            scales=tuple(packed_execution_scales),
            layouts=tuple(cursor.header.layout for cursor in cursors),
            document_rms=document_rms,
            ground_truth_scale_squared_sums=(
                batch_ground_truth_squared_sums
            ),
            ground_truth_scale_valid_counts=(
                batch_ground_truth_valid_counts
            ),
            relative_epsilon=cursors[0].header.relative_epsilon,
            source_parameters=tuple(
                cursor.header.source_parameters for cursor in cursors
            ),
            document_scale_counts=maximum_scales_by_document,
        )
    ground_truth_coefficients = cursors[0].batch.ground_truth_batch(
        maximum_scale_count=maximum_scales,
    )
    return SampledSparseFrontierBatch(
        execution_coefficients=coefficients,
        ground_truth_coefficients=ground_truth_coefficients,
        token_layout=None,
        trace=SparseFrontierSamplingTraceBatch(
            scale_logits=tuple(packed_logits_by_scale),
            scale_target_masks=tuple(packed_targets_by_scale),
            scale_sampled_masks=tuple(packed_samples_by_scale),
            scale_estimator_selections=tuple(packed_selections_by_scale),
            scale_estimator_probabilities=tuple(probabilities_by_scale),
            executed_rows=sum(executed_rows),
            document_scale_executed_row_counts=tuple(
                tuple(rows.row_count for rows in scales)
                for scales in execution_scales
            ),
            document_scale_ground_truth_row_counts=tuple(
                tuple(scale.row_count for scale in cursor.header.scales)
                for cursor in cursors
            ),
            document_scale_ground_truth_capacities=tuple(
                tuple(scale.capacity for scale in cursor.header.scales)
                for cursor in cursors
            ),
            document_scale_ground_truth_squared_sums=tuple(
                tuple(scale.squared_sum for scale in cursor.header.scales)
                for cursor in cursors
            ),
            document_scale_ground_truth_valid_counts=tuple(
                tuple(
                    scale.valid_scalar_count for scale in cursor.header.scales
                )
                for cursor in cursors
            ),
        ),
    )


__all__ = [
    "SampledSparseFrontier",
    "SampledSparseFrontierBatch",
    "SparseFrontierEstimator",
    "SparseFrontierEstimatorSequence",
    "SparseFrontierEstimatorStep",
    "SparseFrontierEstimatorStepResult",
    "SparseFrontierSamplingConfig",
    "SparseFrontierSamplingTrace",
    "SparseFrontierSamplingTraceBatch",
    "estimator_probability_from_perplexity",
    "sample_sparse_frontiers",
]
