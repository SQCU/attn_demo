"""Device-packed causal frontier sampling without per-document objects."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import torch

from .analytic_sparse_haar import (
    PackedSparseHaarCoefficients,
    SparseHaarScaleView,
)
from .sparse_ordered_lookup import sparse_ordered_lookup
from .sparse_frontier_sampling import (
    SampledSparseFrontierBatch,
    SparseFrontierEstimatorSequence,
    SparseFrontierSamplingConfig,
    SparseFrontierSamplingTraceBatch,
    estimator_probability_from_perplexity,
)
from .sparse_multilod import (
    PackedSparseCoefficientScale,
    SparseCoefficientTokenLayout,
    SparseMultiLODBatch,
    sparse_multilod_batch_from_packed_haar,
)


class _FrontierScale(NamedTuple):
    values: torch.Tensor
    document_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    target_masks: torch.Tensor
    execution_masks: torch.Tensor
    document_row_counts: torch.Tensor
    document_offsets: torch.Tensor
    document_capacities: torch.Tensor


class _SequenceLayout(NamedTuple):
    document_offsets: torch.Tensor
    scale_sequence_indices: tuple[torch.Tensor, ...]


def _sequence_layout(
    offsets_by_scale: tuple[torch.Tensor, ...],
    row_counts: tuple[int, ...],
) -> _SequenceLayout:
    counts = torch.stack(tuple(offsets.diff() for offsets in offsets_by_scale))
    document_counts = counts.sum(dim=0)
    document_offsets = torch.cat((
        document_counts.new_zeros(1), document_counts.cumsum(0)
    ))
    scale_prefixes = counts.cumsum(0) - counts
    documents = torch.arange(
        document_counts.shape[0],
        dtype=torch.int64,
        device=document_counts.device,
    )
    indices = []
    for scale, (offsets, row_count) in enumerate(zip(
        offsets_by_scale, row_counts, strict=True
    )):
        row_documents = torch.repeat_interleave(
            documents, counts[scale], output_size=row_count
        )
        local_rows = torch.arange(
            row_documents.shape[0],
            dtype=torch.int64,
            device=document_counts.device,
        ) - torch.repeat_interleave(
            offsets[:-1], counts[scale], output_size=row_count
        )
        indices.append(
            document_offsets.index_select(0, row_documents)
            + scale_prefixes[scale].index_select(0, row_documents)
            + local_rows
        )
    return _SequenceLayout(document_offsets, tuple(indices))


def _reorder(
    values: tuple[torch.Tensor, ...],
    indices: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    packed = torch.cat(values)
    return packed.new_empty(packed.shape).index_copy(
        0, torch.cat(indices), packed
    )


def _estimator_sequence(
    scales: tuple[_FrontierScale, ...],
    *,
    geometry_headers: torch.Tensor,
    scale_reciprocal_rms: torch.Tensor,
    log_relative_epsilon: torch.Tensor,
    scale_offset: int = 0,
    query_all: bool = False,
) -> SparseFrontierEstimatorSequence:
    """Pack the complete sampled causal prefix for one frontier decision."""

    row_counts = tuple(rows.ordinals.shape[0] for rows in scales)
    sequence_layout = _sequence_layout(
        tuple(rows.document_offsets for rows in scales), row_counts
    )
    document_offsets = sequence_layout.document_offsets
    scale_sequence_indices = sequence_layout.scale_sequence_indices
    row_groups = tuple(
        SparseHaarScaleView(
            values=rows.values,
            document_ids=rows.document_ids,
            ordinals=rows.ordinals,
            valid_counts=rows.valid_counts,
            significant=rows.significant,
            successor_masks=rows.execution_masks,
            document_offsets=rows.document_offsets,
            document_capacities=rows.document_capacities,
        )
        for rows in scales
    )
    content_counts = document_offsets.diff()
    row_count = sum(row_counts)
    positions = torch.arange(
        row_count,
        dtype=torch.int64,
        device=document_offsets.device,
    ) - torch.repeat_interleave(
        document_offsets[:-1],
        content_counts,
        output_size=row_count,
    )
    return SparseFrontierEstimatorSequence(
        row_groups=row_groups,
        row_group_sequence_indices=scale_sequence_indices,
        row_group_scales=tuple(
            range(scale_offset, scale_offset + len(scales))
        ),
        geometry_headers=geometry_headers,
        scale_ids=_reorder(
            tuple(
                torch.full_like(rows.ordinals, scale)
                for scale, rows in enumerate(scales, start=scale_offset)
            ),
            scale_sequence_indices,
        ),
        sequence_ordinals=_reorder(
            tuple(rows.ordinals for rows in scales),
            scale_sequence_indices,
        ),
        input_scales=_reorder(
            tuple(
                scale_reciprocal_rms[:, scale].index_select(
                    0, rows.document_ids
                )[:, None]
                for scale, rows in enumerate(scales, start=scale_offset)
            ),
            scale_sequence_indices,
        ),
        document_offsets=document_offsets,
        positions=positions,
        query_indices=(
            torch.arange(
                row_count,
                dtype=torch.int64,
                device=document_offsets.device,
            )
            if query_all
            else scale_sequence_indices[-1]
        ),
        conditions=(
            _reorder(
                tuple(
                    log_relative_epsilon.index_select(0, rows.document_ids)
                    for rows in scales
                ),
                scale_sequence_indices,
            )
            if query_all
            else log_relative_epsilon.index_select(
                0, scales[-1].document_ids
            )
        )[:, None],
    )


def _sample_masks(
    logits: torch.Tensor,
    temperature: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1).to(torch.uint8)
    return torch.multinomial(
        torch.softmax(logits.float() / temperature, dim=-1),
        1,
        generator=generator,
    ).squeeze(-1).to(torch.uint8)


def _gather_packed_policy_rows(
    coefficients: PackedSparseHaarCoefficients,
    scale: int,
    ordinals: torch.Tensor,
    document_ids: torch.Tensor,
) -> _FrontierScale:
    """Gather requested rows directly from one flat coefficient publication."""

    source = coefficients.scale_view(scale)
    per_cell = coefficients.channels if scale == 0 else 3 * coefficients.channels
    cell_counts = torch.div(
        coefficients.ground_truth_scale_valid_counts[:, scale],
        per_cell,
        rounding_mode="floor",
    ).index_select(0, document_ids)
    valid_counts = (
        cell_counts - ordinals * coefficients.cells_per_brick
    ).clamp(min=0, max=coefficients.cells_per_brick).mul(per_cell).to(
        torch.int32
    )
    clamped, matched = sparse_ordered_lookup(
        document_ids,
        ordinals,
        source.document_ids,
        source.ordinals,
    )
    values = source.values.new_zeros(ordinals.shape[0], source.values.shape[1])
    significant = torch.zeros_like(ordinals, dtype=torch.bool)
    successor_masks = torch.zeros_like(ordinals, dtype=torch.uint8)
    if source.ordinals.shape[0]:
        values = torch.where(
            matched[:, None], source.values.index_select(0, clamped), values
        )
        valid_counts = torch.where(
            matched,
            source.valid_counts.index_select(0, clamped),
            valid_counts,
        )
        significant = torch.where(
            matched,
            source.significant.index_select(0, clamped),
            significant,
        )
        successor_masks = torch.where(
            matched,
            source.successor_masks.index_select(0, clamped),
            successor_masks,
        )
    counts = torch.bincount(
        document_ids,
        minlength=coefficients.document_scale_counts.shape[0],
    )
    return _FrontierScale(
        values=values,
        document_ids=document_ids,
        ordinals=ordinals,
        valid_counts=valid_counts,
        significant=significant,
        target_masks=successor_masks,
        execution_masks=successor_masks,
        document_row_counts=counts,
        document_offsets=torch.cat((counts.new_zeros(1), counts.cumsum(0))),
        document_capacities=source.document_capacities,
    )


@dataclass(frozen=True, slots=True)
class SparseFrontierTensorProgram:
    """Tensor-only state for one trainer-driven causal frontier traversal."""

    coefficients: PackedSparseHaarCoefficients
    config: SparseFrontierSamplingConfig
    scale_normalization_fractional_bits: int
    maximum_scales: int
    ground_truth_coefficients: SparseMultiLODBatch
    maximum_scales_by_document: torch.Tensor
    reciprocal_rms: torch.Tensor
    geometry_headers: torch.Tensor
    log_relative_epsilon: torch.Tensor
    scale_capacities: torch.Tensor
    ground_truth_squared_sums: torch.Tensor
    ground_truth_valid_counts: torch.Tensor
    estimator_probabilities: tuple[float, ...]
    document_count: int
    target_device: torch.device
    current: _FrontierScale | None
    scale: int
    execution_scales: tuple[_FrontierScale, ...]
    targets_by_scale: tuple[torch.Tensor, ...]
    samples_by_scale: tuple[torch.Tensor, ...]
    selections_by_scale: tuple[torch.Tensor, ...]
    probabilities_by_scale: tuple[float, ...]
    counts_by_scale: tuple[torch.Tensor, ...]

    @property
    def complete(self) -> bool:
        return self.current is None


def begin_sparse_frontier(
    coefficients: PackedSparseHaarCoefficients,
    config: SparseFrontierSamplingConfig,
    *,
    estimator_perplexity: float | Sequence[float],
    scale_normalization_fractional_bits: int,
) -> SparseFrontierTensorProgram:
    """Prepare the tensor-only state preceding the first model query."""

    if config.maximum_scale_count <= 0:
        raise ValueError("frontier policy must admit at least one scale")
    maximum_scales = min(
        config.maximum_scale_count, len(coefficients.scale_ranges)
    )
    if maximum_scales <= 0:
        raise ValueError("frontier sampling requires an approximation scale")
    ground_truth_coefficients = sparse_multilod_batch_from_packed_haar(
        coefficients,
        maximum_scale_count=maximum_scales,
    )
    document_count = ground_truth_coefficients.document_count
    target_device = ground_truth_coefficients.document_rms.device
    maximum_scales_by_document = (
        ground_truth_coefficients.document_scale_counts_tensor
    )
    perplexities = (
        (float(estimator_perplexity),) * maximum_scales
        if isinstance(estimator_perplexity, int | float)
        else tuple(float(value) for value in estimator_perplexity)
    )
    if len(perplexities) < maximum_scales:
        raise ValueError("frontier policy lacks an admitted-scale perplexity")
    estimator_probabilities = tuple(
        estimator_probability_from_perplexity(
            perplexities[scale],
            category_count=config.category_count,
        )
        for scale in range(maximum_scales)
    )

    ground_truth_squared_sums = (
        ground_truth_coefficients.ground_truth_scale_squared_sums
    )
    ground_truth_valid_counts = (
        ground_truth_coefficients.ground_truth_scale_valid_counts
    )
    reciprocal_rms = torch.where(
        ground_truth_valid_counts.gt(0) & ground_truth_squared_sums.gt(0),
        (
            ground_truth_valid_counts.to(torch.float32)
            / ground_truth_squared_sums.clamp_min(
                torch.finfo(torch.float32).tiny
            )
        ).sqrt(),
        torch.ones_like(ground_truth_squared_sums),
    )
    geometry_headers = ground_truth_coefficients.field_geometry_values
    log_relative_epsilon = (
        ground_truth_coefficients.log_relative_epsilon
    )
    scale_capacities = (
        ground_truth_coefficients.document_scale_capacities_tensor
    )

    roots = coefficients.scale_view(0)
    root_counts = roots.document_offsets.diff()
    current = _FrontierScale(
        values=roots.values,
        document_ids=roots.document_ids,
        ordinals=roots.ordinals,
        valid_counts=roots.valid_counts,
        significant=roots.significant,
        target_masks=roots.successor_masks,
        execution_masks=roots.successor_masks,
        document_row_counts=root_counts,
        document_offsets=roots.document_offsets,
        document_capacities=roots.document_capacities,
    )
    program = SparseFrontierTensorProgram(
        coefficients=coefficients,
        config=config,
        scale_normalization_fractional_bits=(
            scale_normalization_fractional_bits
        ),
        maximum_scales=maximum_scales,
        ground_truth_coefficients=ground_truth_coefficients,
        maximum_scales_by_document=maximum_scales_by_document,
        reciprocal_rms=reciprocal_rms,
        geometry_headers=geometry_headers,
        log_relative_epsilon=log_relative_epsilon,
        scale_capacities=scale_capacities,
        ground_truth_squared_sums=ground_truth_squared_sums,
        ground_truth_valid_counts=ground_truth_valid_counts,
        estimator_probabilities=estimator_probabilities,
        document_count=document_count,
        target_device=target_device,
        current=current,
        scale=0,
        execution_scales=(),
        targets_by_scale=(),
        samples_by_scale=(),
        selections_by_scale=(),
        probabilities_by_scale=(),
        counts_by_scale=(),
    )
    return program


def frontier_query(
    program: SparseFrontierTensorProgram,
) -> SparseFrontierEstimatorSequence:
    """Describe the current frontier rows for one ordinary model call."""

    return _estimator_sequence(
        (program.current,),
        geometry_headers=program.geometry_headers,
        scale_reciprocal_rms=program.reciprocal_rms,
        log_relative_epsilon=program.log_relative_epsilon,
        scale_offset=program.scale,
    )


def advance_sparse_frontier(
    program: SparseFrontierTensorProgram,
    logits: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> SparseFrontierTensorProgram:
    """Apply one model decision as a pure tensor-state transition."""

    current = program.current
    scale = program.scale
    expected_shape = (
        current.ordinals.shape[0],
        program.config.category_count,
    )
    if logits.shape != expected_shape:
        raise ValueError(
            "frontier estimator returned shape "
            f"{tuple(logits.shape)}, expected {expected_shape}"
        )
    targets = current.target_masks.to(torch.uint8)
    proposed = _sample_masks(
        logits,
        program.config.sampling_temperature,
        generator,
    )
    if scale == 0:
        proposed = proposed.bitwise_and(1)
    probability = program.estimator_probabilities[scale]
    selections = torch.rand(
        logits.shape[0],
        device=logits.device,
        generator=generator,
    ).lt(probability)
    sampled = torch.where(selections, proposed, targets)
    can_advance = scale + 1 < program.maximum_scales
    child_capacities = (
        program.scale_capacities[:, scale + 1].index_select(
            0,
            current.document_ids,
        )
        if can_advance
        else torch.zeros_like(current.ordinals)
    )
    if scale == 0:
        execution_masks = sampled.bitwise_and(1) * current.ordinals.lt(
            child_capacities
        ).to(sampled.dtype)
    else:
        slots = torch.arange(4, dtype=torch.int64, device=logits.device)
        children = current.ordinals[:, None] * 4 + slots[None, :]
        valid_bits = (
            children.lt(child_capacities[:, None]).to(torch.int64)
            * (torch.ones_like(slots) << slots)[None, :]
        ).sum(dim=1)
        execution_masks = sampled.to(torch.int64).bitwise_and(
            valid_bits
        ).to(torch.uint8)
    next_current = None
    if can_advance:
        if scale == 0:
            live = execution_masks.bitwise_and(1).ne(0)
            candidates = current.ordinals[live]
            candidate_documents = current.document_ids[live]
        else:
            slots = torch.arange(4, dtype=torch.int64, device=logits.device)
            live = execution_masks[:, None].bitwise_and(
                torch.ones_like(slots)[None, :] << slots
            ).ne(0)
            candidates = (
                current.ordinals[:, None] * 4 + slots[None, :]
            )[live]
            candidate_documents = current.document_ids[:, None].expand(
                -1,
                4,
            )[live]
        gathered = _gather_packed_policy_rows(
            program.coefficients,
            scale + 1,
            candidates,
            candidate_documents,
        )
        if gathered.ordinals.shape[0] != 0:
            next_current = _FrontierScale(
                values=gathered.values,
                document_ids=gathered.document_ids,
                ordinals=gathered.ordinals,
                valid_counts=gathered.valid_counts,
                significant=gathered.significant,
                target_masks=gathered.target_masks,
                execution_masks=gathered.execution_masks,
                document_row_counts=gathered.document_row_counts,
                document_offsets=gathered.document_offsets,
                document_capacities=gathered.document_capacities,
            )
    return replace(
        program,
        current=next_current,
        scale=scale + 1,
        execution_scales=(
            *program.execution_scales,
            current._replace(execution_masks=execution_masks),
        ),
        targets_by_scale=(*program.targets_by_scale, targets),
        samples_by_scale=(*program.samples_by_scale, execution_masks),
        selections_by_scale=(*program.selections_by_scale, selections),
        probabilities_by_scale=(
            *program.probabilities_by_scale,
            probability,
        ),
        counts_by_scale=(
            *program.counts_by_scale,
            current.document_row_counts,
        ),
    )


def frontier_teacher_sequence(
    program: SparseFrontierTensorProgram,
) -> SparseFrontierEstimatorSequence:
    """Pack visited rows for the trainer's differentiable head-only call."""

    return _estimator_sequence(
        tuple(program.execution_scales),
        geometry_headers=program.geometry_headers,
        scale_reciprocal_rms=program.reciprocal_rms,
        log_relative_epsilon=program.log_relative_epsilon,
        query_all=True,
    )


def finalize_sparse_frontier(
    program: SparseFrontierTensorProgram,
    teacher_logits: torch.Tensor,
) -> SampledSparseFrontierBatch:
    """Attach model logits and materialize the sampled O(K) execution batch."""

    source_coefficients = program.coefficients
    config = program.config
    maximum_scales = program.maximum_scales
    ground_truth_coefficients = program.ground_truth_coefficients
    maximum_scales_by_document = program.maximum_scales_by_document
    geometry_headers = program.geometry_headers
    log_relative_epsilon = program.log_relative_epsilon
    scale_capacities = program.scale_capacities
    ground_truth_squared_sums = program.ground_truth_squared_sums
    ground_truth_valid_counts = program.ground_truth_valid_counts
    document_count = program.document_count
    target_device = program.target_device
    execution_scales = list(program.execution_scales)
    counts_by_scale = list(program.counts_by_scale)
    teacher_sequence = frontier_teacher_sequence(program)
    expected_teacher_shape = (
        teacher_sequence.row_count,
        config.category_count,
    )
    if teacher_logits.shape != expected_teacher_shape:
        raise ValueError(
            "frontier teacher returned shape "
            f"{tuple(teacher_logits.shape)}, expected {expected_teacher_shape}"
        )
    logits_by_scale = [
        teacher_logits.index_select(0, indices)
        for indices in teacher_sequence.row_group_sequence_indices
    ]

    while len(execution_scales) < maximum_scales:
        scale = len(execution_scales)
        reference = source_coefficients.scale_view(scale)
        counts = torch.zeros(
            document_count, dtype=torch.int64, device=target_device
        )
        execution_scales.append(_FrontierScale(
            values=reference.values[:0],
            document_ids=reference.document_ids[:0],
            ordinals=reference.ordinals[:0],
            valid_counts=reference.valid_counts[:0],
            significant=reference.significant[:0],
            target_masks=reference.successor_masks[:0],
            execution_masks=reference.successor_masks[:0],
            document_row_counts=counts,
            document_offsets=torch.cat((counts.new_zeros(1), counts.cumsum(0))),
            document_capacities=reference.document_capacities,
        ))
        counts_by_scale.append(counts)
    sequence_layout = _sequence_layout(
        tuple(rows.document_offsets for rows in execution_scales),
        tuple(rows.ordinals.shape[0] for rows in execution_scales),
    )
    content_document_offsets = sequence_layout.document_offsets
    scale_sequence_indices = sequence_layout.scale_sequence_indices
    count_rows = torch.stack(tuple(counts_by_scale)).transpose(0, 1)
    packed_scales = tuple(
        PackedSparseCoefficientScale(
            values=rows.values,
            ordinals=rows.ordinals,
            valid_counts=rows.valid_counts,
            significant=rows.significant,
            # Keep the predictor label distinct from the sampled execution
            # route.  A visited row always retains its corpus successor mask.
            successor_masks=rows.target_masks,
            document_offsets=rows.document_offsets,
            document_capacities=(
                ground_truth_coefficients.scales[scale]
                .document_capacities
            ),
        )
        for scale, rows in enumerate(execution_scales)
    )
    coefficients = SparseMultiLODBatch(
        scales=packed_scales,
        document_rms=ground_truth_coefficients.document_rms,
        ground_truth_scale_squared_sums=ground_truth_squared_sums,
        ground_truth_scale_valid_counts=ground_truth_valid_counts,
        relative_epsilon=ground_truth_coefficients.relative_epsilon,
        document_scale_capacities_tensor=scale_capacities,
        document_scale_counts_tensor=(
            ground_truth_coefficients.document_scale_counts_tensor
        ),
        field_geometry_values=geometry_headers,
        coefficient_layout_geometry=(
            ground_truth_coefficients.coefficient_layout_geometry
        ),
        log_relative_epsilon=log_relative_epsilon,
    )
    token_square_sums = coefficients.ground_truth_scale_squared_sums
    token_valid_sums = coefficients.ground_truth_scale_valid_counts.to(
        token_square_sums.dtype
    )
    token_reciprocal_rms = (
        token_square_sums / token_valid_sums.clamp_min(1.0)
    ).sqrt().clamp_min(
        torch.finfo(token_square_sums.dtype).tiny
    ).reciprocal()
    token_reciprocal_rms = torch.where(
        token_valid_sums.gt(0),
        token_reciprocal_rms,
        torch.ones_like(token_reciprocal_rms),
    )
    quantization = 1 << program.scale_normalization_fractional_bits
    quantized_reciprocal_rms = torch.exp2(
        torch.round(token_reciprocal_rms.log2() * quantization)
        / quantization
    )
    token_layout = SparseCoefficientTokenLayout(
        content_document_offsets=content_document_offsets,
        scale_sequence_indices=scale_sequence_indices,
        scale_input_scales=tuple(
            quantized_reciprocal_rms[:, scale].index_select(
                0, rows.document_ids
            )[:, None]
            for scale, rows in enumerate(execution_scales)
        ),
        document_scale_input_scales=quantized_reciprocal_rms,
        sequence_scale_ids=_reorder(
            tuple(
                torch.full(
                    (rows.ordinals.shape[0],),
                    scale,
                    dtype=torch.int64,
                    device=rows.ordinals.device,
                )
                for scale, rows in enumerate(execution_scales)
            ),
            scale_sequence_indices,
        ),
        sequence_ordinals=_reorder(
            tuple(rows.ordinals for rows in execution_scales),
            scale_sequence_indices,
        ),
    )
    return SampledSparseFrontierBatch(
        execution_coefficients=coefficients,
        ground_truth_coefficients=ground_truth_coefficients,
        token_layout=token_layout,
        trace=SparseFrontierSamplingTraceBatch(
            scale_logits=tuple(logits_by_scale),
            scale_target_masks=tuple(program.targets_by_scale),
            scale_sampled_masks=tuple(program.samples_by_scale),
            scale_estimator_selections=tuple(program.selections_by_scale),
            scale_estimator_probabilities=tuple(program.probabilities_by_scale),
            executed_rows=sum(
                rows.ordinals.shape[0] for rows in execution_scales
            ),
            document_scale_executed_row_counts=count_rows,
            document_scale_ground_truth_row_counts=torch.stack(tuple(
                scale.document_row_counts
                for scale in ground_truth_coefficients.scales
            )).transpose(0, 1),
            document_scale_ground_truth_capacities=scale_capacities,
            document_scale_ground_truth_squared_sums=(
                ground_truth_squared_sums
            ),
            document_scale_ground_truth_valid_counts=(
                ground_truth_valid_counts
            ),
        ),
    )


__all__ = [
    "SparseFrontierTensorProgram",
    "advance_sparse_frontier",
    "begin_sparse_frontier",
    "finalize_sparse_frontier",
    "frontier_query",
    "frontier_teacher_sequence",
]
