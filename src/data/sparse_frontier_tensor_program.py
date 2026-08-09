"""Device-packed causal frontier sampling without per-document objects."""

from collections.abc import Sequence
from typing import NamedTuple

import torch

from .sparse_coefficient_store import SparseResidentCoefficientBatch
from .sparse_frontier_sampling import (
    SampledSparseFrontierBatch,
    SparseFrontierEstimator,
    SparseFrontierEstimatorSequence,
    SparseFrontierSamplingConfig,
    SparseFrontierSamplingTraceBatch,
    estimator_probability_from_perplexity,
)
from .sparse_multilod import (
    PackedSparseCoefficientScale,
    SparseCoefficientTokenLayout,
    SparseCoefficientRows,
    SparseMultiLODBatch,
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


def _sequence_layout(
    offsets_by_scale: tuple[torch.Tensor, ...],
    row_counts: tuple[int, ...],
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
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
    return document_offsets, tuple(indices)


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
    document_offsets, scale_sequence_indices = _sequence_layout(
        tuple(rows.document_offsets for rows in scales), row_counts
    )
    row_groups = tuple(
        SparseCoefficientRows(
            values=rows.values,
            ordinals=rows.ordinals,
            valid_counts=rows.valid_counts,
            significant=rows.significant,
            successor_masks=rows.execution_masks,
            capacity=0,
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


def sample_sparse_frontier_tensor_program(
    resident: SparseResidentCoefficientBatch,
    estimator: SparseFrontierEstimator,
    config: SparseFrontierSamplingConfig,
    *,
    estimator_perplexity: float | Sequence[float],
    scale_normalization_fractional_bits: int,
    generator: torch.Generator | None = None,
) -> SampledSparseFrontierBatch:
    """Run A as one ragged tensor program, with no document object hot loop."""

    if config.maximum_scale_count <= 0:
        raise ValueError("frontier policy must admit at least one scale")
    if not resident.headers or not resident.scales:
        raise ValueError("frontier sampling requires resident source rows")
    maximum_scales = min(config.maximum_scale_count, len(resident.scales))
    ground_truth_coefficients = resident.ground_truth_batch(
        maximum_scale_count=maximum_scales,
    )
    document_count = ground_truth_coefficients.document_count
    target_device = ground_truth_coefficients.document_rms.device
    maximum_scales_by_document = (
        ground_truth_coefficients.document_scale_counts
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

    roots = resident.scales[0]
    root_counts = torch.bincount(
        roots.document_ids,
        minlength=document_count,
    )
    current = _FrontierScale(
        values=roots.values,
        document_ids=roots.document_ids,
        ordinals=roots.ordinals,
        valid_counts=roots.valid_counts,
        significant=roots.significant,
        target_masks=roots.successor_masks,
        execution_masks=roots.successor_masks,
        document_row_counts=root_counts,
        document_offsets=torch.cat((
            root_counts.new_zeros(1), root_counts.cumsum(0)
        )),
    )
    execution_scales = []
    logits_by_scale = []
    targets_by_scale = []
    samples_by_scale = []
    selections_by_scale = []
    probabilities_by_scale = []
    counts_by_scale = []
    estimator_state = None

    for scale in range(maximum_scales):
        if current.ordinals.shape[0] == 0:
            break
        sequence = _estimator_sequence(
            (current,),
            geometry_headers=geometry_headers,
            scale_reciprocal_rms=reciprocal_rms,
            log_relative_epsilon=log_relative_epsilon,
            scale_offset=scale,
        )
        estimator_step = (
            estimator.prefill(sequence)
            if estimator_state is None
            else estimator.append(sequence, estimator_state)
        )
        logits = estimator_step.logits
        expected_shape = (current.ordinals.shape[0], config.category_count)
        if logits.shape != expected_shape:
            raise ValueError(
                "frontier estimator returned shape "
                f"{tuple(logits.shape)}, expected {expected_shape}"
            )
        estimator_state = estimator_step.state
        targets = current.target_masks.to(torch.uint8)
        proposed = _sample_masks(
            logits, config.sampling_temperature, generator
        )
        if scale == 0:
            proposed = proposed.bitwise_and(1)
        probability = estimator_probabilities[scale]
        selections = torch.rand(
            logits.shape[0], device=logits.device, generator=generator
        ).lt(probability)
        sampled = torch.where(selections, proposed, targets)
        can_advance = scale + 1 < maximum_scales
        child_capacities = (
            scale_capacities[:, scale + 1].index_select(
                0, current.document_ids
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
        executed = current._replace(execution_masks=execution_masks)
        execution_scales.append(executed)
        targets_by_scale.append(targets)
        samples_by_scale.append(execution_masks)
        selections_by_scale.append(selections)
        probabilities_by_scale.append(probability)
        counts_by_scale.append(current.document_row_counts)
        if not can_advance:
            break
        if scale == 0:
            live = execution_masks.bitwise_and(1).ne(0)
            candidates = current.ordinals[live]
            candidate_documents = current.document_ids[live]
        else:
            slots = torch.arange(4, dtype=torch.int64, device=logits.device)
            live = execution_masks[:, None].bitwise_and(
                torch.ones_like(slots)[None, :] << slots
            ).ne(0)
            candidates = (current.ordinals[:, None] * 4 + slots[None, :])[live]
            candidate_documents = current.document_ids[:, None].expand(
                -1, 4
            )[live]
        gathered = resident.gather_packed_policy_rows(
            scale + 1, candidates, candidate_documents
        )
        current = _FrontierScale(
            values=gathered.values,
            document_ids=gathered.document_ids,
            ordinals=gathered.ordinals,
            valid_counts=gathered.valid_counts,
            significant=gathered.significant,
            target_masks=gathered.successor_masks,
            execution_masks=gathered.successor_masks,
            document_row_counts=gathered.document_row_counts,
            document_offsets=gathered.document_offsets,
        )

    teacher_sequence = _estimator_sequence(
        tuple(execution_scales),
        geometry_headers=geometry_headers,
        scale_reciprocal_rms=reciprocal_rms,
        log_relative_epsilon=log_relative_epsilon,
        query_all=True,
    )
    teacher_logits = estimator.teacher(teacher_sequence)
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
        reference = resident.scales[scale]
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
        ))
        counts_by_scale.append(counts)
    content_document_offsets, scale_sequence_indices = _sequence_layout(
        tuple(rows.document_offsets for rows in execution_scales),
        tuple(rows.ordinals.shape[0] for rows in execution_scales),
    )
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
        layouts=ground_truth_coefficients.layouts,
        document_rms=ground_truth_coefficients.document_rms,
        ground_truth_scale_squared_sums=ground_truth_squared_sums,
        ground_truth_scale_valid_counts=ground_truth_valid_counts,
        relative_epsilon=ground_truth_coefficients.relative_epsilon,
        source_parameters=ground_truth_coefficients.source_parameters,
        document_scale_counts=maximum_scales_by_document,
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
    quantization = 1 << scale_normalization_fractional_bits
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
            scale_target_masks=tuple(targets_by_scale),
            scale_sampled_masks=tuple(samples_by_scale),
            scale_estimator_selections=tuple(selections_by_scale),
            scale_estimator_probabilities=tuple(probabilities_by_scale),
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


__all__ = ["sample_sparse_frontier_tensor_program"]
