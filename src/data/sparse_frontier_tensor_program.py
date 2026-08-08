"""Device-packed causal frontier sampling without per-document objects."""

from collections.abc import Sequence
from typing import NamedTuple
import math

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
    for scale, offsets in enumerate(offsets_by_scale):
        row_documents = torch.repeat_interleave(documents, counts[scale])
        local_rows = torch.arange(
            row_documents.shape[0],
            dtype=torch.int64,
            device=document_counts.device,
        ) - torch.repeat_interleave(offsets[:-1], counts[scale])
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


def _active_prefix(
    scales: tuple[_FrontierScale, ...],
    active_documents: torch.Tensor,
    document_count: int,
) -> tuple[_FrontierScale, ...]:
    """Select whole active document segments using only device tensors."""

    document_map = torch.full(
        (document_count,),
        -1,
        dtype=torch.int64,
        device=active_documents.device,
    ).index_copy(
        0,
        active_documents,
        torch.arange(
            active_documents.shape[0],
            dtype=torch.int64,
            device=active_documents.device,
        ),
    )
    selected = []
    for rows in scales:
        local_documents = document_map.index_select(0, rows.document_ids)
        live = local_documents.ge(0)
        local_documents = local_documents[live]
        counts = torch.bincount(
            local_documents, minlength=active_documents.shape[0]
        )
        selected.append(_FrontierScale(
            values=rows.values[live],
            document_ids=local_documents,
            ordinals=rows.ordinals[live],
            valid_counts=rows.valid_counts[live],
            significant=rows.significant[live],
            target_masks=rows.target_masks[live],
            execution_masks=rows.execution_masks[live],
            document_row_counts=counts,
            document_offsets=torch.cat((
                counts.new_zeros(1), counts.cumsum(0)
            )),
        ))
    return tuple(selected)


def _estimator_sequence(
    scales: tuple[_FrontierScale, ...],
    *,
    geometry_headers: torch.Tensor,
    scale_reciprocal_rms: torch.Tensor,
    log_relative_epsilon: torch.Tensor,
    document_count: int,
    query_all: bool = False,
) -> SparseFrontierEstimatorSequence:
    current = scales[-1]
    active_documents = (
        torch.arange(
            document_count,
            dtype=torch.int64,
            device=current.document_ids.device,
        )
        if query_all
        else torch.unique_consecutive(current.document_ids)
    )
    prefix = _active_prefix(scales, active_documents, document_count)
    offsets = tuple(rows.document_offsets for rows in prefix)
    document_offsets, sequence_indices = _sequence_layout(offsets)
    row_groups = []
    input_scales = []
    scale_ids = []
    for scale, rows in enumerate(prefix):
        global_documents = active_documents.index_select(0, rows.document_ids)
        input_scale = scale_reciprocal_rms[
            global_documents, scale
        ][:, None]
        input_scales.append(input_scale)
        scale_ids.append(torch.full(
            (rows.ordinals.shape[0],),
            scale,
            dtype=torch.int64,
            device=rows.ordinals.device,
        ))
        row_groups.append(SparseCoefficientRows(
            values=rows.values,
            ordinals=rows.ordinals,
            valid_counts=rows.valid_counts,
            significant=rows.significant,
            successor_masks=rows.execution_masks,
            capacity=0,
        ))
    counts = document_offsets.diff()
    positions = torch.arange(
        document_offsets[-1],
        dtype=torch.int64,
        device=document_offsets.device,
    ) - torch.repeat_interleave(
        document_offsets[:-1],
        counts,
        output_size=document_offsets[-1],
    )
    query_indices = (
        torch.arange(
            positions.shape[0],
            dtype=torch.int64,
            device=positions.device,
        )
        if query_all
        else sequence_indices[-1]
    )
    query_document_ids = torch.repeat_interleave(
        torch.arange(
            active_documents.shape[0],
            dtype=torch.int64,
            device=document_offsets.device,
        ),
        counts,
        output_size=positions.shape[0],
    )
    return SparseFrontierEstimatorSequence(
        row_groups=tuple(row_groups),
        row_group_sequence_indices=sequence_indices,
        row_group_scales=tuple(range(len(prefix))),
        geometry_headers=geometry_headers.index_select(0, active_documents),
        scale_ids=_reorder(tuple(scale_ids), sequence_indices),
        sequence_ordinals=_reorder(
            tuple(rows.ordinals for rows in prefix), sequence_indices
        ),
        input_scales=_reorder(tuple(input_scales), sequence_indices),
        document_offsets=document_offsets,
        positions=positions,
        query_indices=query_indices,
        conditions=(
            log_relative_epsilon.index_select(
                0,
                active_documents.index_select(0, query_document_ids),
            )[:, None]
            if query_all
            else log_relative_epsilon.index_select(
                0, current.document_ids
            )[:, None]
        ),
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
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> SampledSparseFrontierBatch:
    """Run A as one ragged tensor program, with no document object hot loop."""

    headers = resident.headers
    document_count = len(headers)
    target_device = torch.device(device)
    maximum_scales_by_document = tuple(
        min(config.maximum_scale_count, len(header.scales))
        for header in headers
    )
    maximum_scales = max(maximum_scales_by_document)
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

    header_scale_count = max(len(header.scales) for header in headers)
    ground_truth_squared_sums = torch.tensor(tuple(tuple(
        header.scales[scale].squared_sum
        if scale < len(header.scales) else 0.0
        for scale in range(header_scale_count)
    ) for header in headers), dtype=torch.float32, device=target_device)
    ground_truth_valid_counts = torch.tensor(tuple(tuple(
        header.scales[scale].valid_scalar_count
        if scale < len(header.scales) else 0
        for scale in range(header_scale_count)
    ) for header in headers), dtype=torch.int64, device=target_device)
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
    geometry_headers = torch.tensor(tuple((
        header.layout.height,
        header.layout.width,
        header.layout.levels,
        header.layout.cells_per_brick,
        len(header.scales),
    ) for header in headers), dtype=torch.float32, device=target_device)
    log_relative_epsilon = torch.tensor(
        tuple(math.log(header.relative_epsilon) for header in headers),
        dtype=torch.float32,
        device=target_device,
    )
    scale_capacities = torch.tensor(tuple(tuple(
        header.scales[scale].capacity if scale < len(header.scales) else 0
        for scale in range(header_scale_count)
    ) for header in headers), dtype=torch.int64, device=target_device)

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

    if not any(estimator_probabilities):
        execution_scales = []
        for scale, resident_scale in enumerate(
            resident.scales[:maximum_scales]
        ):
            counts = torch.bincount(
                resident_scale.document_ids,
                minlength=document_count,
            )
            execution_scales.append(_FrontierScale(
                values=resident_scale.values,
                document_ids=resident_scale.document_ids,
                ordinals=resident_scale.ordinals,
                valid_counts=resident_scale.valid_counts,
                significant=resident_scale.significant,
                target_masks=resident_scale.successor_masks,
                execution_masks=resident_scale.successor_masks,
                document_row_counts=counts,
                document_offsets=torch.cat((
                    counts.new_zeros(1),
                    counts.cumsum(0),
                )),
            ))
        sequence = _estimator_sequence(
            tuple(execution_scales),
            geometry_headers=geometry_headers,
            scale_reciprocal_rms=reciprocal_rms,
            log_relative_epsilon=log_relative_epsilon,
            document_count=document_count,
            query_all=True,
        )
        packed_logits = estimator(sequence)
        for rows, indices, probability in zip(
            execution_scales,
            sequence.row_group_sequence_indices,
            estimator_probabilities,
            strict=True,
        ):
            logits_by_scale.append(packed_logits.index_select(0, indices))
            targets_by_scale.append(rows.target_masks)
            samples_by_scale.append(rows.execution_masks)
            selections_by_scale.append(torch.zeros(
                rows.ordinals.shape[0],
                dtype=torch.bool,
                device=rows.ordinals.device,
            ))
            probabilities_by_scale.append(probability)
            counts_by_scale.append(rows.document_row_counts)

    for scale in range(maximum_scales if any(estimator_probabilities) else 0):
        if current.ordinals.shape[0] == 0:
            break
        sequence = _estimator_sequence(
            (*execution_scales, current),
            geometry_headers=geometry_headers,
            scale_reciprocal_rms=reciprocal_rms,
            log_relative_epsilon=log_relative_epsilon,
            document_count=document_count,
        )
        logits = estimator(sequence)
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
        logits_by_scale.append(logits)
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
        tuple(rows.document_offsets for rows in execution_scales)
    )
    count_rows = torch.stack(tuple(counts_by_scale)).transpose(0, 1).tolist()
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
            document_row_counts=tuple(
                int(count_rows[document][scale])
                for document in range(document_count)
            ),
            document_capacities=tuple(
                headers[document].scales[scale].capacity
                if scale < len(headers[document].scales) else 0
                for document in range(document_count)
            ),
        )
        for scale, rows in enumerate(execution_scales)
    )
    admitted_scale_counts = maximum_scales_by_document
    admitted = torch.arange(
        len(packed_scales), dtype=torch.int64, device=target_device
    )[None, :].lt(torch.tensor(
        admitted_scale_counts, dtype=torch.int64, device=target_device
    )[:, None])
    coefficients = SparseMultiLODBatch(
        scales=packed_scales,
        layouts=tuple(header.layout for header in headers),
        document_rms=torch.tensor(
            tuple(header.document_rms for header in headers),
            dtype=torch.float32,
            device=target_device,
        ),
        ground_truth_scale_squared_sums=(
            ground_truth_squared_sums[:, :len(packed_scales)]
            * admitted.to(torch.float32)
        ),
        ground_truth_scale_valid_counts=(
            ground_truth_valid_counts[:, :len(packed_scales)]
            * admitted.to(torch.int64)
        ),
        relative_epsilon=headers[0].relative_epsilon,
        source_parameters=tuple(header.source_parameters for header in headers),
        document_scale_counts=admitted_scale_counts,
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
    ground_truth_coefficients = resident.ground_truth_batch(
        maximum_scale_count=maximum_scales,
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
            executed_rows=sum(sum(row) for row in count_rows),
            document_scale_executed_row_counts=tuple(
                tuple(int(value) for value in row) for row in count_rows
            ),
            document_scale_ground_truth_row_counts=tuple(tuple(
                scale.row_count for scale in header.scales
            ) for header in headers),
            document_scale_ground_truth_capacities=tuple(tuple(
                scale.capacity for scale in header.scales
            ) for header in headers),
            document_scale_ground_truth_squared_sums=tuple(tuple(
                scale.squared_sum for scale in header.scales
            ) for header in headers),
            document_scale_ground_truth_valid_counts=tuple(tuple(
                scale.valid_scalar_count for scale in header.scales
            ) for header in headers),
        ),
    )


__all__ = ["sample_sparse_frontier_tensor_program"]
