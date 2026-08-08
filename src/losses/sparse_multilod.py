"""Coefficient-native objectives for exact row-sparse multi-LOD SIT."""

from collections.abc import Mapping
from typing import NamedTuple

import torch
import torch.nn.functional as functional

from src.data.sparse_frontier_sampling import SparseFrontierSamplingTraceBatch
from src.data.sparse_ordered_lookup import sparse_ordered_lookup
from src.data.sparse_tree_statistics import (
    SparseTreeLaw,
    combine_sparse_tree_laws,
    sparse_tree_law_from_packed_rows,
)
from .spectral_support_preserving import support_preserving_prefix_losses


class SparseMultiLODLosses(NamedTuple):
    """Losses reduced over retained rows, never over dense geometry."""

    total: torch.Tensor
    coefficient: torch.Tensor
    coefficient_by_scale: torch.Tensor
    counterfactual_codec_route_nll: torch.Tensor
    counterfactual_codec_route_accuracy: torch.Tensor
    visited_public_policy_route_nll: torch.Tensor
    visited_public_policy_route_accuracy: torch.Tensor
    counterfactual_codec_route_missed_support_nll: torch.Tensor
    counterfactual_codec_route_excess_support_nll: torch.Tensor
    visited_public_policy_route_missed_support_nll: torch.Tensor
    visited_public_policy_route_excess_support_nll: torch.Tensor
    counterfactual_codec_energy_weighted_missed_support_nll: torch.Tensor
    visited_public_policy_energy_weighted_missed_support_nll: torch.Tensor
    a_sampled_support_false_negative_fraction: torch.Tensor
    executed_excess_to_a_sampled_target_fraction: torch.Tensor
    executed_to_a_sampled_target_row_ratio: torch.Tensor
    metadata_rvq_fit: torch.Tensor
    route_rvq_fit: torch.Tensor
    support_prefix: torch.Tensor
    support_band_relative: torch.Tensor
    support_inactive_leakage: torch.Tensor


class SparseFrontierLosses(NamedTuple):
    """Causal ε-ZTC estimator quality over only visited frontier rows."""

    nll: torch.Tensor
    perplexity: torch.Tensor
    perplexity_by_scale: torch.Tensor
    accuracy: torch.Tensor
    predicted_live_fraction: torch.Tensor
    target_live_fraction: torch.Tensor
    estimator_selection_fraction: torch.Tensor
    mask_distribution_js: torch.Tensor
    row_count: int


class SparseReconstructionTreeStatistics(NamedTuple):
    """Decoded and GT sparse-tree laws without a dense support field."""

    target_scale_row_counts: torch.Tensor
    reconstructed_scale_row_counts: torch.Tensor
    scale_row_distribution_js: torch.Tensor
    reconstructed_to_target_row_ratio: torch.Tensor
    successor_mask_distribution_js: torch.Tensor
    successor_mask_accuracy: torch.Tensor
    target_successor_mask_counts: torch.Tensor
    reconstructed_successor_mask_counts: torch.Tensor
    successor_mask_correct_count: torch.Tensor
    successor_mask_row_count: torch.Tensor
    executed_law: SparseTreeLaw
    decoded_coefficient_law: SparseTreeLaw


def _categorical_js(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left_probability = left / left.sum().clamp_min(1.0)
    right_probability = right / right.sum().clamp_min(1.0)
    midpoint = (left_probability + right_probability) * 0.5
    return 0.5 * (
        (
            left_probability
            * (
                left_probability.clamp_min(1.0e-12).log()
                - midpoint.clamp_min(1.0e-12).log()
            )
        ).sum()
        + (
            right_probability
            * (
                right_probability.clamp_min(1.0e-12).log()
                - midpoint.clamp_min(1.0e-12).log()
            )
        ).sum()
    )


def sparse_frontier_losses(
    trace: SparseFrontierSamplingTraceBatch,
    *,
    accumulation_dtype: torch.dtype = torch.float32,
) -> SparseFrontierLosses:
    logits = torch.cat(trace.scale_logits).to(accumulation_dtype)
    targets = torch.cat(trace.scale_target_masks).to(torch.int64)
    selections = torch.cat(trace.scale_estimator_selections)
    nll = functional.cross_entropy(logits, targets)
    perplexity_by_scale = torch.stack(tuple(
        functional.cross_entropy(
            logits_by_scale.to(accumulation_dtype),
            targets_by_scale.to(torch.int64),
        ).exp()
        for logits_by_scale, targets_by_scale in zip(
            trace.scale_logits,
            trace.scale_target_masks,
            strict=True,
        )
    ))
    predicted = logits.argmax(dim=-1)
    target_counts = torch.bincount(targets, minlength=16).to(torch.float32)
    predicted_counts = torch.bincount(predicted, minlength=16).to(torch.float32)
    return SparseFrontierLosses(
        nll=nll,
        perplexity=nll.exp(),
        perplexity_by_scale=perplexity_by_scale,
        accuracy=predicted.eq(targets).to(torch.float32).mean(),
        predicted_live_fraction=predicted.ne(0).to(torch.float32).mean(),
        target_live_fraction=targets.ne(0).to(torch.float32).mean(),
        estimator_selection_fraction=selections.to(torch.float32).mean(),
        mask_distribution_js=_categorical_js(predicted_counts, target_counts),
        row_count=targets.shape[0],
    )


def sparse_reconstruction_tree_statistics(
    decoding,
    prepared,
    on_policy_targets,
) -> SparseReconstructionTreeStatistics:
    """Measure the learned B execution against its sampled sparse target."""

    coefficients = prepared.coefficients
    scale_count = max(
        len(decoding.scale_values),
        len(coefficients.scales),
    )

    target_scale_counts = torch.zeros(
        scale_count,
        dtype=torch.float32,
        device=decoding.scale_values[0].device,
    )
    target_scale_counts[: len(coefficients.scales)] = target_scale_counts.new_tensor(
        tuple(rows.row_count for rows in coefficients.scales)
    )
    reconstructed_scale_counts = target_scale_counts.new_zeros(scale_count)
    execution_active = (
        decoding.scale_active
        if decoding.scale_active
        else tuple(
            torch.ones(values.shape[0], dtype=torch.bool, device=values.device)
            for values in decoding.scale_values
        )
    )
    reconstructed_scale_counts[: len(decoding.scale_values)] = torch.stack(
        tuple(active.to(torch.float32).sum() for active in execution_active)
    )
    target_masks = torch.cat(tuple(
        rows.successor_masks for rows in coefficients.scales
    )).to(torch.int64)
    predicted_masks = torch.cat(
        decoding.scale_successor_masks
    ).to(torch.int64)
    predicted_active = torch.cat(execution_active)
    target_mask_counts = torch.bincount(
        target_masks,
        minlength=16,
    ).to(torch.float32)
    predicted_mask_counts = torch.bincount(
        predicted_masks,
        weights=predicted_active.to(torch.float32),
        minlength=16,
    )
    correct = target_scale_counts.new_zeros(())
    comparison_rows = torch.zeros(
        (), dtype=torch.int64, device=target_scale_counts.device
    )
    document_count = coefficients.document_count
    reference_offsets = coefficients.scales[0].document_offsets
    for scale in range(scale_count):
        if scale < len(decoding.scale_ordinals):
            predicted_ordinals = decoding.scale_ordinals[scale]
            predicted_offsets = decoding.scale_document_offsets[scale]
            predicted_scale_masks = decoding.scale_successor_masks[scale]
            active = execution_active[scale]
        else:
            predicted_ordinals = coefficients.scales[scale].ordinals[:0]
            predicted_offsets = reference_offsets.new_zeros(document_count + 1)
            predicted_scale_masks = coefficients.scales[
                scale
            ].successor_masks[:0]
            active = predicted_ordinals.new_zeros(0, dtype=torch.bool)
        if scale < len(coefficients.scales):
            rows = coefficients.scales[scale]
            target_ordinals = rows.ordinals
            target_offsets = rows.document_offsets
            target_scale_masks = rows.successor_masks
        else:
            target_ordinals = predicted_ordinals[:0]
            target_offsets = reference_offsets.new_zeros(document_count + 1)
            target_scale_masks = predicted_scale_masks[:0]
        capacity_offsets = predicted_offsets.clone()
        capacity_offsets[-1].fill_(predicted_ordinals.shape[0])
        predicted_documents = _row_document_ids(
            capacity_offsets, predicted_ordinals.shape[0]
        )
        target_documents = _row_document_ids(
            target_offsets, target_ordinals.shape[0]
        )
        if target_ordinals.shape[0] == 0:
            matched = torch.zeros_like(
                predicted_ordinals, dtype=torch.bool
            )
        else:
            target_positions, matched = sparse_ordered_lookup(
                predicted_documents,
                predicted_ordinals,
                target_documents,
                target_ordinals,
            )
            correct.add_(
                (
                    predicted_scale_masks.eq(
                        target_scale_masks.index_select(
                            0, target_positions.clamp_min(0)
                        )
                    )
                    & matched
                    & active
                ).to(torch.float32).sum()
            )
        comparison_rows.add_(
            active.sum()
            + target_ordinals.shape[0]
            - (matched & active).sum()
        )
    executed_live = execution_active
    direct_significance = []
    capacity_document_offsets = []
    for values, offsets, valid_counts, active in zip(
        decoding.scale_values,
        decoding.scale_document_offsets,
        on_policy_targets.scale_valid_counts[: len(decoding.scale_values)],
        execution_active,
        strict=True,
    ):
        capacity_offsets = offsets.clone()
        capacity_offsets[-1].fill_(values.shape[0])
        capacity_document_offsets.append(capacity_offsets)
        document_ids = _row_document_ids(capacity_offsets, values.shape[0])
        thresholds = (
            coefficients.document_rms.to(values.device)
            * coefficients.relative_epsilon
        ).index_select(0, document_ids)
        coordinates = torch.arange(
            values.shape[-1],
            dtype=torch.int64,
            device=values.device,
        )
        valid = coordinates[None, :].lt(valid_counts[:, None])
        magnitude = torch.where(
            valid,
            values.float().abs(),
            torch.zeros((), dtype=torch.float32, device=values.device),
        ).amax(dim=-1)
        direct_significance.append(magnitude.gt(thresholds) & active)
    decoded_masks = [
        torch.zeros_like(masks, dtype=torch.uint8)
        for masks in decoding.scale_successor_masks
    ]
    decoded_live = list(direct_significance)
    for parent_scale in reversed(range(len(decoded_live) - 1)):
        parent_ordinals = decoding.scale_ordinals[parent_scale]
        parent_offsets = capacity_document_offsets[parent_scale]
        child_ordinals = decoding.scale_ordinals[parent_scale + 1]
        child_offsets = capacity_document_offsets[parent_scale + 1]
        parent_documents = _row_document_ids(
            parent_offsets, parent_ordinals.shape[0]
        )
        child_documents = _row_document_ids(
            child_offsets, child_ordinals.shape[0]
        )
        child_is_live = decoded_live[parent_scale + 1]
        if parent_scale == 0:
            destinations = child_ordinals
            bits = child_is_live.to(torch.int64)
        else:
            destinations = child_ordinals.bitwise_right_shift(2)
            bits = child_is_live.to(torch.int64) << (
                child_ordinals.bitwise_and(3)
            )
        if parent_ordinals.shape[0] == 0:
            mask = decoded_masks[parent_scale].to(torch.int64)
        else:
            parent_positions, matched = sparse_ordered_lookup(
                child_documents,
                destinations,
                parent_documents,
                parent_ordinals,
            )
            mask = decoded_masks[parent_scale].to(torch.int64).index_add(
                0,
                parent_positions.clamp_min(0),
                bits * matched.to(bits.dtype),
            )
        decoded_masks[parent_scale] = mask.to(torch.uint8)
        decoded_live[parent_scale] = (
            direct_significance[parent_scale] | mask.ne(0)
        )
    return SparseReconstructionTreeStatistics(
        target_scale_row_counts=target_scale_counts,
        reconstructed_scale_row_counts=reconstructed_scale_counts,
        scale_row_distribution_js=_categorical_js(
            reconstructed_scale_counts,
            target_scale_counts,
        ),
        reconstructed_to_target_row_ratio=(
            reconstructed_scale_counts.sum()
            / target_scale_counts.sum().clamp_min(1.0)
        ),
        successor_mask_distribution_js=_categorical_js(
            predicted_mask_counts,
            target_mask_counts,
        ),
        successor_mask_accuracy=(
            correct / comparison_rows.clamp_min(1).to(correct.dtype)
        ),
        target_successor_mask_counts=target_mask_counts,
        reconstructed_successor_mask_counts=predicted_mask_counts,
        successor_mask_correct_count=correct,
        successor_mask_row_count=comparison_rows,
        executed_law=sparse_tree_law_from_packed_rows(
            scale_document_offsets=capacity_document_offsets,
            scale_live_rows=executed_live,
            scale_successor_masks=decoding.scale_successor_masks,
        ),
        decoded_coefficient_law=sparse_tree_law_from_packed_rows(
            scale_document_offsets=capacity_document_offsets,
            scale_live_rows=decoded_live,
            scale_successor_masks=decoded_masks,
        ),
    )


def combine_sparse_reconstruction_tree_statistics(
    statistics: tuple[SparseReconstructionTreeStatistics, ...],
) -> SparseReconstructionTreeStatistics:
    """Combine token-bounded microbatches into one exact update statistic."""

    if not statistics:
        raise ValueError("at least one sparse reconstruction statistic is required")
    scale_count = max(
        value.target_scale_row_counts.shape[0] for value in statistics
    )
    target_scale_counts = statistics[0].target_scale_row_counts.new_zeros(
        scale_count
    )
    reconstructed_scale_counts = target_scale_counts.clone()
    for value in statistics:
        target_scale_counts[: value.target_scale_row_counts.shape[0]].add_(
            value.target_scale_row_counts
        )
        reconstructed_scale_counts[
            : value.reconstructed_scale_row_counts.shape[0]
        ].add_(value.reconstructed_scale_row_counts)
    target_mask_counts = torch.stack(tuple(
        value.target_successor_mask_counts for value in statistics
    )).sum(dim=0)
    reconstructed_mask_counts = torch.stack(tuple(
        value.reconstructed_successor_mask_counts for value in statistics
    )).sum(dim=0)
    correct = torch.stack(tuple(
        value.successor_mask_correct_count for value in statistics
    )).sum()
    row_count = torch.stack(tuple(
        value.successor_mask_row_count for value in statistics
    )).sum()
    return SparseReconstructionTreeStatistics(
        target_scale_row_counts=target_scale_counts,
        reconstructed_scale_row_counts=reconstructed_scale_counts,
        scale_row_distribution_js=_categorical_js(
            reconstructed_scale_counts,
            target_scale_counts,
        ),
        reconstructed_to_target_row_ratio=(
            reconstructed_scale_counts.sum()
            / target_scale_counts.sum().clamp_min(1.0)
        ),
        successor_mask_distribution_js=_categorical_js(
            reconstructed_mask_counts,
            target_mask_counts,
        ),
        successor_mask_accuracy=(
            correct / row_count.clamp_min(1).to(correct.dtype)
        ),
        target_successor_mask_counts=target_mask_counts,
        reconstructed_successor_mask_counts=reconstructed_mask_counts,
        successor_mask_correct_count=correct,
        successor_mask_row_count=row_count,
        executed_law=combine_sparse_tree_laws(tuple(
            value.executed_law for value in statistics
        )),
        decoded_coefficient_law=combine_sparse_tree_laws(tuple(
            value.decoded_coefficient_law for value in statistics
        )),
    )


def _row_document_ids(
    offsets: torch.Tensor,
    row_count: int,
) -> torch.Tensor:
    counts = offsets.diff().to(torch.int64)
    return torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=offsets.device,
        ),
        counts,
        output_size=row_count,
    )


def _route_bit_losses(
    logits: torch.Tensor,
    targets: torch.Tensor,
    accumulation_dtype: torch.dtype,
    active: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiably charge false-negative and false-positive child bits."""

    probabilities = logits.to(accumulation_dtype).softmax(dim=-1)
    masks = torch.arange(16, dtype=torch.int64, device=logits.device)
    slots = torch.arange(4, dtype=torch.int64, device=logits.device)
    category_bits = masks[:, None].bitwise_right_shift(
        slots[None, :]
    ).bitwise_and(1).to(accumulation_dtype)
    predicted_bits = probabilities @ category_bits
    target_bits = targets.to(torch.int64)[:, None].bitwise_right_shift(
        slots[None, :]
    ).bitwise_and(1).to(accumulation_dtype)
    tiny = torch.finfo(accumulation_dtype).tiny
    missed = -predicted_bits.clamp_min(tiny).log() * target_bits
    excess = -(1.0 - predicted_bits).clamp_min(tiny).log() * (
        1.0 - target_bits
    )
    if active is not None:
        weights = active.to(accumulation_dtype)[:, None]
        missed = missed * weights
        excess = excess * weights
        target_bits = target_bits * weights
        inverse_target_bits = (1.0 - target_bits) * weights
    else:
        inverse_target_bits = 1.0 - target_bits
    return (
        missed.sum() / target_bits.sum().clamp_min(1.0),
        excess.sum() / inverse_target_bits.sum().clamp_min(1.0),
    )


def _ground_truth_edge_energies(
    prepared,
    accumulation_dtype: torch.dtype,
) -> tuple[torch.Tensor, ...]:
    """Accumulate normalized coefficient energy behind every sparse GT edge.

    Each retained row owns its direct normalized squared-error-to-zero energy.
    A reverse sparse-tree reduction adds descendant energy to its parent edge.
    The resulting ``[stored_parent_rows, 4]`` tensors remain O(K): no dense
    coefficient capacity or child-validity mask is materialized.
    """

    coefficients = prepared.coefficients
    row_energies = []
    for scale, rows in enumerate(coefficients.scales):
        document_ids = _row_document_ids(
            rows.document_offsets,
            rows.row_count,
        )
        input_scales = (
            prepared.coefficient_tokens.document_scale_input_scales[:, scale]
            .index_select(0, document_ids)
            .to(accumulation_dtype)
        )
        normalized = rows.values.to(accumulation_dtype) * input_scales[:, None]
        coordinates = torch.arange(
            normalized.shape[-1],
            dtype=torch.int64,
            device=normalized.device,
        )
        valid = coordinates[None, :].lt(rows.valid_counts[:, None])
        row_energies.append(
            (normalized.square() * valid.to(normalized.dtype)).sum(dim=-1)
            / rows.valid_counts.clamp_min(1).to(normalized.dtype)
        )

    subtree_energies = list(row_energies)
    edge_energies = [
        energy.new_zeros((energy.shape[0], 4)) for energy in row_energies
    ]
    for child_scale in reversed(range(1, len(coefficients.scales))):
        parent_scale = child_scale - 1
        parent = coefficients.scales[parent_scale]
        child = coefficients.scales[child_scale]
        parent_documents = _row_document_ids(
            parent.document_offsets,
            parent.row_count,
        )
        child_documents = _row_document_ids(
            child.document_offsets,
            child.row_count,
        )
        if parent_scale == 0:
            parent_ordinals = child.ordinals
            child_slots = torch.zeros_like(child.ordinals)
        else:
            parent_ordinals = child.ordinals.bitwise_right_shift(2)
            child_slots = child.ordinals.bitwise_and(3)
        parent_positions, _matched = sparse_ordered_lookup(
            child_documents,
            parent_ordinals,
            parent_documents,
            parent.ordinals,
        )
        flat_edges = subtree_energies[child_scale].new_zeros(
            parent.row_count * 4
        ).index_add(
            0,
            parent_positions * 4 + child_slots,
            subtree_energies[child_scale],
        )
        edge_energies[parent_scale] = flat_edges.view(parent.row_count, 4)
        subtree_energies[parent_scale] = (
            subtree_energies[parent_scale]
            + edge_energies[parent_scale].sum(dim=-1)
        )
    return tuple(edge_energies)


def _counterfactual_edge_energies(
    prepared,
    scale_edge_energies: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Keep GT edge energies in the encoder objective's scale-major order."""

    del prepared
    return torch.cat(scale_edge_energies)


def _visited_policy_edge_energies(
    prepared,
    on_policy_targets,
    scale_edge_energies: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Join GT subtree energy onto exactly the parent rows visited by B."""

    parts = []
    for scale, (source, source_edges, query_ordinals, query_offsets) in enumerate(zip(
        prepared.coefficients.scales,
        scale_edge_energies,
        on_policy_targets.execution.scale_ordinals,
        on_policy_targets.execution.scale_document_offsets,
        strict=True,
    )):
        active_count = (
            on_policy_targets.execution.scale_active_row_counts[scale]
            if on_policy_targets.execution.scale_active_row_counts
            else query_offsets[-1:]
        )
        active = torch.arange(
            query_ordinals.shape[0],
            dtype=torch.int64,
            device=query_ordinals.device,
        ).lt(active_count)
        capacity_offsets = query_offsets.clone()
        capacity_offsets[-1].fill_(query_ordinals.shape[0])
        query_documents = _row_document_ids(
            capacity_offsets,
            query_ordinals.shape[0],
        )
        if source.row_count == 0:
            parts.append(source_edges.new_zeros((query_ordinals.shape[0], 4)))
            continue
        source_documents = _row_document_ids(
            source.document_offsets,
            source.row_count,
        )
        source_positions, matched = sparse_ordered_lookup(
            query_documents,
            query_ordinals,
            source_documents,
            source.ordinals,
        )
        gathered = source_edges.index_select(0, source_positions)
        parts.append(torch.where(
            (matched & active)[:, None],
            gathered,
            torch.zeros_like(gathered),
        ))
    return torch.cat(tuple(parts))


def _energy_weighted_missed_support_nll(
    logits: torch.Tensor,
    edge_energies: torch.Tensor,
    accumulation_dtype: torch.dtype,
) -> torch.Tensor:
    """Charge a missed edge in proportion to its GT coefficient subtree."""

    probabilities = logits.to(accumulation_dtype).softmax(dim=-1)
    masks = torch.arange(16, dtype=torch.int64, device=logits.device)
    slots = torch.arange(4, dtype=torch.int64, device=logits.device)
    category_bits = masks[:, None].bitwise_right_shift(
        slots[None, :]
    ).bitwise_and(1).to(accumulation_dtype)
    predicted_edge_probabilities = probabilities @ category_bits
    energies = edge_energies.to(accumulation_dtype)
    return (
        -predicted_edge_probabilities.clamp_min(
            torch.finfo(accumulation_dtype).tiny
        ).log()
        * energies
    ).sum() / energies.sum().clamp_min(1.0)


def sparse_multilod_losses(
    encoder_forward,
    decoding,
    prepared,
    *,
    configuration: Mapping[str, object],
    route_weight: float,
    metadata_rvq_weight: float,
    accumulation_dtype: torch.dtype = torch.float32,
) -> SparseMultiLODLosses:
    """Score the learned B execution, including its topology mistakes.

    The encoder supplies coefficient targets gathered at exactly the B-policy
    addresses.  A missed target address is scored as an implicit-zero decode;
    an excess executed address has an explicit zero target.  The categorical
    route objective and its child-bit miss/excess terms provide gradients for
    the discrete policy mistakes. A sparse reverse reduction additionally
    weights each parent-edge gradient by the normalized coefficient energy in
    its target subtree. No exact route repair or dense support mask participates.
    """

    if str(configuration["name"]) != (
        "epsilon_energy_balanced_support_preserving_prefix"
    ):
        raise ValueError(
            "sparse multi-LOD training requires the configured "
            "support-preserving objective"
        )
    aligned_predictions = []
    target_validity = []
    target_valid_coefficients = []
    coefficients = prepared.coefficients
    target_row_total = 0
    reference = coefficients.scales[0].values
    predicted_row_total = torch.zeros(
        (), dtype=torch.int64, device=reference.device
    )
    missed_row_total = torch.zeros(
        (), dtype=torch.int64, device=reference.device
    )
    excess_row_total = torch.zeros_like(missed_row_total)
    policy_targets = encoder_forward.on_policy_targets
    scale_count = len(prepared.coefficients.scales)
    for scale in range(scale_count):
        if scale < len(decoding.scale_values):
            predicted = decoding.scale_values[scale]
            executed_present = policy_targets.scale_present[scale]
            executed_active = (
                decoding.scale_active[scale]
                if decoding.scale_active
                else torch.ones_like(executed_present)
            )
            predicted_row_total.add_(executed_active.sum())
            excess_row_total.add_((~executed_present & executed_active).sum())

        if scale < len(prepared.coefficients.scales):
            rows = prepared.coefficients.scales[scale]
            ground_truth_selected = policy_targets.ground_truth_selected[scale]
            ground_truth_document_ids = _row_document_ids(
                rows.document_offsets,
                rows.values.shape[0],
            )
            coordinate_ids = torch.arange(
                rows.values.shape[-1],
                dtype=torch.int64,
                device=rows.values.device,
            )
            validity = coordinate_ids[None, :].lt(
                rows.valid_counts.to(torch.int64)[:, None]
            )
            target_validity.append(validity)
            target_valid_coefficients.append(rows.valid_counts)
            if scale < len(decoding.scale_values):
                predicted_documents = _row_document_ids(
                    torch.cat((
                        decoding.scale_document_offsets[scale][:-1],
                        decoding.scale_document_offsets[scale].new_full(
                            (1,), decoding.scale_values[scale].shape[0]
                        ),
                    )),
                    decoding.scale_values[scale].shape[0],
                )
                if decoding.scale_values[scale].shape[0] == 0:
                    aligned = torch.zeros_like(rows.values)
                else:
                    prediction_indices, prediction_present = (
                        sparse_ordered_lookup(
                            ground_truth_document_ids,
                            rows.ordinals,
                            predicted_documents,
                            decoding.scale_ordinals[scale],
                        )
                    )
                    gathered_prediction = decoding.scale_values[
                        scale
                    ].index_select(0, prediction_indices)
                    aligned = torch.where(
                        prediction_present[:, None],
                        gathered_prediction,
                        torch.zeros_like(gathered_prediction),
                    )
            else:
                aligned = torch.zeros_like(rows.values)
            aligned_predictions.append(aligned)
            missed = ~ground_truth_selected
            target_row_total += rows.values.shape[0]
            missed_row_total.add_(missed.sum())

    stable_scale_losses = []
    for prediction, rows, validity in zip(
        aligned_predictions,
        prepared.coefficients.scales,
        target_validity,
        strict=True,
    ):
        document_ids = _row_document_ids(
            rows.document_offsets,
            rows.values.shape[0],
        )
        row_square_error = (
            (prediction.to(accumulation_dtype) - rows.values.to(
                accumulation_dtype
            )).square()
            * validity.to(accumulation_dtype)
        ).sum(dim=-1)
        document_square_error = row_square_error.new_zeros(
            prepared.coefficients.document_count
        ).index_add(0, document_ids, row_square_error)
        document_scalar_count = row_square_error.new_zeros(
            prepared.coefficients.document_count
        ).index_add(
            0,
            document_ids,
            rows.valid_counts.to(accumulation_dtype),
        )
        active = document_scalar_count.gt(0)
        stable_scale_losses.append(
            ((
                document_square_error
                / document_scalar_count.clamp_min(1.0)
            ) * active.to(document_square_error.dtype)).sum()
            / active.sum().clamp_min(1).to(document_square_error.dtype)
        )
    scale_losses = stable_scale_losses
    support_configuration = dict(configuration)
    configured_scale_weights = tuple(
        float(value) for value in configuration.get("scale_weights", (1.0,))
    )
    configured_leakage_weights = tuple(
        float(value)
        for value in configuration.get(
            "inactive_leakage_scale_weights", (1.0,)
        )
    )
    support_configuration["scale_weights"] = [
        configured_scale_weights[
            min(scale, len(configured_scale_weights) - 1)
        ]
        for scale in range(scale_count)
    ]
    support_configuration["inactive_leakage_scale_weights"] = [
        configured_leakage_weights[
            min(scale, len(configured_leakage_weights) - 1)
        ]
        for scale in range(scale_count)
    ]
    support = support_preserving_prefix_losses(
        tuple(aligned_predictions),
        {
            "target_scale_values": tuple(
                rows.values for rows in prepared.coefficients.scales
            ),
            "scale_document_offsets": tuple(
                rows.document_offsets
                for rows in prepared.coefficients.scales
            ),
            "scale_validity": tuple(target_validity),
            "scale_valid_coefficients": tuple(
                target_valid_coefficients
            ),
            "document_rms_square": (
                prepared.coefficients.document_rms.float().square()
            ),
        },
        configuration=support_configuration,
        accumulation_dtype=accumulation_dtype,
    )
    # The support objective is reduced over the immutable GT row set. False
    # positives are scored separately against zero and normalized by the same
    # GT scalar count; they can never enlarge their own denominator.
    excess_energy = reference.new_zeros((), dtype=accumulation_dtype)
    target_scalar_count = sum(
        rows.valid_counts.to(accumulation_dtype).sum()
        for rows in prepared.coefficients.scales
    ).clamp_min(1.0)
    for scale, predicted in enumerate(decoding.scale_values):
        present = policy_targets.scale_present[scale]
        valid_counts = policy_targets.scale_valid_counts[scale]
        coordinates = torch.arange(
            predicted.shape[-1],
            dtype=torch.int64,
            device=predicted.device,
        )
        valid = coordinates[None, :].lt(valid_counts[:, None])
        excess_energy = excess_energy + (
            predicted.to(accumulation_dtype).square()
            * valid.to(accumulation_dtype)
            * (~present)[:, None].to(accumulation_dtype)
        ).sum()
    coefficient = support.total.mean() + excess_energy / target_scalar_count
    counterfactual_route_nll = functional.cross_entropy(
        encoder_forward.successor_logits.to(accumulation_dtype),
        encoder_forward.successor_targets,
    )
    counterfactual_missed_support_nll, counterfactual_excess_support_nll = (
        _route_bit_losses(
            encoder_forward.successor_logits,
            encoder_forward.successor_targets,
            accumulation_dtype,
        )
    )
    visited_policy_route_nll = functional.cross_entropy(
        encoder_forward.policy_successor_logits.to(accumulation_dtype),
        encoder_forward.policy_successor_targets,
        reduction="none",
    )
    visited_policy_route_nll = (
        visited_policy_route_nll
        * encoder_forward.policy_successor_active.to(accumulation_dtype)
    ).sum() / encoder_forward.policy_successor_active.sum().clamp_min(1).to(
        accumulation_dtype
    )
    (
        visited_policy_missed_support_nll,
        visited_policy_excess_support_nll,
    ) = _route_bit_losses(
        encoder_forward.policy_successor_logits,
        encoder_forward.policy_successor_targets,
        accumulation_dtype,
        encoder_forward.policy_successor_active,
    )
    scale_edge_energies = _ground_truth_edge_energies(
        prepared,
        accumulation_dtype,
    )
    counterfactual_energy_missed_support_nll = (
        _energy_weighted_missed_support_nll(
            encoder_forward.successor_logits,
            _counterfactual_edge_energies(prepared, scale_edge_energies),
            accumulation_dtype,
        )
    )
    visited_policy_energy_missed_support_nll = (
        _energy_weighted_missed_support_nll(
            encoder_forward.policy_successor_logits,
            _visited_policy_edge_energies(
                prepared,
                policy_targets,
                scale_edge_energies,
            ),
            accumulation_dtype,
        )
    )
    metadata_fit = encoder_forward.encoding.metadata_rvq_fit_loss.to(
        accumulation_dtype
    )
    route_fit = encoder_forward.encoding.route_fit_loss.to(
        accumulation_dtype
    )
    return SparseMultiLODLosses(
        total=(
            coefficient
            + float(route_weight) * (
                0.5 * (
                    counterfactual_route_nll + visited_policy_route_nll
                )
                + 0.25 * (
                    counterfactual_missed_support_nll
                    + counterfactual_excess_support_nll
                    + visited_policy_missed_support_nll
                    + visited_policy_excess_support_nll
                )
                + 0.5 * (
                    counterfactual_energy_missed_support_nll
                    + visited_policy_energy_missed_support_nll
                )
            )
            + float(metadata_rvq_weight) * metadata_fit
            + float(route_weight) * route_fit
        ),
        coefficient=coefficient,
        coefficient_by_scale=torch.stack(tuple(scale_losses)),
        counterfactual_codec_route_nll=counterfactual_route_nll,
        counterfactual_codec_route_accuracy=(
            encoder_forward.encoding.route_accuracy
        ),
        visited_public_policy_route_nll=visited_policy_route_nll,
        visited_public_policy_route_accuracy=(
            (
                encoder_forward.policy_successor_logits.argmax(dim=-1)
            .eq(encoder_forward.policy_successor_targets)
            .to(torch.float32)
                * encoder_forward.policy_successor_active.to(torch.float32)
            ).sum()
            / encoder_forward.policy_successor_active.sum().clamp_min(1).to(
                torch.float32
            )
        ),
        counterfactual_codec_route_missed_support_nll=(
            counterfactual_missed_support_nll
        ),
        counterfactual_codec_route_excess_support_nll=(
            counterfactual_excess_support_nll
        ),
        visited_public_policy_route_missed_support_nll=(
            visited_policy_missed_support_nll
        ),
        visited_public_policy_route_excess_support_nll=(
            visited_policy_excess_support_nll
        ),
        counterfactual_codec_energy_weighted_missed_support_nll=(
            counterfactual_energy_missed_support_nll
        ),
        visited_public_policy_energy_weighted_missed_support_nll=(
            visited_policy_energy_missed_support_nll
        ),
        a_sampled_support_false_negative_fraction=(
            missed_row_total.to(accumulation_dtype)
            / target_row_total
        ),
        executed_excess_to_a_sampled_target_fraction=(
            excess_row_total.to(accumulation_dtype)
            / target_row_total
        ),
        executed_to_a_sampled_target_row_ratio=(
            predicted_row_total.to(accumulation_dtype) / target_row_total
        ),
        metadata_rvq_fit=metadata_fit,
        route_rvq_fit=route_fit,
        support_prefix=support.prefix.mean(),
        support_band_relative=support.band_relative.mean(),
        support_inactive_leakage=support.inactive_leakage.mean(),
    )


__all__ = [
    "SparseFrontierLosses",
    "SparseReconstructionTreeStatistics",
    "SparseMultiLODLosses",
    "combine_sparse_reconstruction_tree_statistics",
    "sparse_frontier_losses",
    "sparse_reconstruction_tree_statistics",
    "sparse_multilod_losses",
]
