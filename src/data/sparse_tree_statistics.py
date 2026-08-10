"""Additive statistics for indefinitely deep row-sparse coefficient trees.

Every operation is proportional to retained rows plus hierarchy depth. No
value is indexed by image pixels or by an unvisited coefficient address.
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .analytic_sparse_haar import PackedSparseHaarCoefficients


_TREE_BLOCK = 256
_TREE_MAX_PROGRAMS = 128


def _tree_program_count(row_capacity: int, block: int) -> int:
    return max(
        1,
        min(
            _TREE_MAX_PROGRAMS,
            triton.cdiv(row_capacity, block),
        ),
    )


@triton.jit
def _packed_sparse_tree_law_kernel(
    logical_row_count,
    scale_ids,
    document_ids,
    successor_masks,
    scale_row_counts,
    successor_mask_counts,
    branching_arity_counts,
    document_row_counts,
    document_deepest_scales,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    logical = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while row_start < logical:
        row = row_start + lanes
        live = row < logical
        scale = tl.load(scale_ids + row, mask=live, other=0).to(tl.int64)
        document = tl.load(
            document_ids + row, mask=live, other=0
        ).to(tl.int64)
        mask = tl.load(
            successor_masks + row, mask=live, other=0
        ).to(tl.int64)
        arity = (
            ((mask & 1) != 0).to(tl.int64)
            + ((mask & 2) != 0).to(tl.int64)
            + ((mask & 4) != 0).to(tl.int64)
            + ((mask & 8) != 0).to(tl.int64)
        )
        tl.atomic_add(scale_row_counts + scale, 1.0, mask=live)
        tl.atomic_add(successor_mask_counts + mask, 1.0, mask=live)
        tl.atomic_add(branching_arity_counts + arity, 1.0, mask=live)
        tl.atomic_add(document_row_counts + document, 1.0, mask=live)
        tl.atomic_max(document_deepest_scales + document, scale, mask=live)
        row_start += row_step


@triton.jit
def _decoded_direct_significance_kernel(
    values,
    document_ids,
    valid_counts,
    logical_row_count,
    document_rms,
    log_relative_epsilon,
    decoded_states,
    ROW_CAPACITY: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    logical = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row = tl.program_id(0)
    row_step = tl.num_programs(0)
    coordinates = tl.arange(0, ROW_BLOCK)
    while row < logical:
        valid_count = tl.minimum(
            tl.load(valid_counts + row).to(tl.int64),
            ROW_WIDTH,
        )
        valid = coordinates < valid_count
        row_values = tl.load(
            values + row * ROW_WIDTH + coordinates,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        document = tl.load(document_ids + row).to(tl.int64)
        threshold = tl.load(document_rms + document).to(tl.float32) * tl.exp(
            tl.load(log_relative_epsilon + document).to(tl.float32)
        )
        significant = tl.max(
            tl.where(valid, tl.abs(row_values), 0.0), axis=0
        ) > threshold
        tl.store(decoded_states + row, tl.where(significant, 16, 0))
        row += row_step


@triton.jit
def _decoded_parent_closure_kernel(
    scale_ids,
    document_ids,
    ordinals,
    logical_row_count,
    decoded_states,
    CHILD_SCALE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    logical = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row = tl.program_id(0)
    row_step = tl.num_programs(0)
    while row < logical:
        child = tl.load(scale_ids + row) == CHILD_SCALE
        state = tl.load(decoded_states + row, mask=child, other=0).to(tl.int32)
        live_child = child & ((state & 16) != 0)
        document = tl.load(
            document_ids + row, mask=live_child, other=0
        ).to(tl.int64)
        ordinal = tl.load(
            ordinals + row, mask=live_child, other=0
        ).to(tl.int64)
        parent_scale = CHILD_SCALE - 1
        parent_ordinal = tl.where(CHILD_SCALE == 1, ordinal, ordinal >> 2)
        child_bit = tl.where(CHILD_SCALE == 1, 1, 1 << (ordinal & 3))
        lower = 0
        upper = logical
        for _ in tl.static_range(SEARCH_STEPS):
            middle = (lower + upper) >> 1
            candidate = tl.maximum(0, tl.minimum(middle, logical - 1))
            candidate_scale = tl.load(
                scale_ids + candidate, mask=live_child, other=0
            ).to(tl.int64)
            candidate_document = tl.load(
                document_ids + candidate, mask=live_child, other=0
            ).to(tl.int64)
            candidate_ordinal = tl.load(
                ordinals + candidate, mask=live_child, other=0
            ).to(tl.int64)
            precedes = (candidate_scale < parent_scale) | (
                (candidate_scale == parent_scale)
                & (
                    (candidate_document < document)
                    | (
                        (candidate_document == document)
                        & (candidate_ordinal < parent_ordinal)
                    )
                )
            )
            lower = tl.where(live_child & precedes, middle + 1, lower)
            upper = tl.where(live_child & ~precedes, middle, upper)
        parent = tl.maximum(0, tl.minimum(lower, logical - 1))
        matched = live_child & (lower < logical) & (
            tl.load(scale_ids + parent, mask=live_child, other=-1)
            == parent_scale
        ) & (
            tl.load(document_ids + parent, mask=live_child, other=-1)
            == document
        ) & (
            tl.load(ordinals + parent, mask=live_child, other=-1)
            == parent_ordinal
        )
        tl.atomic_or(decoded_states + parent, child_bit | 16, mask=matched)
        row += row_step


@triton.jit
def _decoded_sparse_tree_law_kernel(
    logical_row_count,
    scale_ids,
    document_ids,
    decoded_states,
    scale_row_counts,
    successor_mask_counts,
    branching_arity_counts,
    document_row_counts,
    document_deepest_scales,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    logical = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while row_start < logical:
        row = row_start + lanes
        in_bounds = row < logical
        state = tl.load(
            decoded_states + row, mask=in_bounds, other=0
        ).to(tl.int64)
        live = in_bounds & ((state & 16) != 0)
        scale = tl.load(scale_ids + row, mask=live, other=0).to(tl.int64)
        document = tl.load(
            document_ids + row, mask=live, other=0
        ).to(tl.int64)
        mask = state & 15
        arity = (
            ((mask & 1) != 0).to(tl.int64)
            + ((mask & 2) != 0).to(tl.int64)
            + ((mask & 4) != 0).to(tl.int64)
            + ((mask & 8) != 0).to(tl.int64)
        )
        tl.atomic_add(scale_row_counts + scale, 1.0, mask=live)
        tl.atomic_add(successor_mask_counts + mask, 1.0, mask=live)
        tl.atomic_add(branching_arity_counts + arity, 1.0, mask=live)
        tl.atomic_add(document_row_counts + document, 1.0, mask=live)
        tl.atomic_max(document_deepest_scales + document, scale, mask=live)
        row_start += row_step


@triton.jit
def _successor_comparison_kernel(
    predicted_masks,
    target_masks,
    target_positions,
    target_present,
    logical_prediction_rows,
    correct_count,
    matched_count,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    logical = tl.minimum(
        tl.maximum(tl.load(logical_prediction_rows).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while row_start < logical:
        row = row_start + lanes
        live = row < logical
        present = tl.load(
            target_present + row, mask=live, other=0
        ).to(tl.int1)
        position = tl.load(
            target_positions + row, mask=live, other=0
        ).to(tl.int64)
        predicted = tl.load(predicted_masks + row, mask=live, other=0)
        target = tl.load(
            target_masks + position,
            mask=live & present,
            other=0,
        )
        tl.atomic_add(
            matched_count,
            tl.sum((live & present).to(tl.int64), axis=0),
        )
        tl.atomic_add(
            correct_count,
            tl.sum(
                (live & present & (predicted == target)).to(tl.int64),
                axis=0,
            ),
        )
        row_start += row_step


class SparseTreeLaw(NamedTuple):
    """Additive sparse-tree measures plus one row count per document."""

    scale_row_counts: torch.Tensor
    successor_mask_counts: torch.Tensor
    branching_arity_counts: torch.Tensor
    document_row_counts: torch.Tensor
    document_deepest_scales: torch.Tensor


class SparseTreeLawComparison(NamedTuple):
    """Distances from a reconstructed sparse-tree law to its input law."""

    reconstructed_to_target_row_ratio: torch.Tensor
    document_log2_row_ratio_absolute_mean: torch.Tensor
    document_log2_row_count_wasserstein: torch.Tensor
    scale_row_distribution_js: torch.Tensor
    successor_mask_distribution_js: torch.Tensor
    branching_arity_distribution_js: torch.Tensor
    normalized_deepest_scale_absolute_error: torch.Tensor


def sparse_tree_law_from_packed(
    coefficients: PackedSparseHaarCoefficients,
) -> SparseTreeLaw:
    """Reduce one capacity-backed publication up to its device row count."""

    return sparse_tree_law_from_flat_rows(
        scale_ids=coefficients.scale_ids,
        document_ids=coefficients.document_ids,
        successor_masks=coefficients.successor_masks,
        logical_row_count=coefficients.logical_row_count,
        scale_count=coefficients.scale_capacities.shape[1],
        document_count=coefficients.document_scale_counts.shape[0],
    )


def _empty_sparse_tree_law(
    *,
    scale_count: int,
    document_count: int,
    device: torch.device,
) -> SparseTreeLaw:
    scale_row_counts = torch.zeros(
        scale_count, dtype=torch.float32, device=device
    )
    successor_mask_counts = torch.zeros(16, dtype=torch.float32, device=device)
    branching_arity_counts = torch.zeros(5, dtype=torch.float32, device=device)
    document_row_counts = torch.zeros(
        document_count, dtype=torch.float32, device=device
    )
    document_deepest_scales = torch.zeros(
        document_count, dtype=torch.int32, device=device
    )
    return SparseTreeLaw(
        scale_row_counts=scale_row_counts,
        successor_mask_counts=successor_mask_counts,
        branching_arity_counts=branching_arity_counts,
        document_row_counts=document_row_counts,
        document_deepest_scales=document_deepest_scales,
    )


def sparse_tree_law_from_flat_rows(
    *,
    scale_ids: torch.Tensor,
    document_ids: torch.Tensor,
    successor_masks: torch.Tensor,
    logical_row_count: torch.Tensor,
    scale_count: int,
    document_count: int,
) -> SparseTreeLaw:
    """Reduce one already-flat sparse route without adapting its storage."""

    law = _empty_sparse_tree_law(
        scale_count=scale_count,
        document_count=document_count,
        device=scale_ids.device,
    )
    row_capacity = scale_ids.shape[0]
    _packed_sparse_tree_law_kernel[
        (_tree_program_count(row_capacity, _TREE_BLOCK),)
    ](
        logical_row_count,
        scale_ids,
        document_ids,
        successor_masks,
        law.scale_row_counts,
        law.successor_mask_counts,
        law.branching_arity_counts,
        law.document_row_counts,
        law.document_deepest_scales,
        ROW_CAPACITY=row_capacity,
        BLOCK=_TREE_BLOCK,
        num_warps=4,
    )
    return SparseTreeLaw(
        scale_row_counts=law.scale_row_counts,
        successor_mask_counts=law.successor_mask_counts,
        branching_arity_counts=law.branching_arity_counts,
        document_row_counts=law.document_row_counts,
        document_deepest_scales=law.document_deepest_scales.to(torch.float32),
    )


def sparse_tree_law_to(
    law: SparseTreeLaw,
    device: torch.device | str,
    *,
    non_blocking: bool = False,
) -> SparseTreeLaw:
    """Transfer only the O(depth + documents) law, never coefficient rows."""

    return SparseTreeLaw(*tuple(
        value.to(device, non_blocking=non_blocking) for value in law
    ))


def _categorical_js(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left_probability = left / left.sum().clamp_min(1.0)
    right_probability = right / right.sum().clamp_min(1.0)
    midpoint = (left_probability + right_probability) * 0.5
    tiny = torch.finfo(torch.float32).tiny
    left_term = torch.where(
        left_probability.gt(0.0),
        left_probability
        * (
            left_probability.clamp_min(tiny).log()
            - midpoint.clamp_min(tiny).log()
        ),
        torch.zeros_like(left_probability),
    )
    right_term = torch.where(
        right_probability.gt(0.0),
        right_probability
        * (
            right_probability.clamp_min(tiny).log()
            - midpoint.clamp_min(tiny).log()
        ),
        torch.zeros_like(right_probability),
    )
    return 0.5 * (left_term.sum() + right_term.sum())


def sparse_tree_law_from_decoded_coefficients(
    *,
    values: torch.Tensor,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    valid_counts: torch.Tensor,
    logical_row_count: torch.Tensor,
    document_rms: torch.Tensor,
    log_relative_epsilon: torch.Tensor,
    scale_count: int,
    decoded_states: torch.Tensor,
) -> SparseTreeLaw:
    """Recover the ancestor-closed ε-significant law from flat B rows."""

    row_capacity, row_width = values.shape
    row_block = triton.next_power_of_2(row_width)
    _decoded_direct_significance_kernel[
        (_tree_program_count(row_capacity, 1),)
    ](
        values,
        document_ids,
        valid_counts,
        logical_row_count,
        document_rms,
        log_relative_epsilon,
        decoded_states,
        ROW_CAPACITY=row_capacity,
        ROW_WIDTH=row_width,
        ROW_BLOCK=row_block,
        num_warps=1,
    )
    for child_scale in reversed(range(1, scale_count)):
        _decoded_parent_closure_kernel[
            (_tree_program_count(row_capacity, 1),)
        ](
            scale_ids,
            document_ids,
            ordinals,
            logical_row_count,
            decoded_states,
            CHILD_SCALE=child_scale,
            ROW_CAPACITY=row_capacity,
            SEARCH_STEPS=32,
            num_warps=1,
        )
    document_count = document_rms.shape[0]
    law = _empty_sparse_tree_law(
        scale_count=scale_count,
        document_count=document_count,
        device=values.device,
    )
    _decoded_sparse_tree_law_kernel[
        (_tree_program_count(row_capacity, _TREE_BLOCK),)
    ](
        logical_row_count,
        scale_ids,
        document_ids,
        decoded_states,
        law.scale_row_counts,
        law.successor_mask_counts,
        law.branching_arity_counts,
        law.document_row_counts,
        law.document_deepest_scales,
        ROW_CAPACITY=row_capacity,
        BLOCK=_TREE_BLOCK,
        num_warps=4,
    )
    return SparseTreeLaw(
        scale_row_counts=law.scale_row_counts,
        successor_mask_counts=law.successor_mask_counts,
        branching_arity_counts=law.branching_arity_counts,
        document_row_counts=law.document_row_counts,
        document_deepest_scales=law.document_deepest_scales.to(torch.float32),
    )


def sparse_successor_match_counts(
    *,
    predicted_masks: torch.Tensor,
    target_masks: torch.Tensor,
    target_positions: torch.Tensor,
    target_present: torch.Tensor,
    logical_prediction_rows: torch.Tensor,
    correct: torch.Tensor,
    matched: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count exact topology matches over a precomputed flat sparse join."""

    correct.zero_()
    matched.zero_()
    row_capacity = predicted_masks.shape[0]
    _successor_comparison_kernel[
        (_tree_program_count(row_capacity, _TREE_BLOCK),)
    ](
        predicted_masks,
        target_masks,
        target_positions,
        target_present,
        logical_prediction_rows,
        correct,
        matched,
        ROW_CAPACITY=row_capacity,
        BLOCK=_TREE_BLOCK,
        num_warps=4,
    )
    return correct, matched


def combine_sparse_tree_laws(
    laws: Sequence[SparseTreeLaw],
) -> SparseTreeLaw:
    """Combine ragged microbatches without padding coefficient rows."""

    if not laws:
        raise ValueError("at least one sparse-tree law is required")
    scale_count = max(law.scale_row_counts.shape[0] for law in laws)
    scale_row_counts = laws[0].scale_row_counts.new_zeros(scale_count)
    for law in laws:
        scale_row_counts[: law.scale_row_counts.shape[0]].add_(
            law.scale_row_counts
        )
    return SparseTreeLaw(
        scale_row_counts=scale_row_counts,
        successor_mask_counts=torch.stack(tuple(
            law.successor_mask_counts for law in laws
        )).sum(dim=0),
        branching_arity_counts=torch.stack(tuple(
            law.branching_arity_counts for law in laws
        )).sum(dim=0),
        document_row_counts=torch.cat(tuple(
            law.document_row_counts for law in laws
        )),
        document_deepest_scales=torch.cat(tuple(
            law.document_deepest_scales for law in laws
        )),
    )


def compare_sparse_tree_laws(
    target: SparseTreeLaw,
    reconstructed: SparseTreeLaw,
) -> SparseTreeLawComparison:
    """Compare paired document populations in sparse-tree metric spaces."""

    if (
        target.document_row_counts.shape
        != reconstructed.document_row_counts.shape
    ):
        raise ValueError(
            "target and reconstruction must describe paired documents"
        )
    scale_count = max(
        target.scale_row_counts.shape[0],
        reconstructed.scale_row_counts.shape[0],
    )
    target_scale = target.scale_row_counts.new_zeros(scale_count)
    reconstructed_scale = reconstructed.scale_row_counts.new_zeros(scale_count)
    target_scale[: target.scale_row_counts.shape[0]] = target.scale_row_counts
    reconstructed_scale[: reconstructed.scale_row_counts.shape[0]] = (
        reconstructed.scale_row_counts
    )
    target_log_rows = target.document_row_counts.add(1.0).log2()
    reconstructed_log_rows = (
        reconstructed.document_row_counts.add(1.0).log2()
    )
    depth_denominator = target.document_deepest_scales.add(1.0)
    return SparseTreeLawComparison(
        reconstructed_to_target_row_ratio=(
            reconstructed.document_row_counts.sum()
            / target.document_row_counts.sum().clamp_min(1.0)
        ),
        document_log2_row_ratio_absolute_mean=(
            reconstructed_log_rows - target_log_rows
        ).abs().mean(),
        document_log2_row_count_wasserstein=(
            reconstructed_log_rows.sort().values
            - target_log_rows.sort().values
        ).abs().mean(),
        scale_row_distribution_js=_categorical_js(
            target_scale,
            reconstructed_scale,
        ),
        successor_mask_distribution_js=_categorical_js(
            target.successor_mask_counts,
            reconstructed.successor_mask_counts,
        ),
        branching_arity_distribution_js=_categorical_js(
            target.branching_arity_counts,
            reconstructed.branching_arity_counts,
        ),
        normalized_deepest_scale_absolute_error=(
            (
                reconstructed.document_deepest_scales
                - target.document_deepest_scales
            ).abs()
            / depth_denominator
        ).mean(),
    )


__all__ = [
    "SparseTreeLaw",
    "SparseTreeLawComparison",
    "combine_sparse_tree_laws",
    "compare_sparse_tree_laws",
    "sparse_successor_match_counts",
    "sparse_tree_law_from_decoded_coefficients",
    "sparse_tree_law_from_flat_rows",
    "sparse_tree_law_from_packed",
]
