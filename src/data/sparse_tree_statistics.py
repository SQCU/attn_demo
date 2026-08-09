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
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    logical = tl.load(logical_row_count)
    live = (row < logical) & (row < ROW_CAPACITY)
    scale = tl.load(scale_ids + row, mask=live, other=0).to(tl.int64)
    document = tl.load(document_ids + row, mask=live, other=0).to(tl.int64)
    mask = tl.load(successor_masks + row, mask=live, other=0).to(tl.int64)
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

    device = coefficients.values.device
    scale_count = coefficients.scale_capacities.shape[1]
    document_count = coefficients.document_scale_counts.shape[0]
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
    row_capacity = coefficients.values.shape[0]
    block = 256
    _packed_sparse_tree_law_kernel[(triton.cdiv(row_capacity, block),)](
        coefficients.logical_row_count,
        coefficients.scale_ids,
        coefficients.document_ids,
        coefficients.successor_masks,
        scale_row_counts,
        successor_mask_counts,
        branching_arity_counts,
        document_row_counts,
        document_deepest_scales,
        ROW_CAPACITY=row_capacity,
        BLOCK=block,
        num_warps=4,
    )
    return SparseTreeLaw(
        scale_row_counts=scale_row_counts,
        successor_mask_counts=successor_mask_counts,
        branching_arity_counts=branching_arity_counts,
        document_row_counts=document_row_counts,
        document_deepest_scales=document_deepest_scales.to(torch.float32),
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


def sparse_tree_law_from_packed_rows(
    *,
    scale_document_offsets: Sequence[torch.Tensor],
    scale_live_rows: Sequence[torch.Tensor],
    scale_successor_masks: Sequence[torch.Tensor],
) -> SparseTreeLaw:
    """Measure a decoded tree after recursively pruning dead output rows."""

    if not scale_document_offsets:
        raise ValueError("at least one decoded sparse scale is required")
    document_count = scale_document_offsets[0].shape[0] - 1
    device = scale_document_offsets[0].device
    scale_row_counts = torch.zeros(
        len(scale_document_offsets),
        dtype=torch.float32,
        device=device,
    )
    successor_mask_counts = torch.zeros(
        16,
        dtype=torch.float32,
        device=device,
    )
    branching_arity_counts = torch.zeros(
        5,
        dtype=torch.float32,
        device=device,
    )
    document_row_counts = torch.zeros(
        document_count,
        dtype=torch.float32,
        device=device,
    )
    document_deepest_scales = torch.zeros_like(document_row_counts)
    document_ids = torch.arange(
        document_count,
        dtype=torch.int64,
        device=device,
    )
    popcounts = torch.tensor(
        tuple(mask.bit_count() for mask in range(16)),
        dtype=torch.int64,
        device=device,
    )
    for scale, (offsets, live, masks) in enumerate(zip(
        scale_document_offsets,
        scale_live_rows,
        scale_successor_masks,
        strict=True,
    )):
        row_documents = torch.repeat_interleave(
            document_ids,
            offsets.diff().to(torch.int64),
            output_size=live.shape[0],
        )
        live_counts = torch.zeros_like(document_row_counts).index_add(
            0,
            row_documents,
            live.to(torch.float32),
        )
        document_row_counts.add_(live_counts)
        document_deepest_scales.copy_(torch.where(
            live_counts.gt(0.0),
            document_deepest_scales.new_full((), scale),
            document_deepest_scales,
        ))
        live_masks = masks[live].to(torch.int64)
        scale_row_counts[scale] = live.to(torch.float32).sum()
        successor_mask_counts.add_(
            torch.bincount(live_masks, minlength=16).to(torch.float32)
        )
        branching_arity_counts.add_(
            torch.bincount(
                popcounts.index_select(0, live_masks),
                minlength=5,
            ).to(torch.float32)
        )
    return SparseTreeLaw(
        scale_row_counts=scale_row_counts,
        successor_mask_counts=successor_mask_counts,
        branching_arity_counts=branching_arity_counts,
        document_row_counts=document_row_counts,
        document_deepest_scales=document_deepest_scales,
    )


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
    "sparse_tree_law_from_packed",
    "sparse_tree_law_from_packed_rows",
]
