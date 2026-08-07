"""Exact Haar trees for a constant raster plus sparse pixel replacements.

This is the natural representation for rendered text, diagrams, masks, and
other fields whose address space can be enormous while their non-background
support remains small.  No tensor in this module has a leading dimension
proportional to ``height * width``.  Work and storage are proportional to the
explicit pixel support, its ancestor chain, and the legitimately public
coarsest approximation rows.
"""

from dataclasses import dataclass

import torch

from .coefficients import CoefficientLayout
from .sparse_multilod import (
    SparseCoefficientRows,
    SparseMultiLODDocument,
    sparse_scale_statistics,
)


@dataclass(frozen=True, slots=True)
class _CandidateRows:
    values: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    capacity: int
    cell_count: int
    cells_per_row: int
    values_per_cell: int


def _rectangular_morton_ranks(
    rows: torch.Tensor,
    columns: torch.Tensor,
    *,
    height: int,
    width: int,
) -> torch.Tensor:
    """Vectorized compact Morton ranks without a rectangular plane tensor."""

    ranks = torch.zeros_like(rows, dtype=torch.int64)
    for bit in reversed(range((max(height, width) - 1).bit_length())):
        half = 1 << bit
        parent_shift = bit + 1
        row_bases = rows.bitwise_right_shift(parent_shift).bitwise_left_shift(
            parent_shift
        )
        column_bases = (
            columns.bitwise_right_shift(parent_shift).bitwise_left_shift(
                parent_shift
            )
        )
        upper_rows = (height - row_bases).clamp(min=0, max=half)
        lower_rows = (height - row_bases - half).clamp(min=0, max=half)
        left_columns = (width - column_bases).clamp(min=0, max=half)
        right_columns = (width - column_bases - half).clamp(
            min=0, max=half
        )
        child = (
            rows.bitwise_right_shift(bit).bitwise_and(1).bitwise_left_shift(1)
            | columns.bitwise_right_shift(bit).bitwise_and(1)
        )
        ranks.add_(torch.where(
            child.gt(0), upper_rows * left_columns, 0
        ))
        ranks.add_(torch.where(
            child.gt(1), upper_rows * right_columns, 0
        ))
        ranks.add_(torch.where(
            child.gt(2), lower_rows * left_columns, 0
        ))
    return ranks


def _haar_sparse_level(
    rows: torch.Tensor,
    columns: torch.Tensor,
    values: torch.Tensor,
    *,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine only parents touched by a nonzero child delta."""

    parent_rows = rows.bitwise_right_shift(1)
    parent_columns = columns.bitwise_right_shift(1)
    parent_linear = parent_rows * (width // 2) + parent_columns
    slots = (
        rows.bitwise_and(1).bitwise_left_shift(1)
        | columns.bitwise_and(1)
    )
    order = torch.argsort(parent_linear * 4 + slots)
    parent_linear = parent_linear.index_select(0, order)
    slots = slots.index_select(0, order)
    values = values.index_select(0, order)
    parents, inverse = torch.unique_consecutive(
        parent_linear,
        return_inverse=True,
    )
    children = values.new_zeros(parents.shape[0], 4, values.shape[-1])
    children[inverse, slots] = values
    upper_left, upper_right, lower_left, lower_right = children.unbind(1)
    approximation = (
        upper_left + upper_right + lower_left + lower_right
    ) * 0.5
    details = torch.stack(
        (
            (upper_left - upper_right + lower_left - lower_right) * 0.5,
            (upper_left + upper_right - lower_left - lower_right) * 0.5,
            (upper_left - upper_right - lower_left + lower_right) * 0.5,
        ),
        dim=1,
    )
    parent_width = width // 2
    return (
        torch.div(parents, parent_width, rounding_mode="floor"),
        parents.remainder(parent_width),
        approximation,
        details,
    )


def _pack_detail_candidates(
    rows: torch.Tensor,
    columns: torch.Tensor,
    details: torch.Tensor,
    *,
    height: int,
    width: int,
    cells_per_row: int,
    absolute_epsilon: torch.Tensor,
) -> _CandidateRows:
    live = details.ne(0).any(dim=(1, 2))
    rows = rows[live]
    columns = columns[live]
    details = details[live]
    capacity = -(-(height * width) // cells_per_row)
    value_width = 3 * details.shape[-1] * cells_per_row
    if not rows.numel():
        return _CandidateRows(
            values=details.new_empty(0, value_width),
            ordinals=rows.new_empty(0),
            valid_counts=torch.empty(
                0, dtype=torch.int32, device=rows.device
            ),
            significant=torch.empty(
                0, dtype=torch.bool, device=rows.device
            ),
            capacity=capacity,
            cell_count=height * width,
            cells_per_row=cells_per_row,
            values_per_cell=details.shape[-1] * 3,
        )
    ranks = _rectangular_morton_ranks(
        rows,
        columns,
        height=height,
        width=width,
    )
    order = torch.argsort(ranks)
    ranks = ranks.index_select(0, order)
    details = details.index_select(0, order)
    ordinals = torch.div(ranks, cells_per_row, rounding_mode="floor")
    cells = ranks.remainder(cells_per_row)
    unique_ordinals, inverse = torch.unique_consecutive(
        ordinals,
        return_inverse=True,
    )
    packed = details.new_zeros(
        unique_ordinals.shape[0],
        3,
        details.shape[-1],
        cells_per_row,
    )
    packed[inverse, :, :, cells] = details
    valid_cells = (
        height * width - unique_ordinals * cells_per_row
    ).clamp(min=0, max=cells_per_row)
    return _CandidateRows(
        values=packed.reshape(unique_ordinals.shape[0], -1),
        ordinals=unique_ordinals,
        valid_counts=(valid_cells * details.shape[-1] * 3).to(torch.int32),
        significant=packed.abs().amax(dim=(1, 2, 3)).gt(absolute_epsilon),
        capacity=capacity,
        cell_count=height * width,
        cells_per_row=cells_per_row,
        values_per_cell=details.shape[-1] * 3,
    )


def _successor_masks(
    parent_ordinals: torch.Tensor,
    child_ordinals: torch.Tensor | None,
    *,
    approximation: bool,
) -> torch.Tensor:
    masks = torch.zeros(
        parent_ordinals.shape[0],
        dtype=torch.int64,
        device=parent_ordinals.device,
    )
    if child_ordinals is None or not child_ordinals.numel():
        return masks.to(torch.uint8)
    if approximation:
        parents = child_ordinals
        bits = torch.ones_like(child_ordinals)
    else:
        parents = child_ordinals.bitwise_right_shift(2)
        bits = torch.ones_like(child_ordinals).bitwise_left_shift(
            child_ordinals.bitwise_and(3)
        )
    positions = torch.searchsorted(parent_ordinals, parents)
    matched = positions.lt(parent_ordinals.shape[0])
    clamped = positions.clamp(max=max(parent_ordinals.shape[0] - 1, 0))
    matched &= parent_ordinals.index_select(0, clamped).eq(parents)
    masks.index_add_(0, clamped[matched], bits[matched])
    return masks.to(torch.uint8)


def _retain_candidate_rows(
    candidate: _CandidateRows,
    child_ordinals: torch.Tensor | None,
) -> SparseCoefficientRows:
    required = (
        candidate.ordinals.new_empty(0)
        if child_ordinals is None
        else child_ordinals.bitwise_right_shift(2).unique(sorted=True)
    )
    direct = candidate.ordinals[candidate.significant]
    retained = torch.cat((direct, required)).unique(sorted=True)
    width = candidate.values.shape[-1]
    values = candidate.values.new_zeros(retained.shape[0], width)
    valid_counts = (
        candidate.cell_count - retained * candidate.cells_per_row
    ).clamp(
        min=0,
        max=candidate.cells_per_row,
    ).mul(candidate.values_per_cell).to(torch.int32)
    significant = torch.zeros(
        retained.shape[0], dtype=torch.bool, device=retained.device
    )
    if candidate.ordinals.numel() and retained.numel():
        positions = torch.searchsorted(candidate.ordinals, retained)
        matched = positions.lt(candidate.ordinals.shape[0])
        clamped = positions.clamp(
            max=max(candidate.ordinals.shape[0] - 1, 0)
        )
        matched &= candidate.ordinals.index_select(0, clamped).eq(retained)
        sources = clamped[matched]
        values[matched] = candidate.values.index_select(0, sources)
        valid_counts[matched] = candidate.valid_counts.index_select(0, sources)
        significant[matched] = candidate.significant.index_select(0, sources)
    return SparseCoefficientRows(
        values=values,
        ordinals=retained,
        valid_counts=valid_counts,
        significant=significant,
        successor_masks=_successor_masks(
            retained,
            child_ordinals,
            approximation=False,
        ),
        capacity=candidate.capacity,
    )


def analyze_constant_sparse_raster_haar_multilod(
    *,
    background: torch.Tensor,
    pixel_rows: torch.Tensor,
    pixel_columns: torch.Tensor,
    pixel_values: torch.Tensor,
    layout: CoefficientLayout,
    relative_epsilon: float,
    cells_per_row: int,
    source_parameters: object = None,
) -> SparseMultiLODDocument:
    """Analyze exact sparse pixel replacements without visiting absent pixels."""

    if layout.transform != "haar":
        raise ValueError("constant sparse raster analysis requires Haar")
    if background.shape != (layout.channels,):
        raise ValueError("background must contain exactly the layout channels")
    if pixel_values.shape != (pixel_rows.shape[0], layout.channels):
        raise ValueError("sparse pixel values and coordinates disagree")
    if pixel_columns.shape != pixel_rows.shape:
        raise ValueError("sparse pixel coordinates disagree")
    divisor = 1 << layout.levels
    if layout.height % divisor or layout.width % divisor:
        raise ValueError("layout dimensions must be divisible by Haar depth")
    if pixel_rows.numel():
        linear = pixel_rows * layout.width + pixel_columns
        if linear.unique().shape[0] != linear.shape[0]:
            raise ValueError("sparse pixel coordinates must be unique")

    background32 = background.float()
    energy = background32.square().sum() * layout.coefficient_count
    if pixel_values.numel():
        energy = energy + (
            pixel_values.float().square().sum(dim=1)
            - background32.square().sum()
        ).sum()
    rms = (energy / (layout.coefficient_count * layout.channels)).sqrt()
    absolute_epsilon = rms * relative_epsilon

    rows = pixel_rows.to(torch.int64)
    columns = pixel_columns.to(torch.int64)
    deltas = pixel_values - background
    candidates: list[_CandidateRows | None] = [None] * (layout.levels + 1)
    height = layout.height
    width = layout.width
    for scale in reversed(range(1, layout.levels + 1)):
        rows, columns, deltas, details = _haar_sparse_level(
            rows,
            columns,
            deltas,
            width=width,
        )
        height //= 2
        width //= 2
        candidates[scale] = _pack_detail_candidates(
            rows,
            columns,
            details,
            height=height,
            width=width,
            cells_per_row=cells_per_row,
            absolute_epsilon=absolute_epsilon,
        )
        live = deltas.ne(0).any(dim=1)
        rows = rows[live]
        columns = columns[live]
        deltas = deltas[live]

    detail_rows: list[SparseCoefficientRows | None] = [None] * (
        layout.levels + 1
    )
    child_ordinals = None
    for scale in reversed(range(1, layout.levels + 1)):
        retained = _retain_candidate_rows(candidates[scale], child_ordinals)
        detail_rows[scale] = retained
        child_ordinals = retained.ordinals

    coarse_cells = height * width
    approximation_capacity = -(-coarse_cells // cells_per_row)
    approximation_by_rank = background.new_empty(
        coarse_cells, layout.channels
    )
    approximation_by_rank.copy_(background * float(1 << layout.levels))
    if rows.numel():
        ranks = _rectangular_morton_ranks(
            rows,
            columns,
            height=height,
            width=width,
        )
        approximation_by_rank.index_add_(0, ranks, deltas)
    padded = background.new_zeros(
        approximation_capacity * cells_per_row,
        layout.channels,
    )
    padded[:coarse_cells] = approximation_by_rank
    approximation_ordinals = torch.arange(
        approximation_capacity,
        dtype=torch.int64,
        device=background.device,
    )
    valid_cells = (
        coarse_cells - approximation_ordinals * cells_per_row
    ).clamp(min=0, max=cells_per_row)
    approximation = SparseCoefficientRows(
        values=(
            padded.view(approximation_capacity, cells_per_row, layout.channels)
            .permute(0, 2, 1)
            .reshape(approximation_capacity, -1)
        ),
        ordinals=approximation_ordinals,
        valid_counts=(valid_cells * layout.channels).to(torch.int32),
        significant=torch.ones(
            approximation_capacity,
            dtype=torch.bool,
            device=background.device,
        ),
        successor_masks=_successor_masks(
            approximation_ordinals,
            child_ordinals,
            approximation=True,
        ),
        capacity=approximation_capacity,
    )
    scales = (approximation, *tuple(detail_rows[1:]))
    squared_sums, valid_counts = sparse_scale_statistics(scales)
    return SparseMultiLODDocument(
        layout=layout,
        scales=scales,
        ground_truth_scale_squared_sums=squared_sums,
        ground_truth_scale_valid_counts=valid_counts,
        document_rms=rms,
        relative_epsilon=relative_epsilon,
        source_parameters=source_parameters,
    )


__all__ = ["analyze_constant_sparse_raster_haar_multilod"]
