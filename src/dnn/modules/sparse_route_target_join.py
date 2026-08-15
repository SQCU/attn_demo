"""Coefficient-value lookup at counted sparse route addresses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .sparse_route_join_common import _locate_address, _zero_scalar_kernel

@dataclass(slots=True)
class SparseRouteTargetJoinWorkspace:
    """Storage for one route-selected coefficient document."""

    query_capacity: int
    value_width: int
    values: torch.Tensor
    log_critical_epsilon: torch.Tensor
    valid_counts: torch.Tensor
    present: torch.Tensor
    selected_count: torch.Tensor
    document_energy: torch.Tensor
    document_rms: torch.Tensor
    scale_squared_sums: torch.Tensor
    scale_nonzero_counts: torch.Tensor



def allocate_sparse_route_target_join_workspace(
    reference: torch.Tensor,
    *,
    query_capacity: int,
    document_capacity: int,
    scale_capacity: int,
    value_width: int,
    value_dtype: torch.dtype,
) -> SparseRouteTargetJoinWorkspace:
    """Allocate one stable target-join arena outside model forward."""

    device = reference.device
    return SparseRouteTargetJoinWorkspace(
        query_capacity=query_capacity,
        value_width=value_width,
        values=torch.empty(
            query_capacity, value_width, dtype=value_dtype, device=device
        ),
        log_critical_epsilon=torch.empty(
            query_capacity, 4, dtype=torch.float32, device=device
        ),
        valid_counts=torch.empty(
            query_capacity, dtype=torch.int32, device=device
        ),
        present=torch.empty(query_capacity, dtype=torch.bool, device=device),
        selected_count=torch.empty((), dtype=torch.int64, device=device),
        document_energy=torch.empty(
            document_capacity, dtype=torch.float32, device=device
        ),
        document_rms=torch.empty(
            document_capacity, dtype=torch.float32, device=device
        ),
        scale_squared_sums=torch.empty(
            document_capacity,
            scale_capacity,
            dtype=torch.float32,
            device=device,
        ),
        scale_nonzero_counts=torch.empty(
            document_capacity,
            scale_capacity,
            dtype=torch.int64,
            device=device,
        ),
    )


class SparseRouteTargetJoin(NamedTuple):
    """One authoritative coefficient document selected by a route."""

    values: torch.Tensor
    log_critical_epsilon: torch.Tensor
    valid_counts: torch.Tensor
    present: torch.Tensor
    selected_count: torch.Tensor
    document_rms: torch.Tensor
    scale_squared_sums: torch.Tensor
    scale_nonzero_counts: torch.Tensor


@triton.jit(
    do_not_specialize=["SOURCE_CAPACITY"],
    do_not_specialize_on_alignment=["SOURCE_CAPACITY"],
)
def _target_join_kernel(
    query_documents,
    query_scales,
    query_ordinals,
    logical_query_count,
    source_documents,
    source_scales,
    source_ordinals,
    logical_source_count,
    source_values,
    source_log_critical_epsilon,
    source_valid_counts,
    layout_geometry,
    output_values,
    output_log_critical_epsilon,
    output_valid_counts,
    output_present,
    selected_count,
    QUERY_CAPACITY: tl.constexpr,
    SOURCE_CAPACITY,
    ROW_WIDTH: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    count = tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    live = row < count
    document = tl.load(query_documents + row, mask=live, other=0)
    scale = tl.load(query_scales + row, mask=live, other=0)
    ordinal = tl.load(query_ordinals + row, mask=live, other=0)
    source, present = _locate_address(
        scale,
        document,
        ordinal,
        source_scales,
        source_documents,
        source_ordinals,
        source_count,
        SOURCE_CAPACITY,
        SEARCH_STEPS,
    )
    present &= live
    geometry = layout_geometry + document * 5
    height = tl.load(geometry, mask=live, other=0)
    width = tl.load(geometry + 1, mask=live, other=0)
    level = tl.load(geometry + 2, mask=live, other=0)
    cells_per_brick = tl.load(geometry + 3, mask=live, other=1)
    channels = tl.load(geometry + 4, mask=live, other=0)
    exponent = tl.where(scale == 0, level, level - scale + 1)
    divisor = 1 << tl.maximum(exponent, 0)
    cells = ((height + divisor - 1) // divisor) * (
        (width + divisor - 1) // divisor
    )
    valid_cells = tl.minimum(
        tl.maximum(cells - ordinal * cells_per_brick, 0),
        cells_per_brick,
    )
    absent_source_valid = valid_cells * channels * tl.where(scale == 0, 1, 3)
    source_valid = tl.load(
        source_valid_counts + source, mask=present, other=0
    )
    valid = tl.where(present, source_valid, absent_source_valid)
    value = tl.load(
        source_values + source * ROW_WIDTH + columns,
        mask=present & (columns < source_valid) & (columns < ROW_WIDTH),
        other=0.0,
    )
    tl.store(
        output_values + row * ROW_WIDTH + columns,
        value,
        mask=live & (columns < ROW_WIDTH),
    )
    edge = columns < 4
    critical = tl.load(
        source_log_critical_epsilon + source * 4 + columns,
        mask=present & edge,
        other=-87.3365447505531,
    )
    tl.store(
        output_log_critical_epsilon + row * 4 + columns,
        critical,
        mask=live & edge,
    )
    tl.store(output_valid_counts + row, valid, mask=live)
    tl.store(output_present + row, present, mask=live)
    tl.atomic_add(selected_count, 1, mask=present)


class _SparseRouteTargetJoin(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query_documents,
        query_scales,
        query_ordinals,
        logical_query_count,
        source_documents,
        source_scales,
        source_ordinals,
        logical_source_count,
        source_values,
        source_log_critical_epsilon,
        source_valid_counts,
        layout_geometry,
        workspace,
    ):
        output_values = workspace.values
        output_log_critical_epsilon = workspace.log_critical_epsilon
        output_valid_counts = workspace.valid_counts
        output_present = workspace.present
        selected_count = workspace.selected_count
        query_capacity = query_ordinals.shape[0]
        if workspace.query_capacity != query_capacity:
            raise ValueError("target join query capacity does not match")
        if workspace.value_width != source_values.shape[1]:
            raise ValueError("target join value width does not match")
        expected_values = (query_capacity, source_values.shape[1])
        if output_values.shape != expected_values:
            raise ValueError("target join value workspace has wrong geometry")
        if output_valid_counts.shape != (query_capacity,):
            raise ValueError("target join valid-count workspace is wrong")
        if output_present.shape != (query_capacity,):
            raise ValueError("target join presence workspace is wrong")
        _zero_scalar_kernel[(1,)](selected_count)
        row_programs = _row_program_count(query_capacity)
        _target_join_kernel[(row_programs,)](
            query_documents,
            query_scales,
            query_ordinals,
            logical_query_count,
            source_documents,
            source_scales,
            source_ordinals,
            logical_source_count,
            source_values,
            source_log_critical_epsilon,
            source_valid_counts,
            layout_geometry,
            output_values,
            output_log_critical_epsilon,
            output_valid_counts,
            output_present,
            selected_count,
            QUERY_CAPACITY=query_capacity,
            SOURCE_CAPACITY=source_ordinals.shape[0],
            ROW_WIDTH=source_values.shape[1],
            SEARCH_STEPS=32,
            BLOCK=triton.next_power_of_2(source_values.shape[1]),
        )
        ctx.mark_non_differentiable(
            output_values,
            output_log_critical_epsilon,
            output_valid_counts,
            output_present,
            selected_count,
        )
        return (
            output_values,
            output_log_critical_epsilon,
            output_valid_counts,
            output_present,
            selected_count,
        )

    @staticmethod
    def backward(
        ctx,
        _value_gradient,
        _field_gradient,
        _valid_count_gradient,
        _present_gradient,
        _selected_count_gradient,
    ):
        return (None,) * 13


def sparse_route_target_join(
    *,
    query_documents: torch.Tensor,
    query_scales: torch.Tensor,
    query_ordinals: torch.Tensor,
    logical_query_count: torch.Tensor,
    source_documents: torch.Tensor,
    source_scales: torch.Tensor,
    source_ordinals: torch.Tensor,
    logical_source_count: torch.Tensor,
    source_values: torch.Tensor,
    source_log_critical_epsilon: torch.Tensor,
    source_valid_counts: torch.Tensor,
    layout_geometry: torch.Tensor,
    workspace: SparseRouteTargetJoinWorkspace,
    scale_count: int,
) -> SparseRouteTargetJoin:
    """Join route addresses to coefficient values without task-side effects."""

    outputs = _SparseRouteTargetJoin.apply(
        query_documents,
        query_scales,
        query_ordinals,
        logical_query_count,
        source_documents,
        source_scales,
        source_ordinals,
        logical_source_count,
        source_values,
        source_log_critical_epsilon,
        source_valid_counts,
        layout_geometry,
        workspace,
    )
    document_count = layout_geometry.shape[0]
    return SparseRouteTargetJoin(
        *outputs,
        workspace.document_rms[:document_count],
        workspace.scale_squared_sums[:document_count, :scale_count],
        workspace.scale_nonzero_counts[:document_count, :scale_count],
    )


__all__ = [
    "SparseRouteTargetJoin",
    "SparseRouteTargetJoinWorkspace",
    "allocate_sparse_route_target_join_workspace",
    "sparse_route_target_join",
]
