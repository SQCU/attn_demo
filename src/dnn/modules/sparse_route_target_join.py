"""Coefficient-value lookup at counted sparse route addresses."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .sparse_route_join_common import (
    locate_address,
    zero_scalar_kernel,
)

class SparseRouteTargetJoinWorkspace(NamedTuple):
    """Counted indices selecting one route from the resident coefficient rows."""

    query_capacity: int
    source_positions: torch.Tensor
    source_present: torch.Tensor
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
) -> SparseRouteTargetJoinWorkspace:
    """Allocate one stable index-view arena outside model forward."""

    device = reference.device
    return SparseRouteTargetJoinWorkspace(
        query_capacity=query_capacity,
        source_positions=torch.empty(
            query_capacity, dtype=torch.int64, device=device
        ),
        source_present=torch.empty(
            query_capacity, dtype=torch.bool, device=device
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
    """One counted view into the authoritative coefficient document."""

    source_values: torch.Tensor
    source_positions: torch.Tensor
    source_present: torch.Tensor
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
    source_log_critical_epsilon,
    source_valid_counts,
    source_source_positions,
    source_source_present,
    layout_geometry,
    output_source_positions,
    output_source_present,
    output_log_critical_epsilon,
    output_valid_counts,
    output_present,
    selected_count,
    QUERY_CAPACITY: tl.constexpr,
    SOURCE_CAPACITY,
    COMPOSED: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.minimum(tl.load(logical_query_count), QUERY_CAPACITY)
    source_count = tl.minimum(tl.load(logical_source_count), SOURCE_CAPACITY)
    live = row < count
    document = tl.load(query_documents + row, mask=live, other=0)
    scale = tl.load(query_scales + row, mask=live, other=0)
    ordinal = tl.load(query_ordinals + row, mask=live, other=0)
    source, present = locate_address(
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
    mapped_source = tl.load(
        source_source_positions + source,
        mask=present & COMPOSED,
        other=source,
    )
    mapped_present = tl.load(
        source_source_present + source,
        mask=present & COMPOSED,
        other=True,
    ).to(tl.int1)
    source_present = present & mapped_present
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
    tl.store(output_source_positions + row, mapped_source, mask=live)
    tl.store(output_source_present + row, source_present, mask=live)
    for edge in range(4):
        critical = tl.load(
            source_log_critical_epsilon + source * 4 + edge,
            mask=present,
            other=-87.3365447505531,
        )
        tl.store(
            output_log_critical_epsilon + row * 4 + edge,
            critical,
            mask=live,
        )
    tl.store(output_valid_counts + row, valid, mask=live)
    tl.store(output_present + row, present, mask=live)
    tl.atomic_add(
        selected_count,
        tl.sum(present.to(tl.int64), axis=0),
    )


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
        source_log_critical_epsilon,
        source_valid_counts,
        source_source_positions,
        source_source_present,
        layout_geometry,
        workspace,
    ):
        compiling = torch.compiler.is_compiling()
        if compiling:
            # Compile-visible path: publish fresh outputs instead of the
            # caller-owned arena buffers (Inductor clones a mutated arena
            # slice through the arena's storage geometry, and returning a
            # graph-input alias leaks autograd identity across steps).  The
            # kernel writes only live rows and atomically accumulates the
            # selected count, so every fresh output starts as zeros of the
            # arena buffer's shape/dtype/device.
            output_source_positions = torch.zeros_like(
                workspace.source_positions
            )
            output_source_present = torch.zeros_like(
                workspace.source_present
            )
            output_log_critical_epsilon = torch.zeros_like(
                workspace.log_critical_epsilon
            )
            output_valid_counts = torch.zeros_like(workspace.valid_counts)
            output_present = torch.zeros_like(workspace.present)
            selected_count = torch.zeros_like(workspace.selected_count)
        else:
            output_source_positions = workspace.source_positions
            output_source_present = workspace.source_present
            output_log_critical_epsilon = workspace.log_critical_epsilon
            output_valid_counts = workspace.valid_counts
            output_present = workspace.present
            selected_count = workspace.selected_count
            # Tail must be defined on the eager path (see latent join);
            # present=0 in unwritten slots is the semantic "absent".
            output_source_positions.zero_()
            output_source_present.zero_()
            output_log_critical_epsilon.zero_()
            output_valid_counts.zero_()
            output_present.zero_()
        query_capacity = query_ordinals.shape[0]
        if workspace.query_capacity != query_capacity:
            raise ValueError("target join query capacity does not match")
        if output_valid_counts.shape != (query_capacity,):
            raise ValueError("target join valid-count workspace is wrong")
        if output_present.shape != (query_capacity,):
            raise ValueError("target join presence workspace is wrong")
        if not compiling:
            # The fresh compile-path count is already zero.
            zero_scalar_kernel[(1,)](selected_count)
        composed = source_source_positions is not None
        if source_source_positions is None:
            source_source_positions = source_ordinals
            source_source_present = source_ordinals
        row_programs = triton.cdiv(query_capacity, 128)
        _target_join_kernel[(row_programs,)](
            query_documents,
            query_scales,
            query_ordinals,
            logical_query_count,
            source_documents,
            source_scales,
            source_ordinals,
            logical_source_count,
            source_log_critical_epsilon,
            source_valid_counts,
            source_source_positions,
            source_source_present,
            layout_geometry,
            output_source_positions,
            output_source_present,
            output_log_critical_epsilon,
            output_valid_counts,
            output_present,
            selected_count,
            QUERY_CAPACITY=query_capacity,
            SOURCE_CAPACITY=source_ordinals.shape[0],
            COMPOSED=composed,
            SEARCH_STEPS=32,
            BLOCK=128,
        )
        ctx.mark_non_differentiable(
            output_source_positions,
            output_source_present,
            output_log_critical_epsilon,
            output_valid_counts,
            output_present,
            selected_count,
        )
        return (
            output_source_positions,
            output_source_present,
            output_log_critical_epsilon,
            output_valid_counts,
            output_present,
            selected_count,
        )

    @staticmethod
    def backward(
        ctx,
        _value_gradient,
        _source_present_gradient,
        _field_gradient,
        _valid_count_gradient,
        _present_gradient,
        _selected_count_gradient,
    ):
        return (None,) * 14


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
    source_source_positions: torch.Tensor | None,
    source_source_present: torch.Tensor | None,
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
        source_log_critical_epsilon,
        source_valid_counts,
        source_source_positions,
        source_source_present,
        layout_geometry,
        workspace,
    )
    document_count = layout_geometry.shape[0]
    if torch.compiler.is_compiling():
        # Compile-visible path: the statistics fields are fresh zero tensors
        # of exactly the counted geometry instead of arena slices.  They are
        # placeholders until ``selected_sparse_coefficient_statistics``
        # publishes its fresh results, which the caller rebinds onto this
        # NamedTuple, so downstream readers never touch a mutated slice of
        # the workspace arena.
        return SparseRouteTargetJoin(
            source_values,
            outputs[0],
            *outputs[1:],
            torch.zeros(
                document_count,
                dtype=workspace.document_rms.dtype,
                device=workspace.document_rms.device,
            ),
            torch.zeros(
                document_count,
                scale_count,
                dtype=workspace.scale_squared_sums.dtype,
                device=workspace.scale_squared_sums.device,
            ),
            torch.zeros(
                document_count,
                scale_count,
                dtype=workspace.scale_nonzero_counts.dtype,
                device=workspace.scale_nonzero_counts.device,
            ),
        )
    return SparseRouteTargetJoin(
        source_values,
        outputs[0],
        *outputs[1:],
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
