"""Continuous epsilon-ZTC field targets over counted sparse tree rows."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=[
        "coefficient_capacity",
        "route_capacity",
        "scale_capacity",
    ],
    do_not_specialize_on_alignment=[
        "coefficient_capacity",
        "route_capacity",
    ],
)
def _measure_sparse_ztc_critical_edges_kernel(
    coefficient_document_ids,
    coefficient_scale_ids,
    coefficient_ordinals,
    coefficient_values,
    coefficient_source_positions,
    coefficient_source_present,
    coefficient_count,
    route_document_ids,
    route_scale_ids,
    route_ordinals,
    route_count,
    critical_edge_magnitudes,
    coefficient_capacity,
    route_capacity,
    scale_capacity,
    ROW_WIDTH: tl.constexpr,
    INDEXED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    link = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    link_capacity = coefficient_capacity * scale_capacity
    physical = link < link_capacity
    row = link // scale_capacity
    hop = link - row * scale_capacity
    coefficient_rows = tl.minimum(
        tl.load(coefficient_count), coefficient_capacity
    )
    row_live = physical & (row < coefficient_rows)
    document = tl.load(
        coefficient_document_ids + row, mask=row_live, other=0
    )
    scale = tl.load(coefficient_scale_ids + row, mask=row_live, other=0)
    ordinal = tl.load(coefficient_ordinals + row, mask=row_live, other=0)
    source = tl.load(
        coefficient_source_positions + row,
        mask=row_live & INDEXED,
        other=row,
    )
    present = tl.load(
        coefficient_source_present + row,
        mask=row_live & INDEXED,
        other=True,
    ) != 0
    live = row_live & (scale > 0) & (hop < scale)
    child_scale = scale - hop
    fine_hops = tl.minimum(hop, tl.maximum(scale - 1, 0))
    child_ordinal = ordinal >> (2 * fine_hops)
    parent_scale = child_scale - 1
    parent_ordinal = tl.where(
        child_scale == 1,
        child_ordinal,
        child_ordinal >> 2,
    )
    child_slot = tl.where(child_scale == 1, 0, child_ordinal & 3)

    maximum = tl.zeros(link.shape, tl.float32)
    for column in range(ROW_WIDTH):
        maximum = tl.maximum(
            maximum,
            tl.abs(tl.load(
                coefficient_values + source * ROW_WIDTH + column,
                mask=live & present,
                other=0.0,
            ).to(tl.float32)),
        )

    route_rows = tl.minimum(tl.load(route_count), route_capacity)
    low = tl.zeros(link.shape, tl.int64)
    high = tl.where(live, route_rows, 0)
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        candidate_scale = tl.load(
            route_scale_ids + middle, mask=searching, other=0
        )
        candidate_document = tl.load(
            route_document_ids + middle, mask=searching, other=0
        )
        candidate_ordinal = tl.load(
            route_ordinals + middle, mask=searching, other=0
        )
        less = (
            (candidate_scale < parent_scale)
            | (
                (candidate_scale == parent_scale)
                & (candidate_document < document)
            )
            | (
                (candidate_scale == parent_scale)
                & (candidate_document == document)
                & (candidate_ordinal < parent_ordinal)
            )
        )
        low = tl.where(searching & less, middle + 1, low)
        high = tl.where(searching & ~less, middle, high)
        searching = live & (low < high)
    found_scale = tl.load(
        route_scale_ids + low,
        mask=live & (low < route_rows),
        other=-1,
    )
    found_document = tl.load(
        route_document_ids + low,
        mask=live & (low < route_rows),
        other=-1,
    )
    found_ordinal = tl.load(
        route_ordinals + low,
        mask=live & (low < route_rows),
        other=-1,
    )
    found = (
        live
        & (found_scale == parent_scale)
        & (found_document == document)
        & (found_ordinal == parent_ordinal)
    )
    tl.atomic_max(
        critical_edge_magnitudes + low * 4 + child_slot,
        maximum,
        mask=found,
    )


@triton.jit(
    do_not_specialize=["route_capacity"],
    do_not_specialize_on_alignment=["route_capacity"],
)
def _normalize_sparse_ztc_critical_edges_kernel(
    route_document_ids,
    route_count,
    document_rms,
    log_critical_epsilon,
    route_capacity,
    BLOCK: tl.constexpr,
):
    edge = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = edge // 4
    live = (row < route_capacity) & (row < tl.load(route_count))
    document = tl.load(route_document_ids + row, mask=live, other=0)
    magnitude = tl.load(log_critical_epsilon + edge, mask=live, other=0.0)
    rms = tl.load(document_rms + document, mask=live, other=1.0)
    relative = magnitude / tl.maximum(rms.to(tl.float32), 1.17549435e-38)
    tl.store(
        log_critical_epsilon + edge,
        tl.log(tl.maximum(relative, 1.17549435e-38)),
        mask=live,
    )


def measure_sparse_ztc_critical_edges(
    coefficient_document_ids: torch.Tensor,
    coefficient_scale_ids: torch.Tensor,
    coefficient_ordinals: torch.Tensor,
    coefficient_values: torch.Tensor,
    coefficient_count: torch.Tensor,
    route_document_ids: torch.Tensor,
    route_scale_ids: torch.Tensor,
    route_ordinals: torch.Tensor,
    route_count: torch.Tensor,
    document_rms: torch.Tensor,
    log_critical_epsilon: torch.Tensor,
    *,
    coefficient_source_positions: torch.Tensor | None = None,
    coefficient_source_present: torch.Tensor | None = None,
    scale_capacity: int,
) -> tuple[torch.Tensor] | None:
    """Publish exact continuous epsilon targets on retained graph edges.

    Eager execution zeroes and writes the caller-provided
    ``log_critical_epsilon`` in place and returns ``None``.  Under
    ``torch.compile`` that caller tensor is a workspace arena buffer that
    Inductor would treat as a mutated graph input, so the compile-visible
    path ignores it, accumulates into a fresh zero tensor of exactly the
    ``(route_capacity, 4)`` geometry the kernels address, and returns
    ``(log_critical_epsilon,)``; the caller must rebind its readers to the
    returned tensor.
    """

    compiling = torch.compiler.is_compiling()
    if compiling:
        # Compile-visible path: atomic maxima over found edges start from a
        # fresh zero field instead of zeroing a graph input in place.
        log_critical_epsilon = torch.zeros(
            route_document_ids.shape[0],
            4,
            dtype=log_critical_epsilon.dtype,
            device=log_critical_epsilon.device,
        )
    else:
        log_critical_epsilon.zero_()
    coefficient_capacity = coefficient_document_ids.shape[0]
    link_capacity = coefficient_capacity * scale_capacity
    indexed = coefficient_source_positions is not None
    if coefficient_source_positions is None:
        coefficient_source_positions = coefficient_ordinals
        coefficient_source_present = coefficient_ordinals
    _measure_sparse_ztc_critical_edges_kernel[(
        triton.cdiv(link_capacity, 128),
    )](
        coefficient_document_ids,
        coefficient_scale_ids,
        coefficient_ordinals,
        coefficient_values,
        coefficient_source_positions,
        coefficient_source_present,
        coefficient_count,
        route_document_ids,
        route_scale_ids,
        route_ordinals,
        route_count,
        log_critical_epsilon,
        coefficient_capacity,
        route_document_ids.shape[0],
        scale_capacity,
        ROW_WIDTH=coefficient_values.shape[1],
        INDEXED=indexed,
        BLOCK=128,
    )
    _normalize_sparse_ztc_critical_edges_kernel[(
        triton.cdiv(route_document_ids.shape[0] * 4, 128),
    )](
        route_document_ids,
        route_count,
        document_rms,
        log_critical_epsilon,
        route_document_ids.shape[0],
        BLOCK=128,
    )
    if compiling:
        return (log_critical_epsilon,)
    return None


__all__ = ["measure_sparse_ztc_critical_edges"]
