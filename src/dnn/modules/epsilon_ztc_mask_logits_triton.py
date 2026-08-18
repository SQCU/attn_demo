"""Counted epsilon-ZTC policy-mask publication and gradient carriers."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from src.data.ztc_publication import (
    rejection_mask_from_logits,
    rejection_valid_child_mask,
)


@triton.jit
def _forward_kernel(
    locations,
    precisions,
    scales,
    document_ids,
    ordinals,
    row_base,
    logical_row_count,
    document_log_epsilon,
    field_geometry,
    w_own,
    w_sibling_deviation,
    w_concentration,
    minimum_threshold_scale,
    scale_count,
    selected_masks,
    ROW_CAPACITY: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    base = tl.load(row_base)
    terminal = tl.minimum(tl.load(logical_row_count), ROW_CAPACITY)
    while start < terminal:
        row = start + tl.arange(0, BLOCK)
        live = row < terminal
        scale = tl.load(scales + base + row, mask=live, other=0)
        document = tl.load(document_ids + base + row, mask=live, other=0)
        ordinal = tl.load(ordinals + base + row, mask=live, other=0)
        epsilon = tl.load(document_log_epsilon + document, mask=live, other=0.0)
        valid_mask = rejection_valid_child_mask(
            scale, ordinal, document, field_geometry, scale_count
        )
        location_0 = tl.load(locations + row * 4, mask=live, other=0.0)
        location_1 = tl.load(locations + row * 4 + 1, mask=live, other=0.0)
        location_2 = tl.load(locations + row * 4 + 2, mask=live, other=0.0)
        location_3 = tl.load(locations + row * 4 + 3, mask=live, other=0.0)
        precision_0 = tl.load(precisions + row * 4, mask=live, other=0.0)
        precision_1 = tl.load(precisions + row * 4 + 1, mask=live, other=0.0)
        precision_2 = tl.load(precisions + row * 4 + 2, mask=live, other=0.0)
        precision_3 = tl.load(precisions + row * 4 + 3, mask=live, other=0.0)
        own = tl.load(w_own + document, mask=live, other=1.0)
        sibling = tl.load(
            w_sibling_deviation + document, mask=live, other=0.0
        )
        concentration = tl.load(
            w_concentration + document, mask=live, other=0.0
        )
        selected = rejection_mask_from_logits(
            (location_0 - epsilon) * precision_0,
            (location_1 - epsilon) * precision_1,
            (location_2 - epsilon) * precision_2,
            (location_3 - epsilon) * precision_3,
            valid_mask,
            own,
            sibling,
            concentration,
            scale + 1 < minimum_threshold_scale,
        )
        tl.store(selected_masks + row, selected, mask=live)
        start += ROW_PROGRAMS * BLOCK


class CountedEpsilonZTCMaskWorkspace(NamedTuple):
    """One selected-mask carrier and its gradient slabs."""

    selected_masks: torch.Tensor
    sequence_to_source: torch.Tensor
    location_gradient: torch.Tensor
    precision_gradient: torch.Tensor


def allocate_counted_epsilon_ztc_mask_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    feature_dtype: torch.dtype,
) -> CountedEpsilonZTCMaskWorkspace:
    device = reference.device
    return CountedEpsilonZTCMaskWorkspace(
        selected_masks=torch.empty(
            row_capacity, dtype=torch.uint8, device=device
        ),
        sequence_to_source=torch.empty(
            row_capacity, dtype=torch.int64, device=device
        ),
        location_gradient=torch.empty(
            row_capacity, 4, dtype=feature_dtype, device=device
        ),
        precision_gradient=torch.empty(
            row_capacity, 4, dtype=feature_dtype, device=device
        ),
    )


def fill_counted_epsilon_ztc_argmax_masks(
    locations: torch.Tensor,
    precisions: torch.Tensor,
    scales: torch.Tensor,
    document_ids: torch.Tensor,
    ordinals: torch.Tensor,
    row_base: torch.Tensor,
    logical_row_count: torch.Tensor,
    document_log_epsilon: torch.Tensor,
    field_geometry: torch.Tensor,
    w_own: torch.Tensor,
    w_sibling_deviation: torch.Tensor,
    w_concentration: torch.Tensor,
    minimum_threshold_scale: int,
    scale_count: int,
    selected_masks: torch.Tensor,
) -> tuple[torch.Tensor] | None:
    """Publish deterministic estimator masks into the counted carrier.

    Eager: writes the live rows of the caller-provided ``selected_masks``
    carrier in place and returns ``None``.

    Under ``torch.compiler.is_compiling()`` the kernel instead writes a
    fresh zero-filled ``(row_capacity,)`` mask tensor (the exact geometry
    the kernel addresses; only rows below the logical count are written)
    and returns it as a one-tuple ``(selected_masks,)``.  Callers must
    consume the returned tensor under compile instead of reading the
    carrier they passed in, which stays untouched on that path.
    """

    row_capacity = locations.shape[0]
    row_programs = min(triton.cdiv(row_capacity, 128), 128)
    compiling = torch.compiler.is_compiling()
    if compiling:
        # Compile-visible path: never hand Inductor a mutated arena slice;
        # the kernel writes only live rows, so zeros keep the tail defined.
        selected_masks = torch.zeros(
            row_capacity,
            dtype=selected_masks.dtype,
            device=selected_masks.device,
        )
    _forward_kernel[(row_programs,)](
        locations,
        precisions,
        scales,
        document_ids,
        ordinals,
        row_base,
        logical_row_count,
        document_log_epsilon,
        field_geometry,
        w_own,
        w_sibling_deviation,
        w_concentration,
        minimum_threshold_scale,
        scale_count,
        selected_masks,
        ROW_CAPACITY=row_capacity,
        ROW_PROGRAMS=row_programs,
        BLOCK=128,
    )
    if compiling:
        return (selected_masks,)
    return None


__all__ = [
    "CountedEpsilonZTCMaskWorkspace",
    "allocate_counted_epsilon_ztc_mask_workspace",
    "fill_counted_epsilon_ztc_argmax_masks",
]
