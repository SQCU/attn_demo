"""Backward kernel for counted epsilon-ZTC route supervision."""

from __future__ import annotations

import triton
import triton.language as tl

from .counted_epsilon_ztc_route_supervision_primitives import _locate_target

@triton.jit(
    do_not_specialize=["TARGET_CAPACITY"],
    do_not_specialize_on_alignment=["TARGET_CAPACITY"],
)
def _route_supervision_backward_kernel(
    locations,
    precisions,
    scales,
    documents,
    ordinals,
    row_base,
    logical_count,
    document_log_epsilon,
    target_documents,
    target_scales,
    target_ordinals,
    target_successor_masks,
    target_log_critical_epsilon,
    target_logical_count,
    output_gradient,
    location_gradient,
    precision_gradient,
    ROW_CAPACITY: tl.constexpr,
    TARGET_CAPACITY,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    terminal = tl.minimum(tl.load(logical_count), ROW_CAPACITY)
    base = tl.load(row_base)
    target_count = tl.minimum(
        tl.load(target_logical_count), TARGET_CAPACITY
    )
    loss_scale = tl.load(output_gradient).to(tl.float32)
    rows = start + tl.arange(0, BLOCK)
    resident = rows < ROW_CAPACITY
    live = resident & (rows < terminal)
    scale = tl.load(scales + base + rows, mask=live, other=0)
    document = tl.load(documents + base + rows, mask=live, other=0)
    ordinal = tl.load(ordinals + base + rows, mask=live, other=0)
    target, present = _locate_target(
        document,
        scale,
        ordinal,
        target_documents,
        target_scales,
        target_ordinals,
        target_count,
        TARGET_CAPACITY,
        SEARCH_STEPS,
    )
    epsilon = tl.load(
        document_log_epsilon + document, mask=live, other=0.0
    ).to(tl.float32)
    target_field_mask = tl.zeros(rows.shape, tl.int32)
    for edge in range(4):
        target_location = tl.load(
            target_log_critical_epsilon + target * 4 + edge,
            mask=live & present,
            other=-float("inf"),
        )
        target_field_mask |= (target_location > epsilon).to(tl.int32) << edge
    for edge in range(4):
        location = tl.load(
            locations + rows * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        precision = tl.load(
            precisions + rows * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        edge_logit = (location - epsilon) * precision
        probability = 1.0 / (1.0 + tl.exp(-edge_logit))
        bit = ((target_field_mask >> edge) & 1).to(tl.float32)
        gradient = (probability - bit) * loss_scale
        tl.store(
            location_gradient + rows * 4 + edge,
            tl.where(live, gradient * precision, 0.0),
            mask=resident,
        )
        tl.store(
            precision_gradient + rows * 4 + edge,
            tl.where(live, gradient * (location - epsilon), 0.0),
            mask=resident,
        )



__all__ = ["_route_supervision_backward_kernel"]
