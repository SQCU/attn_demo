"""Backward kernel for counted epsilon-ZTC route supervision."""

from __future__ import annotations

import triton.language as tl

import triton


@triton.jit
def _route_supervision_backward_kernel(
    locations,
    precisions,
    sequence_to_source,
    document_log_epsilon,
    target_documents,
    target_log_critical_epsilon,
    target_logical_count,
    output_gradient,
    location_gradient,
    precision_gradient,
    CARRIER_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    loss_scale = tl.load(output_gradient).to(tl.float32)
    sequence_rows = start + tl.arange(0, BLOCK)
    resident = sequence_rows < CARRIER_CAPACITY
    target_count = tl.minimum(tl.load(target_logical_count), CARRIER_CAPACITY)
    live = sequence_rows < target_count
    source_rows = tl.load(sequence_to_source + sequence_rows, mask=live, other=0)
    source_live = live & (source_rows < target_count)
    document = tl.load(target_documents + source_rows, mask=source_live, other=0)
    epsilon = tl.load(
        document_log_epsilon + document, mask=source_live, other=0.0
    ).to(tl.float32)
    target_field_mask = tl.zeros(sequence_rows.shape, tl.int32)
    for edge in range(4):
        target_location = tl.load(
            target_log_critical_epsilon + source_rows * 4 + edge,
            mask=source_live,
            other=-float("inf"),
        )
        target_field_mask |= (target_location > epsilon).to(tl.int32) << edge
    for edge in range(4):
        location = tl.load(
            locations + sequence_rows * 4 + edge,
            mask=source_live,
            other=0.0,
        ).to(tl.float32)
        precision = tl.load(
            precisions + sequence_rows * 4 + edge,
            mask=source_live,
            other=0.0,
        ).to(tl.float32)
        edge_logit = (location - epsilon) * precision
        probability = 1.0 / (1.0 + tl.exp(-edge_logit))
        bit = ((target_field_mask >> edge) & 1).to(tl.float32)
        gradient = (probability - bit) * loss_scale
        tl.store(
            location_gradient + sequence_rows * 4 + edge,
            tl.where(source_live, gradient * precision, 0.0),
            mask=resident,
        )
        tl.store(
            precision_gradient + sequence_rows * 4 + edge,
            tl.where(source_live, gradient * (location - epsilon), 0.0),
            mask=resident,
        )



__all__ = ["_route_supervision_backward_kernel"]
