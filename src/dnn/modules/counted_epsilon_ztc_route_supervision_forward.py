"""Forward kernel for counted epsilon-ZTC route supervision."""

from __future__ import annotations

import triton.language as tl

import triton


@triton.jit
def _route_supervision_forward_kernel(
    locations,
    precisions,
    sequence_to_source,
    document_log_epsilon,
    target_documents,
    target_log_critical_epsilon,
    target_logical_count,
    nll_sum,
    correct_count,
    supervised_count,
    CARRIER_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    sequence_rows = start + tl.arange(0, BLOCK)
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
    nll = tl.zeros(sequence_rows.shape, tl.float32)
    field_predicted = tl.zeros(sequence_rows.shape, tl.int32)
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
        bit = (target_field_mask >> edge) & 1
        field_predicted |= (edge_logit > 0).to(tl.int32) << edge
        nll += tl.maximum(edge_logit, 0.0) - bit * edge_logit
        nll += tl.log(1.0 + tl.exp(-tl.abs(edge_logit)))
    tl.atomic_add(
        nll_sum,
        tl.sum(tl.where(source_live, nll, 0.0), axis=0),
    )
    tl.atomic_add(
        correct_count,
        tl.sum(
            tl.where(
                source_live & (field_predicted == target_field_mask), 1, 0
            ),
            axis=0,
        ),
    )
    tl.atomic_add(
        supervised_count,
        tl.sum(source_live.to(tl.int64), axis=0),
    )



__all__ = ["_route_supervision_forward_kernel"]
