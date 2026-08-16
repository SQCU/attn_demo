"""Forward kernel for counted epsilon-ZTC route supervision."""

from __future__ import annotations

import triton
import triton.language as tl

from src.data.ztc_publication import (
    rejection_mask_from_logits,
    rejection_valid_child_mask,
)
from .counted_epsilon_ztc_route_supervision_primitives import _locate_target

@triton.jit(
    do_not_specialize=["TARGET_CAPACITY"],
    do_not_specialize_on_alignment=["TARGET_CAPACITY"],
)
def _route_supervision_forward_kernel(
    locations,
    precisions,
    scales,
    documents,
    ordinals,
    row_base,
    logical_count,
    document_log_epsilon,
    field_geometry,
    rejection_w_own,
    rejection_w_sibling_deviation,
    rejection_w_concentration,
    minimum_threshold_scale,
    scale_count,
    target_documents,
    target_scales,
    target_ordinals,
    target_successor_masks,
    target_log_critical_epsilon,
    target_logical_count,
    estimator_selections,
    selected_masks,
    nll_sum,
    correct_count,
    supervised_count,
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
    rows = start + tl.arange(0, BLOCK)
    live = rows < terminal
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
    target_tree_mask = tl.load(
        target_successor_masks + target, mask=live & present, other=0
    ).to(tl.int32)
    valid_mask = rejection_valid_child_mask(
        scale, ordinal, document, field_geometry, scale_count
    )
    target_field_mask = tl.zeros(rows.shape, tl.int32)
    target_location_0 = tl.load(
        target_log_critical_epsilon + target * 4,
        mask=live & present,
        other=-float("inf"),
    )
    target_location_1 = tl.load(
        target_log_critical_epsilon + target * 4 + 1,
        mask=live & present,
        other=-float("inf"),
    )
    target_location_2 = tl.load(
        target_log_critical_epsilon + target * 4 + 2,
        mask=live & present,
        other=-float("inf"),
    )
    target_location_3 = tl.load(
        target_log_critical_epsilon + target * 4 + 3,
        mask=live & present,
        other=-float("inf"),
    )
    for edge in range(4):
        target_location = tl.load(
            target_log_critical_epsilon + target * 4 + edge,
            mask=live & present,
            other=-float("inf"),
        )
        target_field_mask |= (target_location > epsilon).to(tl.int32) << edge
    location_0 = tl.load(locations + rows * 4, mask=live, other=0.0).to(tl.float32)
    location_1 = tl.load(locations + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)
    location_2 = tl.load(locations + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)
    location_3 = tl.load(locations + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)
    precision_0 = tl.load(precisions + rows * 4, mask=live, other=0.0).to(tl.float32)
    precision_1 = tl.load(precisions + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)
    precision_2 = tl.load(precisions + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)
    precision_3 = tl.load(precisions + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)
    own = tl.load(rejection_w_own + document, mask=live, other=1.0)
    sibling = tl.load(
        rejection_w_sibling_deviation + document, mask=live, other=0.0
    )
    concentration = tl.load(
        rejection_w_concentration + document, mask=live, other=0.0
    )
    force = scale + 1 < minimum_threshold_scale
    predicted = rejection_mask_from_logits(
        (location_0 - epsilon) * precision_0,
        (location_1 - epsilon) * precision_1,
        (location_2 - epsilon) * precision_2,
        (location_3 - epsilon) * precision_3,
        valid_mask,
        own,
        sibling,
        concentration,
        force,
    )
    target_selected = rejection_mask_from_logits(
        target_location_0 - epsilon,
        target_location_1 - epsilon,
        target_location_2 - epsilon,
        target_location_3 - epsilon,
        valid_mask & target_tree_mask,
        own,
        sibling,
        concentration,
        force,
    )
    nll = tl.zeros(rows.shape, tl.float32)
    field_predicted = tl.zeros(rows.shape, tl.int32)
    for edge in range(4):
        location = tl.load(
            locations + rows * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        precision = tl.load(
            precisions + rows * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        edge_logit = (location - epsilon) * precision
        bit = (target_field_mask >> edge) & 1
        field_predicted |= (edge_logit > 0).to(tl.int32) << edge
        nll += tl.maximum(edge_logit, 0.0) - bit * edge_logit
        nll += tl.log(1.0 + tl.exp(-tl.abs(edge_logit)))
    use_estimator = tl.load(
        estimator_selections + document, mask=live, other=0
    ).to(tl.int1)
    selected = tl.where(use_estimator, predicted, target_selected)
    tl.store(selected_masks + rows, selected, mask=live)
    tl.atomic_add(nll_sum, tl.sum(tl.where(live, nll, 0.0), axis=0))
    tl.atomic_add(
        correct_count,
        tl.sum(
            tl.where(live & (field_predicted == target_field_mask), 1, 0),
            axis=0,
        ),
    )
    tl.atomic_add(supervised_count, tl.sum(live.to(tl.int64), axis=0))



__all__ = ["_route_supervision_forward_kernel"]
