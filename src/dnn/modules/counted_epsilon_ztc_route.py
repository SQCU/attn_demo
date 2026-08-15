"""Stable-capacity epsilon-ZTC closure over flat tensor address fields."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from quack.sparse_tree_frontier import sparse_tree_frontier_out
from quack.sparse_tree_publication import sparse_tree_membership_out

from src.data.ztc_publication import (
    rejection_mask_from_logits,
    rejection_valid_child_mask,
)

from .epsilon_ztc_mask_logits_triton import (
    CountedEpsilonZTCMaskWorkspace,
    allocate_counted_epsilon_ztc_mask_workspace,
)
from .counted_epsilon_ztc_field_rvq_triton import (
    CountedEpsilonZTCFieldRVQWorkspace,
    allocate_counted_epsilon_ztc_field_rvq_workspace,
)


@dataclass(slots=True)
class CountedEpsilonZTCRouteWorkspace:
    """Two closure-wave arenas and one scale-major tensor-index slab."""

    row_capacity: int
    document_capacity: int
    scale_capacity: int
    current_document_ids: torch.Tensor
    current_ordinals: torch.Tensor
    next_document_ids: torch.Tensor
    next_ordinals: torch.Tensor
    current_count: torch.Tensor
    next_count: torch.Tensor
    current_document_offsets: torch.Tensor
    root_capacities: torch.Tensor
    next_document_counts: torch.Tensor
    rejection_candidate_counts: torch.Tensor
    selected_scale_major_masks: torch.Tensor
    publication_survive_flags: torch.Tensor
    publication_scale_document_counts: torch.Tensor
    active_scale_count: torch.Tensor
    route_document_ids: torch.Tensor
    route_scale_ids: torch.Tensor
    route_ordinals: torch.Tensor
    route_successor_masks: torch.Tensor
    logical_row_count: torch.Tensor
    scale_offsets: torch.Tensor
    scale_counts: torch.Tensor
    scale_document_offsets: torch.Tensor
    document_scale_prefixes: torch.Tensor
    content_document_offsets: torch.Tensor
    source_to_sequence: torch.Tensor
    sequence_scale_ids: torch.Tensor
    sequence_ordinals: torch.Tensor
    child_capacities: torch.Tensor
    current_scale: torch.Tensor
    candidate_row_count: torch.Tensor
    selected_row_count: torch.Tensor
    avoided_row_count: torch.Tensor
    overflow_count: torch.Tensor
    use_streaming: torch.Tensor
    status: torch.Tensor
    required_row_capacity: torch.Tensor
    field_decode: CountedEpsilonZTCFieldRVQWorkspace
    mask: CountedEpsilonZTCMaskWorkspace


def counted_route_index_wave(
    workspace: CountedEpsilonZTCRouteWorkspace,
    scale: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return one closure-wave tensor arena and its device-owned terminal."""

    if scale & 1:
        return (
            workspace.next_document_ids,
            workspace.next_ordinals,
            workspace.next_count,
        )
    return (
        workspace.current_document_ids,
        workspace.current_ordinals,
        workspace.current_count,
    )


def allocate_counted_epsilon_ztc_route_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    document_capacity: int,
    scale_capacity: int,
    latent_dim: int,
    stage_count: int,
    codebook_size: int,
    feature_dtype: torch.dtype,
) -> CountedEpsilonZTCRouteWorkspace:
    """Allocate one reusable Kcap route arena; Kcap is not a task limit."""

    device = reference.device
    rows = (row_capacity,)
    publication_rows = (row_capacity + 1,)
    def empty(dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(rows, dtype=dtype, device=device)

    def publication_empty(dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(publication_rows, dtype=dtype, device=device)

    return CountedEpsilonZTCRouteWorkspace(
        row_capacity=row_capacity,
        document_capacity=document_capacity,
        scale_capacity=scale_capacity,
        current_document_ids=empty(torch.int64),
        current_ordinals=empty(torch.int64),
        next_document_ids=empty(torch.int64),
        next_ordinals=empty(torch.int64),
        current_count=torch.zeros(1, dtype=torch.int64, device=device),
        next_count=torch.zeros(1, dtype=torch.int64, device=device),
        current_document_offsets=torch.zeros(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        root_capacities=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        next_document_counts=torch.zeros(
            document_capacity, dtype=torch.int64, device=device
        ),
        rejection_candidate_counts=torch.zeros(
            scale_capacity * document_capacity,
            dtype=torch.int32,
            device=device,
        ),
        selected_scale_major_masks=empty(torch.uint8),
        publication_survive_flags=empty(torch.uint8),
        publication_scale_document_counts=torch.empty(
            scale_capacity * document_capacity,
            dtype=torch.int64,
            device=device,
        ),
        active_scale_count=torch.empty(1, dtype=torch.int64, device=device),
        route_document_ids=publication_empty(torch.int64),
        route_scale_ids=publication_empty(torch.int64),
        route_ordinals=publication_empty(torch.int64),
        route_successor_masks=publication_empty(torch.uint8),
        logical_row_count=torch.zeros((), dtype=torch.int64, device=device),
        scale_offsets=torch.zeros(
            scale_capacity + 1, dtype=torch.int64, device=device
        ),
        scale_counts=torch.zeros(
            scale_capacity, dtype=torch.int64, device=device
        ),
        scale_document_offsets=torch.zeros(
            scale_capacity,
            document_capacity + 1,
            dtype=torch.int64,
            device=device,
        ),
        document_scale_prefixes=torch.zeros(
            scale_capacity,
            document_capacity,
            dtype=torch.int64,
            device=device,
        ),
        content_document_offsets=torch.zeros(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        source_to_sequence=empty(torch.int64),
        sequence_scale_ids=empty(torch.int64),
        sequence_ordinals=empty(torch.int64),
        child_capacities=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        current_scale=torch.empty(1, dtype=torch.int64, device=device),
        candidate_row_count=torch.empty(
            1, dtype=torch.int64, device=device
        ),
        selected_row_count=torch.empty(
            1, dtype=torch.int64, device=device
        ),
        avoided_row_count=torch.empty(
            1, dtype=torch.int64, device=device
        ),
        overflow_count=torch.empty(1, dtype=torch.int64, device=device),
        use_streaming=torch.empty(1, dtype=torch.int64, device=device),
        status=torch.zeros((), dtype=torch.int32, device=device),
        required_row_capacity=torch.zeros(
            (), dtype=torch.int64, device=device
        ),
        field_decode=allocate_counted_epsilon_ztc_field_rvq_workspace(
            reference,
            row_capacity=row_capacity,
            document_capacity=document_capacity,
            latent_dim=latent_dim,
            stage_count=stage_count,
            codebook_size=codebook_size,
            feature_dtype=feature_dtype,
        ),
        mask=allocate_counted_epsilon_ztc_mask_workspace(
            reference,
            row_capacity=row_capacity,
            feature_dtype=feature_dtype,
        ),
    )


@triton.jit(do_not_specialize=["scale"])
def _publish_index_wave_kernel(
    scale,
    current_documents,
    current_ordinals,
    current_count,
    current_document_offsets,
    scale_offsets,
    scale_counts,
    route_documents,
    route_scales,
    route_ordinals,
    scale_document_offsets,
    status,
    required_capacity,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    base = tl.minimum(tl.load(scale_offsets + scale), ROW_CAPACITY)
    exact_count = tl.load(current_count)
    count = tl.minimum(exact_count, ROW_CAPACITY - base)
    work = tl.maximum(count, DOCUMENTS + 1)
    rows = start + tl.arange(0, BLOCK)
    live = rows < count
    output = base + rows
    document = tl.load(current_documents + rows, mask=live, other=0)
    ordinal = tl.load(current_ordinals + rows, mask=live, other=0)
    tl.store(route_documents + output, document, mask=live)
    tl.store(route_scales + output, scale, mask=live)
    tl.store(route_ordinals + output, ordinal, mask=live)
    header = rows <= DOCUMENTS
    local_offset = tl.load(
        current_document_offsets + rows, mask=header, other=0
    )
    tl.store(
        scale_document_offsets
        + scale * (DOCUMENT_CAPACITY + 1)
        + rows,
        base + tl.minimum(local_offset, count),
        mask=header,
    )
    first = tl.program_id(0) == 0
    tl.store(scale_counts + scale, count, mask=first)
    tl.atomic_or(status, 1, mask=first & (exact_count > count))
    tl.atomic_max(required_capacity, base + exact_count, mask=first)


def publish_counted_route_index_wave(
    workspace: CountedEpsilonZTCRouteWorkspace,
    *,
    scale: int,
    document_count: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Publish one immutable address wave as three parallel tensor fields."""

    documents, ordinals, count = counted_route_index_wave(workspace, scale)
    row_programs = triton.cdiv(
        max(workspace.row_capacity, document_count + 1), 128
    )
    _publish_index_wave_kernel[(row_programs,)](
        scale,
        documents,
        ordinals,
        count,
        workspace.current_document_offsets,
        workspace.scale_offsets,
        workspace.scale_counts,
        workspace.route_document_ids,
        workspace.route_scale_ids,
        workspace.route_ordinals,
        workspace.scale_document_offsets,
        workspace.status,
        workspace.required_row_capacity,
        DOCUMENTS=document_count,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        ROW_CAPACITY=workspace.row_capacity,
        BLOCK=128,
    )
    return (
        workspace.route_document_ids,
        workspace.route_ordinals,
        workspace.scale_counts[scale : scale + 1],
        workspace.scale_offsets[scale : scale + 1],
        workspace.scale_document_offsets[
            scale, : document_count + 1
        ],
    )


@triton.jit(do_not_specialize=["scale_count"])
def _initialize_kernel(
    scale_count,
    field_geometry,
    current_count,
    current_document_offsets,
    root_capacities,
    scale_offsets,
    scale_document_offsets,
    next_document_counts,
    status,
    required_capacity,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.arange(0, BLOCK)
    document_live = index < DOCUMENTS
    height = tl.load(field_geometry + index * 5, mask=document_live, other=0)
    width = tl.load(field_geometry + index * 5 + 1, mask=document_live, other=0)
    level = tl.load(field_geometry + index * 5 + 2, mask=document_live, other=0)
    cells_per_brick = tl.load(
        field_geometry + index * 5 + 3, mask=document_live, other=1
    )
    span = 1 << tl.maximum(level, 0)
    cells = ((height + span - 1) // span) * ((width + span - 1) // span)
    counts = tl.where(
        document_live,
        (cells + cells_per_brick - 1) // cells_per_brick,
        0,
    )
    prefixes = tl.cumsum(counts, axis=0) - counts
    total = tl.sum(counts, axis=0)
    tl.store(current_document_offsets + index, prefixes, mask=document_live)
    tl.store(root_capacities + index, counts, mask=document_live)
    tl.store(scale_document_offsets + index, prefixes, mask=document_live)
    tl.store(next_document_counts + index, 0, mask=document_live)
    first = index == 0
    tl.store(
        current_document_offsets + DOCUMENTS + index,
        total,
        mask=first,
    )
    tl.store(
        scale_document_offsets + DOCUMENTS + index,
        total,
        mask=first,
    )
    tl.store(scale_offsets + index, 0, mask=index <= scale_count)
    tl.store(current_count, total)
    tl.store(status, 0)
    tl.store(required_capacity, total)


@triton.jit
def _fill_roots_kernel(
    current_document_offsets,
    current_count,
    current_documents,
    current_ordinals,
    status,
    DOCUMENTS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start_row = tl.program_id(0) * BLOCK
    exact = tl.load(current_count)
    terminal = tl.minimum(exact, ROW_CAPACITY)
    row = start_row + tl.arange(0, BLOCK)
    live = row < terminal
    lower = tl.zeros(row.shape, tl.int64)
    upper = DOCUMENTS + tl.zeros(row.shape, tl.int64)
    for _ in range(SEARCH_STEPS):
        middle = (lower + upper) // 2
        stop = tl.load(
            current_document_offsets + middle + 1,
            mask=live & (middle < upper),
            other=0,
        )
        before_stop = row < stop
        upper = tl.where(live & (middle < upper) & before_stop, middle, upper)
        lower = tl.where(
            live & (middle < upper) & ~before_stop,
            middle + 1,
            lower,
        )
    document = lower
    document_start = tl.load(
        current_document_offsets + document, mask=live, other=0
    )
    tl.store(current_documents + row, document, mask=live)
    tl.store(current_ordinals + row, row - document_start, mask=live)
    tl.atomic_or(
        status,
        1,
        mask=(tl.program_id(0) == 0) & (exact > ROW_CAPACITY),
    )


@triton.jit
def _locate_target(
    document,
    scale,
    ordinal,
    target_documents,
    target_scales,
    target_ordinals,
    target_count,
    TARGET_CAPACITY,
    SEARCH_STEPS: tl.constexpr,
):
    lower = tl.zeros(document.shape, tl.int64)
    upper = target_count + tl.zeros(document.shape, tl.int64)
    for _ in range(SEARCH_STEPS):
        middle = (lower + upper) // 2
        probe = middle < upper
        bounded = tl.minimum(middle, TARGET_CAPACITY - 1)
        probe_scale = tl.load(target_scales + bounded, mask=probe, other=0)
        probe_document = tl.load(
            target_documents + bounded, mask=probe, other=0
        )
        probe_ordinal = tl.load(target_ordinals + bounded, mask=probe, other=0)
        before = (probe_scale < scale) | (
            (probe_scale == scale)
            & (
                (probe_document < document)
                | ((probe_document == document) & (probe_ordinal < ordinal))
            )
        )
        lower = tl.where(probe & before, middle + 1, lower)
        upper = tl.where(probe & ~before, middle, upper)
    bounded = tl.minimum(lower, TARGET_CAPACITY - 1)
    probe_scale = tl.load(target_scales + bounded, mask=lower < target_count, other=-1)
    probe_document = tl.load(
        target_documents + bounded, mask=lower < target_count, other=-1
    )
    probe_ordinal = tl.load(
        target_ordinals + bounded, mask=lower < target_count, other=-1
    )
    present = (
        (lower < target_count)
        & (probe_scale == scale)
        & (probe_document == document)
        & (probe_ordinal == ordinal)
    )
    return bounded, present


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


class _CountedRouteSupervision(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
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
        workspace,
    ):
        selected_masks = workspace.selected_masks
        location_gradient = workspace.location_gradient
        precision_gradient = workspace.precision_gradient
        nll_sum = torch.zeros((), dtype=torch.float32, device=locations.device)
        correct_count = torch.zeros(
            (), dtype=torch.int64, device=locations.device
        )
        supervised_count = torch.zeros_like(correct_count)
        ctx.mark_non_differentiable(
            selected_masks, correct_count, supervised_count
        )
        row_programs = triton.cdiv(selected_masks.shape[0], 128)
        _route_supervision_forward_kernel[(row_programs,)](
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
            ROW_CAPACITY=selected_masks.shape[0],
            TARGET_CAPACITY=target_ordinals.shape[0],
            SEARCH_STEPS=32,
            BLOCK=128,
        )
        ctx.save_for_backward(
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
        )
        ctx.row_capacity = selected_masks.shape[0]
        ctx.location_gradient = location_gradient
        ctx.precision_gradient = precision_gradient
        return selected_masks, nll_sum, correct_count, supervised_count

    @staticmethod
    def backward(
        ctx,
        _selected_gradient,
        nll_gradient,
        _correct_gradient,
        _count_gradient,
    ):
        operands = ctx.saved_tensors
        locations, precisions = operands[:2]
        scales, documents, ordinals, row_base, logical_count = operands[2:7]
        document_log_epsilon = operands[7]
        target_operands = operands[8:]
        target_ordinals = target_operands[2]
        row_programs = triton.cdiv(ctx.row_capacity, 128)
        _route_supervision_backward_kernel[(row_programs,)](
            locations,
            precisions,
            scales,
            documents,
            ordinals,
            row_base,
            logical_count,
            document_log_epsilon,
            *target_operands,
            nll_gradient,
            ctx.location_gradient,
            ctx.precision_gradient,
            ROW_CAPACITY=ctx.row_capacity,
            TARGET_CAPACITY=target_ordinals.shape[0],
            SEARCH_STEPS=32,
            BLOCK=128,
        )
        return (
            ctx.location_gradient,
            ctx.precision_gradient,
        ) + (None,) * 20


def counted_route_supervision(
    locations: torch.Tensor,
    precisions: torch.Tensor,
    scales: torch.Tensor,
    documents: torch.Tensor,
    ordinals: torch.Tensor,
    row_base: torch.Tensor,
    logical_count: torch.Tensor,
    document_log_epsilon: torch.Tensor,
    field_geometry: torch.Tensor,
    rejection_w_own: torch.Tensor,
    rejection_w_sibling_deviation: torch.Tensor,
    rejection_w_concentration: torch.Tensor,
    minimum_threshold_scale: int,
    scale_count: int,
    target_documents: torch.Tensor,
    target_scales: torch.Tensor,
    target_ordinals: torch.Tensor,
    target_successor_masks: torch.Tensor,
    target_log_critical_epsilon: torch.Tensor,
    target_logical_count: torch.Tensor,
    estimator_selections: torch.Tensor,
    workspace: CountedEpsilonZTCMaskWorkspace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Direct GT categorical objective over one counted address slab."""

    return _CountedRouteSupervision.apply(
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
        workspace,
    )


@triton.jit(do_not_specialize=["scale", "scale_count"])
def _select_publish_count_block(
    row,
    scale,
    scale_count,
    current_documents,
    current_ordinals,
    current_count,
    current_document_offsets,
    selected_masks,
    field_geometry,
    scale_offsets,
    route_documents,
    route_scales,
    route_ordinals,
    route_masks,
    child_capacities,
    status,
    required_capacity,
    DOCUMENTS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
):
    count = tl.load(current_count)
    logical = row < count
    live = logical & (row < ROW_CAPACITY)
    document = tl.load(current_documents + row, mask=live, other=0)
    ordinal = tl.load(current_ordinals + row, mask=live, other=0)
    route_base = tl.load(scale_offsets + scale)
    output = route_base + row
    output_live = live & (output < ROW_CAPACITY)
    selected = tl.load(selected_masks + row, mask=live, other=0).to(tl.int32)
    geometry = field_geometry + document * 5
    height = tl.load(geometry, mask=live, other=0)
    width = tl.load(geometry + 1, mask=live, other=0)
    level = tl.load(geometry + 2, mask=live, other=0)
    cells_per_brick = tl.load(geometry + 3, mask=live, other=1)
    admitted = tl.load(geometry + 4, mask=live, other=0)
    child_scale = scale + 1
    exponent = tl.where(child_scale <= 1, level, level - child_scale + 1)
    span = 1 << tl.maximum(exponent, 0)
    cells = ((height + span - 1) // span) * ((width + span - 1) // span)
    child_capacity = tl.where(
        live & (child_scale < admitted),
        (cells + cells_per_brick - 1) // cells_per_brick,
        0,
    )
    valid_bits = tl.zeros(row.shape, tl.int32)
    for slot in range(4):
        detail_valid = (ordinal * 4 + slot) < child_capacity
        root_valid = (slot == 0) & (ordinal < child_capacity)
        valid_bits |= tl.where(
            scale == 0, root_valid, detail_valid
        ).to(tl.int32) << slot
    selected &= tl.where(
        scale + 1 < scale_count, valid_bits, 0
    )
    tl.atomic_or(
        status + row * 0,
        tl.full(row.shape, 1, tl.int32),
        mask=logical & ~output_live,
    )
    tl.atomic_max(
        required_capacity + row * 0,
        output + 1,
        mask=logical,
    )
    tl.store(route_documents + output, document, mask=output_live)
    tl.store(route_scales + output, scale, mask=output_live)
    tl.store(route_ordinals + output, ordinal, mask=output_live)
    tl.store(route_masks + output, selected, mask=output_live)
    document_start = tl.load(
        current_document_offsets + document, mask=live, other=-1
    )
    tl.store(
        child_capacities + document,
        child_capacity,
        mask=live & (row == document_start),
    )


@triton.jit(do_not_specialize=["scale", "scale_count"])
def _select_publish_count_kernel(
    scale,
    scale_count,
    current_scale_output,
    current_documents,
    current_ordinals,
    current_count,
    current_document_offsets,
    selected_masks,
    field_geometry,
    scale_offsets,
    route_documents,
    route_scales,
    route_ordinals,
    route_masks,
    child_capacities,
    status,
    required_capacity,
    DOCUMENTS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    terminal = tl.minimum(tl.load(current_count), ROW_CAPACITY)
    row = start + tl.arange(0, BLOCK)
    tl.store(
        current_scale_output,
        scale,
        mask=tl.program_id(0) == 0,
    )
    _select_publish_count_block(
        row,
        scale,
        scale_count,
        current_documents,
        current_ordinals,
        current_count,
        current_document_offsets,
        selected_masks,
        field_geometry,
        scale_offsets,
        route_documents,
        route_scales,
        route_ordinals,
        route_masks,
        child_capacities,
        status,
        required_capacity,
        DOCUMENTS,
        ROW_CAPACITY,
    )


@triton.jit(do_not_specialize=["scale"])
def _finish_scale_kernel(
    scale,
    current_count,
    next_count,
    overflow_count,
    scale_offsets,
    logical_count,
    status,
    required_capacity,
    ROW_CAPACITY: tl.constexpr,
):
    base = tl.load(scale_offsets + scale)
    count = tl.load(current_count)
    exact_next_count = tl.load(next_count) + tl.load(overflow_count)
    exact_stop = base + count
    stop = tl.minimum(exact_stop, ROW_CAPACITY)
    tl.store(scale_offsets + scale + 1, stop)
    tl.store(logical_count, stop)
    tl.atomic_or(
        status,
        1,
        mask=(exact_stop > ROW_CAPACITY) | (tl.load(overflow_count) > 0),
    )
    tl.atomic_max(required_capacity, exact_stop + exact_next_count)


@triton.jit(do_not_specialize=["scale"])
def _next_offsets_kernel(
    scale,
    counts,
    offsets,
    scale_offsets,
    scale_document_offsets,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    base = tl.load(scale_offsets + scale)
    count = tl.load(counts + document, mask=live, other=0)
    prefix = tl.cumsum(count, axis=0) - count
    total = tl.sum(count, axis=0)
    tl.store(offsets + document, prefix, mask=live)
    tl.store(
        scale_document_offsets + scale * (DOCUMENT_CAPACITY + 1) + document,
        base + prefix,
        mask=live,
    )
    first = document == 0
    tl.store(offsets + DOCUMENTS + document, total, mask=first)
    tl.store(
        scale_document_offsets
        + scale * (DOCUMENT_CAPACITY + 1)
        + DOCUMENTS
        + document,
        base + total,
        mask=first,
    )


@triton.jit
def _final_layout_kernel(
    route_documents,
    route_scales,
    route_ordinals,
    logical_count,
    scale_document_offsets,
    document_scale_prefixes,
    content_document_offsets,
    source_to_sequence,
    sequence_scale_ids,
    sequence_ordinals,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    terminal = tl.minimum(tl.load(logical_count), ROW_CAPACITY)
    row = start + tl.arange(0, BLOCK)
    live = row < terminal
    document = tl.load(route_documents + row, mask=live, other=0)
    scale = tl.load(route_scales + row, mask=live, other=0)
    ordinal = tl.load(route_ordinals + row, mask=live, other=0)
    local = row - tl.load(
        scale_document_offsets
        + scale * (DOCUMENT_CAPACITY + 1)
        + document,
        mask=live,
        other=0,
    )
    preceding = tl.load(
        document_scale_prefixes + scale * DOCUMENT_CAPACITY + document,
        mask=live,
        other=0,
    )
    sequence = tl.load(
        content_document_offsets + document, mask=live, other=0
    ) + preceding + local
    tl.store(source_to_sequence + row, sequence, mask=live)
    tl.store(sequence_scale_ids + sequence, scale, mask=live)
    tl.store(sequence_ordinals + sequence, ordinal, mask=live)


@triton.jit(do_not_specialize=["scale_count"])
def _document_scale_prefixes_kernel(
    scale_count,
    scale_document_offsets,
    document_scale_prefixes,
    document_counts,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    scale = tl.arange(0, SCALE_BLOCK)
    live = (document < DOCUMENTS) & (scale < scale_count)
    start = tl.load(
        scale_document_offsets
        + scale * (DOCUMENT_CAPACITY + 1)
        + document,
        mask=live,
        other=0,
    )
    stop = tl.load(
        scale_document_offsets
        + scale * (DOCUMENT_CAPACITY + 1)
        + document
        + 1,
        mask=live,
        other=0,
    )
    count = stop - start
    prefix = tl.cumsum(count, axis=0) - count
    tl.store(
        document_scale_prefixes + scale * DOCUMENT_CAPACITY + document,
        prefix,
        mask=live,
    )
    tl.store(document_counts + document, tl.sum(count, axis=0), mask=document < DOCUMENTS)


@triton.jit
def _document_offsets_kernel(
    document_counts,
    content_document_offsets,
    DOCUMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    count = tl.load(document_counts + document, mask=live, other=0)
    prefix = tl.cumsum(count, axis=0) - count
    tl.store(content_document_offsets + document, prefix, mask=live)
    tl.store(
        content_document_offsets + DOCUMENTS + document,
        tl.sum(count, axis=0),
        mask=document == 0,
    )


def initialize_counted_route(
    workspace: CountedEpsilonZTCRouteWorkspace,
    field_geometry: torch.Tensor,
    *,
    document_count: int,
    scale_count: int,
) -> None:
    """Initialize root addresses and all device-owned route metadata."""

    _initialize_kernel[(1,)](
        scale_count,
        field_geometry,
        workspace.current_count,
        workspace.current_document_offsets,
        workspace.root_capacities,
        workspace.scale_offsets,
        workspace.scale_document_offsets,
        workspace.next_document_counts,
        workspace.status,
        workspace.required_row_capacity,
        DOCUMENTS=document_count,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        BLOCK=triton.next_power_of_2(max(
            workspace.document_capacity,
            workspace.scale_capacity + 1,
        )),
    )
    root_programs = triton.cdiv(workspace.row_capacity, 128)
    _fill_roots_kernel[(root_programs,)](
        workspace.current_document_offsets,
        workspace.current_count,
        workspace.current_document_ids,
        workspace.current_ordinals,
        workspace.status,
        DOCUMENTS=document_count,
        ROW_CAPACITY=workspace.row_capacity,
        SEARCH_STEPS=max(1, document_count.bit_length()),
        BLOCK=128,
    )


def advance_counted_route(
    workspace: CountedEpsilonZTCRouteWorkspace,
    selected_masks: torch.Tensor,
    field_geometry: torch.Tensor,
    minimum_stream_scale: torch.Tensor,
    avoided_row_threshold: torch.Tensor,
    *,
    scale: int,
    scale_count: int,
    document_count: int,
) -> None:
    """Publish one address wave and compact selected child addresses."""

    row_capacity = workspace.row_capacity
    if scale & 1:
        current_documents = workspace.next_document_ids
        current_ordinals = workspace.next_ordinals
        current_count = workspace.next_count
        next_documents = workspace.current_document_ids
        next_ordinals = workspace.current_ordinals
        next_count = workspace.current_count
    else:
        current_documents = workspace.current_document_ids
        current_ordinals = workspace.current_ordinals
        current_count = workspace.current_count
        next_documents = workspace.next_document_ids
        next_ordinals = workspace.next_ordinals
        next_count = workspace.next_count
    row_programs = triton.cdiv(row_capacity, 128)
    _select_publish_count_kernel[(row_programs,)](
        scale,
        scale_count,
        workspace.current_scale,
        current_documents,
        current_ordinals,
        current_count,
        workspace.current_document_offsets,
        selected_masks,
        field_geometry,
        workspace.scale_offsets,
        workspace.route_document_ids,
        workspace.route_scale_ids,
        workspace.route_ordinals,
        workspace.route_successor_masks,
        workspace.child_capacities,
        workspace.status,
        workspace.required_row_capacity,
        DOCUMENTS=document_count,
        ROW_CAPACITY=row_capacity,
        BLOCK=128,
    )
    sparse_tree_frontier_out(
        current_ordinals,
        current_documents,
        current_count,
        selected_masks,
        workspace.child_capacities,
        workspace.current_scale,
        minimum_stream_scale,
        avoided_row_threshold,
        workspace.route_successor_masks,
        workspace.scale_offsets[scale : scale + 1],
        next_ordinals,
        next_documents,
        workspace.next_document_counts,
        next_count,
        workspace.candidate_row_count,
        workspace.selected_row_count,
        workspace.avoided_row_count,
        workspace.overflow_count,
        workspace.use_streaming,
    )
    _finish_scale_kernel[(1,)](
        scale,
        current_count,
        next_count,
        workspace.overflow_count,
        workspace.scale_offsets,
        workspace.logical_row_count,
        workspace.status,
        workspace.required_row_capacity,
        ROW_CAPACITY=row_capacity,
    )
    if scale + 1 < scale_count:
        _next_offsets_kernel[(1,)](
            scale + 1,
            workspace.next_document_counts,
            workspace.current_document_offsets,
            workspace.scale_offsets,
            workspace.scale_document_offsets,
            DOCUMENTS=document_count,
            DOCUMENT_CAPACITY=workspace.document_capacity,
            BLOCK=triton.next_power_of_2(workspace.document_capacity),
        )


def finalize_counted_route(
    workspace: CountedEpsilonZTCRouteWorkspace,
    *,
    document_count: int,
    scale_count: int,
) -> None:
    """Derive document-major sequence placement from counted scale rows."""

    _document_scale_prefixes_kernel[(document_count,)](
        scale_count,
        workspace.scale_document_offsets,
        workspace.document_scale_prefixes,
        workspace.next_document_counts,
        DOCUMENTS=document_count,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        SCALE_BLOCK=triton.next_power_of_2(workspace.scale_capacity),
    )
    _document_offsets_kernel[(1,)](
        workspace.next_document_counts,
        workspace.content_document_offsets,
        DOCUMENTS=document_count,
        BLOCK=triton.next_power_of_2(workspace.document_capacity),
    )
    row_programs = triton.cdiv(workspace.row_capacity, 128)
    _final_layout_kernel[(row_programs,)](
        workspace.route_document_ids,
        workspace.route_scale_ids,
        workspace.route_ordinals,
        workspace.logical_row_count,
        workspace.scale_document_offsets,
        workspace.document_scale_prefixes,
        workspace.content_document_offsets,
        workspace.source_to_sequence,
        workspace.sequence_scale_ids,
        workspace.sequence_ordinals,
        DOCUMENTS=document_count,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        ROW_CAPACITY=workspace.row_capacity,
        BLOCK=128,
    )


def publish_counted_selected_route(
    workspace: CountedEpsilonZTCRouteWorkspace,
    *,
    source_document_ids: torch.Tensor,
    source_scale_ids: torch.Tensor,
    source_ordinals: torch.Tensor,
    source_logical_row_count: torch.Tensor,
    selected_successor_masks: torch.Tensor,
    document_count: int,
    scale_count: int,
) -> None:
    """Publish all selected carrier rows in one scale-parallel transaction."""

    source_scale_ids = source_scale_ids[: workspace.row_capacity]
    source_document_ids = source_document_ids[: workspace.row_capacity]
    source_ordinals = source_ordinals[: workspace.row_capacity]
    selected_successor_masks = selected_successor_masks[
        : workspace.row_capacity
    ]
    sparse_tree_membership_out(
        source_scale_ids,
        source_document_ids,
        source_ordinals,
        source_logical_row_count,
        selected_successor_masks,
        workspace.publication_survive_flags,
    )
    survive = workspace.publication_survive_flags.to(torch.int64)
    inclusive_rows = survive.cumsum(0)
    destinations = torch.where(
        survive.ne(0),
        inclusive_rows - 1,
        torch.full_like(inclusive_rows, workspace.row_capacity),
    )
    workspace.route_scale_ids.index_copy_(
        0, destinations, source_scale_ids
    )
    workspace.route_document_ids.index_copy_(
        0, destinations, source_document_ids
    )
    workspace.route_ordinals.index_copy_(0, destinations, source_ordinals)
    workspace.route_successor_masks.index_copy_(
        0, destinations, selected_successor_masks
    )

    group_counts = workspace.publication_scale_document_counts
    group_counts.zero_()
    group_indices = torch.where(
        survive.ne(0),
        source_scale_ids * workspace.document_capacity + source_document_ids,
        torch.zeros_like(source_scale_ids),
    )
    group_counts.scatter_add_(0, group_indices, survive)
    counts = group_counts.view(
        workspace.scale_capacity, workspace.document_capacity
    )
    inclusive_groups = group_counts.cumsum(0).view_as(counts)
    exclusive_groups = inclusive_groups - counts
    workspace.scale_document_offsets[
        :scale_count, :document_count
    ].copy_(exclusive_groups[:scale_count, :document_count])
    workspace.scale_document_offsets[
        :scale_count, document_count
    ].copy_(inclusive_groups[:scale_count, document_count - 1])
    workspace.scale_offsets[:scale_count].copy_(
        exclusive_groups[:scale_count, 0]
    )
    terminal = inclusive_groups[scale_count - 1, document_count - 1]
    workspace.scale_offsets[scale_count].copy_(terminal)
    workspace.logical_row_count.copy_(terminal)
    workspace.root_capacities[:document_count].copy_(
        counts[0, :document_count]
    )
    workspace.status.copy_(
        source_logical_row_count.gt(workspace.row_capacity).to(torch.int32)
    )
    workspace.required_row_capacity.copy_(
        torch.maximum(terminal, source_logical_row_count)
    )
    finalize_counted_route(
        workspace,
        document_count=document_count,
        scale_count=scale_count,
    )


__all__ = [
    "CountedEpsilonZTCRouteWorkspace",
    "advance_counted_route",
    "allocate_counted_epsilon_ztc_route_workspace",
    "counted_route_supervision",
    "finalize_counted_route",
    "counted_route_index_wave",
    "initialize_counted_route",
    "publish_counted_selected_route",
    "publish_counted_route_index_wave",
]
