"""Stable-capacity device program for epsilon-ZTC tree transitions."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


SCAN_BLOCK = 1024


@dataclass(slots=True)
class CountedEpsilonZTCRouteWorkspace:
    """Two frontier arenas and one scale-major route publication."""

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
    next_document_counts: torch.Tensor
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
    scan_counts: torch.Tensor
    scan_prefixes: torch.Tensor
    scan_block_sums: torch.Tensor
    scan_block_prefixes: torch.Tensor
    status: torch.Tensor
    required_row_capacity: torch.Tensor


def counted_route_frontier(
    workspace: CountedEpsilonZTCRouteWorkspace,
    scale: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the fixed arena and device count selected by scale parity."""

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
) -> CountedEpsilonZTCRouteWorkspace:
    """Allocate one reusable Kcap route arena; Kcap is not a task limit."""

    device = reference.device
    rows = (row_capacity,)
    scan_blocks = (row_capacity + SCAN_BLOCK - 1) // SCAN_BLOCK

    def empty(dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(rows, dtype=dtype, device=device)

    return CountedEpsilonZTCRouteWorkspace(
        row_capacity=row_capacity,
        document_capacity=document_capacity,
        scale_capacity=scale_capacity,
        current_document_ids=empty(torch.int64),
        current_ordinals=empty(torch.int64),
        next_document_ids=empty(torch.int64),
        next_ordinals=empty(torch.int64),
        current_count=torch.zeros((), dtype=torch.int64, device=device),
        next_count=torch.zeros((), dtype=torch.int64, device=device),
        current_document_offsets=torch.zeros(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        next_document_counts=torch.zeros(
            document_capacity, dtype=torch.int64, device=device
        ),
        route_document_ids=empty(torch.int64),
        route_scale_ids=empty(torch.int64),
        route_ordinals=empty(torch.int64),
        route_successor_masks=empty(torch.uint8),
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
        scan_counts=empty(torch.int32),
        scan_prefixes=empty(torch.int64),
        scan_block_sums=torch.empty(
            scan_blocks, dtype=torch.int64, device=device
        ),
        scan_block_prefixes=torch.empty(
            scan_blocks, dtype=torch.int64, device=device
        ),
        status=torch.zeros((), dtype=torch.int32, device=device),
        required_row_capacity=torch.zeros(
            (), dtype=torch.int64, device=device
        ),
    )


@triton.jit
def _publish_frontier_kernel(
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
    SCALE: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = tl.minimum(tl.load(scale_offsets + SCALE), ROW_CAPACITY)
    exact_count = tl.load(current_count)
    count = tl.minimum(exact_count, ROW_CAPACITY - base)
    live = rows < count
    output = base + rows
    document = tl.load(current_documents + rows, mask=live, other=0)
    ordinal = tl.load(current_ordinals + rows, mask=live, other=0)
    tl.store(route_documents + output, document, mask=live)
    tl.store(route_scales + output, SCALE, mask=live)
    tl.store(route_ordinals + output, ordinal, mask=live)
    header = rows <= DOCUMENTS
    local_offset = tl.load(
        current_document_offsets + rows, mask=header, other=0
    )
    tl.store(
        scale_document_offsets
        + SCALE * (DOCUMENT_CAPACITY + 1)
        + rows,
        base + tl.minimum(local_offset, count),
        mask=header,
    )
    tl.store(scale_counts + SCALE, count, mask=rows == 0)
    tl.atomic_or(status, 1, mask=(rows == 0) & (exact_count > count))
    tl.atomic_max(
        required_capacity,
        base + exact_count,
        mask=rows == 0,
    )


def publish_counted_route_frontier(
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
    """Publish one immutable scale-major frontier before differentiable use."""

    documents, ordinals, count = counted_route_frontier(workspace, scale)
    _publish_frontier_kernel[(
        triton.cdiv(
            max(workspace.row_capacity, document_count + 1), 128
        ),
    )](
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
        SCALE=scale,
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


@triton.jit
def _initialize_kernel(
    root_capacities,
    current_count,
    current_document_offsets,
    scale_offsets,
    scale_document_offsets,
    next_document_counts,
    status,
    required_capacity,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    SCALES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    count = tl.load(root_capacities + document, mask=live, other=0)
    prefix = tl.cumsum(count, axis=0) - count
    total = tl.sum(count, axis=0)
    tl.store(current_document_offsets + document, prefix, mask=live)
    tl.store(current_document_offsets + DOCUMENTS, total, mask=document == 0)
    tl.store(scale_document_offsets + document, prefix, mask=live)
    tl.store(scale_document_offsets + DOCUMENTS, total, mask=document == 0)
    tl.store(next_document_counts + document, 0, mask=document < DOCUMENT_CAPACITY)
    for scale in range(SCALES + 1):
        tl.store(scale_offsets + scale, 0, mask=document == 0)
    tl.store(current_count, total, mask=document == 0)
    tl.store(status, 0, mask=document == 0)
    tl.store(required_capacity, total, mask=document == 0)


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
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    logical = row < tl.load(current_count)
    live = logical & (row < ROW_CAPACITY)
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
        lower = tl.where(live & (middle < upper) & ~before_stop, middle + 1, lower)
    document = lower
    start = tl.load(
        current_document_offsets + document, mask=live, other=0
    )
    tl.atomic_or(status, 1, mask=logical & ~live)
    tl.store(current_documents + row, document, mask=live)
    tl.store(current_ordinals + row, row - start, mask=live)


@triton.jit
def _reset_document_counts_kernel(
    counts,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    tl.store(counts + document, 0, mask=document < DOCUMENT_CAPACITY)


@triton.jit
def _locate_target(
    document,
    scale,
    ordinal,
    target_documents,
    target_scales,
    target_ordinals,
    target_count,
    TARGET_CAPACITY: tl.constexpr,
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


@triton.jit
def _route_uniform(key, counter, scale, ordinal):
    """Counter-based uniform keyed by document and exact tree address."""

    value = key.to(tl.uint64) ^ counter.to(tl.uint64)
    value ^= ordinal.to(tl.uint64) + tl.full(
        ordinal.shape, 0x9E3779B97F4A7C15, tl.uint64
    ) * (scale + 1)
    value ^= value >> 30
    value *= tl.full(value.shape, 0xBF58476D1CE4E5B9, tl.uint64)
    value ^= value >> 27
    value *= tl.full(value.shape, 0x94D049BB133111EB, tl.uint64)
    value ^= value >> 31
    return ((value >> 40) & 0xFFFFFF).to(tl.float32) * (1.0 / 16777216.0)


@triton.jit
def _route_supervision_forward_kernel(
    logits,
    documents,
    ordinals,
    row_base,
    logical_count,
    target_documents,
    target_scales,
    target_ordinals,
    target_masks,
    target_logical_count,
    nll_sum,
    correct_count,
    supervised_count,
    SCALE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    TARGET_CAPACITY: tl.constexpr,
    CATEGORY_COUNT: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = rows < tl.minimum(tl.load(logical_count), ROW_CAPACITY)
    base = tl.load(row_base)
    document = tl.load(documents + base + rows, mask=live, other=0)
    ordinal = tl.load(ordinals + base + rows, mask=live, other=0)
    target_count = tl.minimum(
        tl.load(target_logical_count), TARGET_CAPACITY
    )
    target, present = _locate_target(
        document,
        SCALE + tl.zeros(document.shape, tl.int64),
        ordinal,
        target_documents,
        target_scales,
        target_ordinals,
        target_count,
        TARGET_CAPACITY,
        SEARCH_STEPS,
    )
    target_mask = tl.load(
        target_masks + target, mask=live & present, other=0
    ).to(tl.int32)
    maximum = tl.full(rows.shape, -float("inf"), tl.float32)
    predicted = tl.zeros(rows.shape, tl.int32)
    for category in range(CATEGORY_COUNT):
        value = tl.load(
            logits + rows * CATEGORY_COUNT + category,
            mask=live,
            other=-float("inf"),
        ).to(tl.float32)
        better = value > maximum
        predicted = tl.where(better, category, predicted)
        maximum = tl.maximum(maximum, value)
    normalizer = tl.zeros(rows.shape, tl.float32)
    target_logit = tl.zeros(rows.shape, tl.float32)
    for category in range(CATEGORY_COUNT):
        value = tl.load(
            logits + rows * CATEGORY_COUNT + category,
            mask=live,
            other=-float("inf"),
        ).to(tl.float32)
        normalizer += tl.exp(value - maximum)
        target_logit = tl.where(target_mask == category, value, target_logit)
    nll = maximum + tl.log(normalizer) - target_logit
    tl.atomic_add(nll_sum, tl.sum(tl.where(live, nll, 0.0), axis=0))
    tl.atomic_add(
        correct_count,
        tl.sum(tl.where(live & (predicted == target_mask), 1, 0), axis=0),
    )
    tl.atomic_add(supervised_count, tl.sum(live.to(tl.int64), axis=0))


@triton.jit
def _route_supervision_backward_kernel(
    logits,
    documents,
    ordinals,
    row_base,
    logical_count,
    target_documents,
    target_scales,
    target_ordinals,
    target_masks,
    target_logical_count,
    output_gradient,
    logits_gradient,
    SCALE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    TARGET_CAPACITY: tl.constexpr,
    CATEGORY_COUNT: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = rows < tl.minimum(tl.load(logical_count), ROW_CAPACITY)
    base = tl.load(row_base)
    document = tl.load(documents + base + rows, mask=live, other=0)
    ordinal = tl.load(ordinals + base + rows, mask=live, other=0)
    target_count = tl.minimum(
        tl.load(target_logical_count), TARGET_CAPACITY
    )
    target, present = _locate_target(
        document,
        SCALE + tl.zeros(document.shape, tl.int64),
        ordinal,
        target_documents,
        target_scales,
        target_ordinals,
        target_count,
        TARGET_CAPACITY,
        SEARCH_STEPS,
    )
    target_mask = tl.load(
        target_masks + target, mask=live & present, other=0
    ).to(tl.int32)
    maximum = tl.full(rows.shape, -float("inf"), tl.float32)
    for category in range(CATEGORY_COUNT):
        value = tl.load(
            logits + rows * CATEGORY_COUNT + category,
            mask=live,
            other=-float("inf"),
        ).to(tl.float32)
        maximum = tl.maximum(maximum, value)
    normalizer = tl.zeros(rows.shape, tl.float32)
    for category in range(CATEGORY_COUNT):
        value = tl.load(
            logits + rows * CATEGORY_COUNT + category,
            mask=live,
            other=-float("inf"),
        ).to(tl.float32)
        normalizer += tl.exp(value - maximum)
    scale = tl.load(output_gradient).to(tl.float32)
    for category in range(CATEGORY_COUNT):
        value = tl.load(
            logits + rows * CATEGORY_COUNT + category,
            mask=live,
            other=-float("inf"),
        ).to(tl.float32)
        gradient = (
            tl.exp(value - maximum) / normalizer
            - (target_mask == category).to(tl.float32)
        ) * scale
        tl.store(
            logits_gradient + rows * CATEGORY_COUNT + category,
            gradient,
            mask=live,
        )


class _CountedRouteSupervision(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits,
        documents,
        ordinals,
        row_base,
        logical_count,
        target_documents,
        target_scales,
        target_ordinals,
        target_masks,
        target_logical_count,
        scale,
    ):
        nll_sum = torch.zeros((), dtype=torch.float32, device=logits.device)
        correct_count = torch.zeros(
            (), dtype=torch.int64, device=logits.device
        )
        supervised_count = torch.zeros_like(correct_count)
        _route_supervision_forward_kernel[(
            triton.cdiv(logits.shape[0], 128),
        )](
            logits,
            documents,
            ordinals,
            row_base,
            logical_count,
            target_documents,
            target_scales,
            target_ordinals,
            target_masks,
            target_logical_count,
            nll_sum,
            correct_count,
            supervised_count,
            SCALE=scale,
            ROW_CAPACITY=logits.shape[0],
            TARGET_CAPACITY=target_ordinals.shape[0],
            CATEGORY_COUNT=logits.shape[1],
            SEARCH_STEPS=max(1, target_ordinals.shape[0].bit_length()),
            BLOCK=128,
        )
        ctx.save_for_backward(
            logits,
            documents,
            ordinals,
            row_base,
            logical_count,
            target_documents,
            target_scales,
            target_ordinals,
            target_masks,
            target_logical_count,
        )
        ctx.scale = scale
        return nll_sum, correct_count, supervised_count

    @staticmethod
    def backward(ctx, nll_gradient, _correct_gradient, _count_gradient):
        operands = ctx.saved_tensors
        logits = operands[0]
        target_ordinals = operands[7]
        logits_gradient = torch.empty_like(logits)
        _route_supervision_backward_kernel[(
            triton.cdiv(logits.shape[0], 128),
        )](
            *operands,
            nll_gradient,
            logits_gradient,
            SCALE=ctx.scale,
            ROW_CAPACITY=logits.shape[0],
            TARGET_CAPACITY=target_ordinals.shape[0],
            CATEGORY_COUNT=logits.shape[1],
            SEARCH_STEPS=max(1, target_ordinals.shape[0].bit_length()),
            BLOCK=128,
        )
        return (logits_gradient,) + (None,) * 10


def counted_route_supervision(
    logits: torch.Tensor,
    documents: torch.Tensor,
    ordinals: torch.Tensor,
    row_base: torch.Tensor,
    logical_count: torch.Tensor,
    target_documents: torch.Tensor,
    target_scales: torch.Tensor,
    target_ordinals: torch.Tensor,
    target_masks: torch.Tensor,
    target_logical_count: torch.Tensor,
    *,
    scale: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Direct GT categorical objective over one counted visited scale."""

    return _CountedRouteSupervision.apply(
        logits,
        documents,
        ordinals,
        row_base,
        logical_count,
        target_documents,
        target_scales,
        target_ordinals,
        target_masks,
        target_logical_count,
        scale,
    )


@triton.jit
def _select_publish_count_kernel(
    current_documents,
    current_ordinals,
    current_count,
    logits,
    target_documents,
    target_scales,
    target_ordinals,
    target_masks,
    target_count_ptr,
    estimator_selections,
    rng_keys,
    rng_counter,
    sampling_temperatures,
    document_scale_capacities,
    scale_offsets,
    route_documents,
    route_scales,
    route_ordinals,
    route_masks,
    scan_counts,
    status,
    required_capacity,
    SCALE: tl.constexpr,
    SCALES: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    TARGET_CAPACITY: tl.constexpr,
    CATEGORY_COUNT: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(current_count)
    logical = row < count
    live = logical & (row < ROW_CAPACITY)
    document = tl.load(current_documents + row, mask=live, other=0)
    ordinal = tl.load(current_ordinals + row, mask=live, other=0)
    target_count = tl.minimum(tl.load(target_count_ptr), TARGET_CAPACITY)
    target, present = _locate_target(
        document,
        SCALE + tl.zeros(document.shape, tl.int64),
        ordinal,
        target_documents,
        target_scales,
        target_ordinals,
        target_count,
        TARGET_CAPACITY,
        SEARCH_STEPS,
    )
    target_mask = tl.load(target_masks + target, mask=live & present, other=0)
    maximum = tl.full(row.shape, -float("inf"), tl.float32)
    route_base = tl.load(scale_offsets + SCALE)
    output = route_base + row
    output_live = live & (output < ROW_CAPACITY)
    for category in range(CATEGORY_COUNT):
        value = tl.load(
            logits + row * CATEGORY_COUNT + category,
            mask=live,
            other=-float("inf"),
        ).to(tl.float32)
        maximum = tl.maximum(maximum, value)
    temperature = tl.load(
        sampling_temperatures + document, mask=live, other=1.0
    ).to(tl.float32)
    temperature = tl.maximum(temperature, 1.0e-6)
    normalizer = tl.zeros(row.shape, tl.float32)
    for category in range(CATEGORY_COUNT):
        value = tl.load(
            logits + row * CATEGORY_COUNT + category,
            mask=live,
            other=-float("inf"),
        ).to(tl.float32)
        normalizer += tl.exp((value - maximum) / temperature)
    key = tl.load(rng_keys + document, mask=live, other=0)
    counter = tl.load(rng_counter)
    threshold = _route_uniform(key, counter, SCALE, ordinal) * normalizer
    cumulative = tl.zeros(row.shape, tl.float32)
    learned = tl.full(row.shape, CATEGORY_COUNT - 1, tl.int32)
    found = tl.full(row.shape, False, tl.int1)
    for category in range(CATEGORY_COUNT):
        value = tl.load(
            logits + row * CATEGORY_COUNT + category,
            mask=live,
            other=-float("inf"),
        ).to(tl.float32)
        cumulative += tl.exp((value - maximum) / temperature)
        choose = ~found & (threshold < cumulative)
        learned = tl.where(choose, category, learned)
        found |= choose
    use_estimator = tl.load(
        estimator_selections + document, mask=live, other=0
    ).to(tl.int1)
    selected = tl.where(use_estimator, learned, target_mask).to(tl.int32)
    child_capacity = tl.load(
        document_scale_capacities + document * SCALES + SCALE + 1,
        mask=live & (SCALE + 1 < SCALES),
        other=0,
    )
    if SCALE + 1 == SCALES:
        selected = 0
        child_count = 0
    elif SCALE == 0:
        valid = ordinal < child_capacity
        selected &= valid.to(tl.int32)
        child_count = (selected & 1).to(tl.int32)
    else:
        valid_bits = tl.zeros(row.shape, tl.int32)
        for slot in range(4):
            valid_bits |= (
                (ordinal * 4 + slot) < child_capacity
            ).to(tl.int32) << slot
        selected &= valid_bits
        child_count = tl.zeros(row.shape, tl.int32)
        for slot in range(4):
            child_count += ((selected >> slot) & 1).to(tl.int32)
    tl.atomic_or(status, 1, mask=logical & ~output_live)
    tl.atomic_max(required_capacity, output + 1, mask=logical)
    tl.store(route_documents + output, document, mask=output_live)
    tl.store(route_scales + output, SCALE, mask=output_live)
    tl.store(route_ordinals + output, ordinal, mask=output_live)
    tl.store(route_masks + output, selected, mask=output_live)
    tl.store(scan_counts + row, child_count, mask=row < ROW_CAPACITY)


@triton.jit
def _scan_blocks_kernel(
    counts,
    prefixes,
    block_sums,
    logical_count,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(logical_count)
    live = (index < CAPACITY) & (index < count)
    value = tl.load(counts + index, mask=live, other=0).to(tl.int64)
    inclusive = tl.cumsum(value, axis=0)
    tl.store(prefixes + index, inclusive - value, mask=index < CAPACITY)
    tl.store(block_sums + tl.program_id(0), tl.sum(value, axis=0))


@triton.jit
def _scan_sums_kernel(
    sums,
    prefixes,
    total,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.arange(0, BLOCK)
    live = index < COUNT
    value = tl.load(sums + index, mask=live, other=0)
    inclusive = tl.cumsum(value, axis=0)
    tl.store(prefixes + index, inclusive - value, mask=live)
    tl.store(total, tl.sum(value, axis=0), mask=index == 0)


@triton.jit
def _emit_children_kernel(
    current_documents,
    current_ordinals,
    current_count,
    route_masks,
    scale_offsets,
    scan_counts,
    scan_prefixes,
    block_prefixes,
    next_documents,
    next_ordinals,
    next_count,
    next_document_counts,
    status,
    required_capacity,
    SCALE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(current_count)
    live = (row < count) & (row < ROW_CAPACITY)
    document = tl.load(current_documents + row, mask=live, other=0)
    ordinal = tl.load(current_ordinals + row, mask=live, other=0)
    route_base = tl.load(scale_offsets + SCALE)
    route_index = route_base + row
    route_live = live & (route_index < ROW_CAPACITY)
    selected = tl.load(route_masks + route_index, mask=route_live, other=0)
    prefix = (
        tl.load(scan_prefixes + row, mask=live, other=0)
        + tl.load(block_prefixes + row // BLOCK, mask=live, other=0)
    )
    child_count = tl.load(scan_counts + row, mask=live, other=0)
    emitted = tl.zeros(row.shape, tl.int64)
    for slot in range(4):
        child_selected = ((selected >> slot) & 1) != 0
        child_live = live & child_selected & (slot < tl.where(SCALE == 0, 1, 4))
        output = prefix + emitted
        store_live = child_live & (output < ROW_CAPACITY)
        child_ordinal = tl.where(SCALE == 0, ordinal, ordinal * 4 + slot)
        tl.store(next_documents + output, document, mask=store_live)
        tl.store(next_ordinals + output, child_ordinal, mask=store_live)
        tl.atomic_add(next_document_counts + document, 1, mask=store_live)
        tl.atomic_or(status, 1, mask=child_live & ~store_live)
        emitted += child_selected.to(tl.int64)
    total = tl.load(next_count)
    tl.atomic_max(required_capacity, route_base + count + total, mask=row == 0)


@triton.jit
def _finish_scale_kernel(
    current_count,
    next_count,
    scale_offsets,
    logical_count,
    status,
    required_capacity,
    SCALE: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
):
    base = tl.load(scale_offsets + SCALE)
    count = tl.load(current_count)
    exact_stop = base + count
    stop = tl.minimum(exact_stop, ROW_CAPACITY)
    tl.store(scale_offsets + SCALE + 1, stop)
    tl.store(logical_count, stop)
    tl.atomic_or(status, 1, mask=exact_stop > ROW_CAPACITY)
    tl.atomic_max(required_capacity, exact_stop)


@triton.jit
def _next_offsets_kernel(
    counts,
    offsets,
    scale_offsets,
    scale_document_offsets,
    SCALE: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    count = tl.load(counts + document, mask=live, other=0)
    prefix = tl.cumsum(count, axis=0) - count
    total = tl.sum(count, axis=0)
    base = tl.load(scale_offsets + SCALE)
    tl.store(offsets + document, prefix, mask=live)
    tl.store(offsets + DOCUMENTS, total, mask=document == 0)
    tl.store(
        scale_document_offsets + SCALE * (DOCUMENT_CAPACITY + 1) + document,
        base + prefix,
        mask=live,
    )
    tl.store(
        scale_document_offsets + SCALE * (DOCUMENT_CAPACITY + 1) + DOCUMENTS,
        base + total,
        mask=document == 0,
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
    SCALES: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = (row < tl.load(logical_count)) & (row < ROW_CAPACITY)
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


@triton.jit
def _document_prefixes_kernel(
    scale_document_offsets,
    document_scale_prefixes,
    content_document_offsets,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    SCALES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    prefix = tl.zeros(document.shape, tl.int64)
    for scale in range(SCALES):
        tl.store(
            document_scale_prefixes + scale * DOCUMENT_CAPACITY + document,
            prefix,
            mask=live,
        )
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
        prefix += stop - start
    document_prefix = tl.cumsum(prefix, axis=0) - prefix
    tl.store(content_document_offsets + document, document_prefix, mask=live)
    tl.store(
        content_document_offsets + DOCUMENTS,
        tl.sum(prefix, axis=0),
        mask=document == 0,
    )


def initialize_counted_route(
    workspace: CountedEpsilonZTCRouteWorkspace,
    root_capacities: torch.Tensor,
    *,
    document_count: int,
    scale_count: int,
) -> None:
    """Initialize the root frontier and all device-owned route metadata."""

    document_block = triton.next_power_of_2(workspace.document_capacity)
    _initialize_kernel[(1,)](
        root_capacities,
        workspace.current_count,
        workspace.current_document_offsets,
        workspace.scale_offsets,
        workspace.scale_document_offsets,
        workspace.next_document_counts,
        workspace.status,
        workspace.required_row_capacity,
        DOCUMENTS=document_count,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        SCALES=scale_count,
        BLOCK=document_block,
    )
    _fill_roots_kernel[(triton.cdiv(workspace.row_capacity, 128),)](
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
    logits: torch.Tensor,
    target_document_ids: torch.Tensor,
    target_scale_ids: torch.Tensor,
    target_ordinals: torch.Tensor,
    target_masks: torch.Tensor,
    target_logical_count: torch.Tensor,
    estimator_selections: torch.Tensor,
    rng_keys: torch.Tensor,
    rng_counter: torch.Tensor,
    sampling_temperatures: torch.Tensor,
    document_scale_capacities: torch.Tensor,
    *,
    scale: int,
    scale_count: int,
    document_count: int,
) -> None:
    """Publish one frontier and form its successor frontier in-place."""

    row_capacity = workspace.row_capacity
    scan_blocks = workspace.scan_block_sums.shape[0]
    _reset_document_counts_kernel[(1,)](
        workspace.next_document_counts,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        BLOCK=triton.next_power_of_2(workspace.document_capacity),
    )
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
    _select_publish_count_kernel[(triton.cdiv(row_capacity, 128),)](
        current_documents,
        current_ordinals,
        current_count,
        logits,
        target_document_ids,
        target_scale_ids,
        target_ordinals,
        target_masks,
        target_logical_count,
        estimator_selections,
        rng_keys,
        rng_counter,
        sampling_temperatures,
        document_scale_capacities,
        workspace.scale_offsets,
        workspace.route_document_ids,
        workspace.route_scale_ids,
        workspace.route_ordinals,
        workspace.route_successor_masks,
        workspace.scan_counts,
        workspace.status,
        workspace.required_row_capacity,
        SCALE=scale,
        SCALES=scale_count,
        DOCUMENTS=document_count,
        ROW_CAPACITY=row_capacity,
        TARGET_CAPACITY=target_ordinals.shape[0],
        CATEGORY_COUNT=logits.shape[1],
        SEARCH_STEPS=max(1, target_ordinals.shape[0].bit_length()),
        BLOCK=128,
    )
    _scan_blocks_kernel[(scan_blocks,)](
        workspace.scan_counts,
        workspace.scan_prefixes,
        workspace.scan_block_sums,
        current_count,
        CAPACITY=row_capacity,
        BLOCK=SCAN_BLOCK,
    )
    _scan_sums_kernel[(1,)](
        workspace.scan_block_sums,
        workspace.scan_block_prefixes,
        next_count,
        COUNT=scan_blocks,
        BLOCK=triton.next_power_of_2(scan_blocks),
    )
    _emit_children_kernel[(triton.cdiv(row_capacity, SCAN_BLOCK),)](
        current_documents,
        current_ordinals,
        current_count,
        workspace.route_successor_masks,
        workspace.scale_offsets,
        workspace.scan_counts,
        workspace.scan_prefixes,
        workspace.scan_block_prefixes,
        next_documents,
        next_ordinals,
        next_count,
        workspace.next_document_counts,
        workspace.status,
        workspace.required_row_capacity,
        SCALE=scale,
        ROW_CAPACITY=row_capacity,
        BLOCK=SCAN_BLOCK,
    )
    _finish_scale_kernel[(1,)](
        current_count,
        next_count,
        workspace.scale_offsets,
        workspace.logical_row_count,
        workspace.status,
        workspace.required_row_capacity,
        SCALE=scale,
        ROW_CAPACITY=row_capacity,
    )
    if scale + 1 < scale_count:
        _next_offsets_kernel[(1,)](
            workspace.next_document_counts,
            workspace.current_document_offsets,
            workspace.scale_offsets,
            workspace.scale_document_offsets,
            SCALE=scale + 1,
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

    _document_prefixes_kernel[(1,)](
        workspace.scale_document_offsets,
        workspace.document_scale_prefixes,
        workspace.content_document_offsets,
        DOCUMENTS=document_count,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        SCALES=scale_count,
        BLOCK=triton.next_power_of_2(workspace.document_capacity),
    )
    _final_layout_kernel[(triton.cdiv(workspace.row_capacity, 128),)](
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
        SCALES=scale_count,
        ROW_CAPACITY=workspace.row_capacity,
        BLOCK=128,
    )


__all__ = [
    "CountedEpsilonZTCRouteWorkspace",
    "advance_counted_route",
    "allocate_counted_epsilon_ztc_route_workspace",
    "counted_route_supervision",
    "finalize_counted_route",
    "counted_route_frontier",
    "initialize_counted_route",
    "publish_counted_route_frontier",
]
