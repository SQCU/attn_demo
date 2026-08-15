"""Shared sparse ZTC presentation and post-estimator rejection functionals.

There are two operations here and their order is deliberate.

``plan_sampled_epsilon_publication`` converts a measured, subtree-monotone
critical-epsilon field into the ground-truth sampled-epsilon coefficient
presentation. It is an O(rows) scatter/gather plan: no sorting, per-scale
Python loop, host read, or dense logical-domain mask.

The rejection family consumes field logits only after A or B has estimated a
field. ``rejection_mask_from_logits`` is the single Triton functional imported
by both route sites. The three configured weights transform own-edge log odds,
sibling deviation, and sibling dispersion. A finite budget is sampled as an
expected retained-row count independently for each document/scale frontier;
``budget_minimum_scale`` protects every earlier scale, including all
approximation/root rows. Budget sampling is a pair of counted scatter/gather
kernels and never a global order statistic.

The selected dataset configuration is parsed once by the sparse data module.
Sources receive that same immutable value only to draw explicit per-document
operands; they do not parse member configurations or define another policy.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import torch
import triton
import triton.language as tl

from .analytic_sparse_haar import PackedSparseHaarCoefficients


# Stream constants continue the pi-hex-digit family of
# src/data/source_epsilon_sampling_triton.py (selector 0x243F6A8885A308D3,
# payload 0x13198A2E03707344).
REJECTION_TIEBREAK_STREAM = 0xA4093822299F31D0
REJECTION_W_OWN_STREAM = 0x082EFA98EC4E6C89
REJECTION_W_SIBLING_DEVIATION_STREAM = 0x452821E638D01377
REJECTION_W_CONCENTRATION_STREAM = 0xBE5466CF34E90C6C
REJECTION_BUDGET_STREAM = 0xC0AC29B7C97C50DD
REJECTION_TIEBREAK_SEED_STREAM = 0x3F84D5B5B5470917

REJECTION_NO_BUDGET = -1

_UNIFORM24_SCALE = 1.0 / 16777216.0
_UNBOUNDED_BUDGET = 1 << 62


@dataclass(frozen=True, slots=True)
class RejectionFamilyConfiguration:
    """One dataset-owned field-to-route sampling configuration.

    ``minimum_threshold_scale`` protects the coarse prefix from the field-logit
    threshold. ``budget_minimum_scale`` independently protects all earlier
    scales from budget sampling. A finite budget is an expected retained-row
    budget for each document/scale wave, not a serial global top-k.
    """

    sampling_seed: int
    minimum_threshold_scale: int
    budget_minimum_scale: int
    w_own_bounds: tuple[float, float]
    w_sibling_deviation_bounds: tuple[float, float]
    w_concentration_bounds: tuple[float, float]
    budget_bounds: tuple[int, int] | None


@dataclass(frozen=True, slots=True)
class SampledEpsilonPublicationArena:
    """Caller-owned storage for one sampled subtree publication."""

    values: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    log_critical_epsilon: torch.Tensor
    logical_row_count: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor


def _weight_bounds(value: object, name: str) -> tuple[float, float]:
    if isinstance(value, Mapping):
        low = float(value["minimum"])
        high = float(value["maximum"])
    else:
        low = high = float(value)
    if high < low:
        raise ValueError(f"rejection {name} maximum is below its minimum")
    return low, high


def parse_rejection_family(section: object) -> RejectionFamilyConfiguration:
    """Parse the selected dataset configuration's sole route authority."""

    values = section if isinstance(section, Mapping) else vars(section)
    budget = values["budget"]
    if budget is None:
        budget_bounds = None
    elif isinstance(budget, Mapping):
        low = int(budget["minimum"])
        high = int(budget["maximum"])
        if low < 0 or high < low:
            raise ValueError("rejection budget bounds must be non-negative and ordered")
        budget_bounds = (low, high)
    else:
        value = int(budget)
        if value < 0:
            raise ValueError("rejection budget must be non-negative")
        budget_bounds = (value, value)
    minimum_threshold_scale = int(values["minimum_threshold_scale"])
    budget_minimum_scale = int(values["budget_minimum_scale"])
    if minimum_threshold_scale < 1:
        raise ValueError("minimum_threshold_scale must preserve scale zero")
    if budget_minimum_scale < 1:
        raise ValueError("budget_minimum_scale must preserve scale zero")
    return RejectionFamilyConfiguration(
        sampling_seed=int(values["sampling_seed"]),
        minimum_threshold_scale=minimum_threshold_scale,
        budget_minimum_scale=budget_minimum_scale,
        w_own_bounds=_weight_bounds(values["w_own"], "w_own"),
        w_sibling_deviation_bounds=_weight_bounds(
            values["w_sibling_deviation"], "w_sibling_deviation"
        ),
        w_concentration_bounds=_weight_bounds(
            values["w_concentration"], "w_concentration"
        ),
        budget_bounds=budget_bounds,
    )


@triton.jit
def rejection_score(logit, mean, dispersion, w_own, w_sibling, w_concentration):
    """The one scalar field-logit transformation imported by A and B."""

    return (
        w_own * logit
        + w_sibling * (logit - mean)
        + w_concentration * dispersion
    )


@triton.jit
def rejection_mask_from_logits(
    logit_0,
    logit_1,
    logit_2,
    logit_3,
    valid_mask,
    w_own,
    w_sibling,
    w_concentration,
    force_all,
):
    """Transform four field logits into one successor mask."""

    count = (
        ((valid_mask & 1) != 0).to(tl.float32)
        + ((valid_mask & 2) != 0).to(tl.float32)
        + ((valid_mask & 4) != 0).to(tl.float32)
        + ((valid_mask & 8) != 0).to(tl.float32)
    )
    denominator = tl.maximum(count, 1.0)
    mean = (
        tl.where((valid_mask & 1) != 0, logit_0, 0.0)
        + tl.where((valid_mask & 2) != 0, logit_1, 0.0)
        + tl.where((valid_mask & 4) != 0, logit_2, 0.0)
        + tl.where((valid_mask & 8) != 0, logit_3, 0.0)
    ) / denominator
    dispersion = (
        tl.where((valid_mask & 1) != 0, tl.abs(logit_0 - mean), 0.0)
        + tl.where((valid_mask & 2) != 0, tl.abs(logit_1 - mean), 0.0)
        + tl.where((valid_mask & 4) != 0, tl.abs(logit_2 - mean), 0.0)
        + tl.where((valid_mask & 8) != 0, tl.abs(logit_3 - mean), 0.0)
    ) / denominator
    selected = tl.zeros(valid_mask.shape, tl.int32)
    selected |= (
        rejection_score(
            logit_0, mean, dispersion, w_own, w_sibling, w_concentration
        )
        >= 0.0
    ).to(tl.int32)
    selected |= (
        rejection_score(
            logit_1, mean, dispersion, w_own, w_sibling, w_concentration
        )
        >= 0.0
    ).to(tl.int32) << 1
    selected |= (
        rejection_score(
            logit_2, mean, dispersion, w_own, w_sibling, w_concentration
        )
        >= 0.0
    ).to(tl.int32) << 2
    selected |= (
        rejection_score(
            logit_3, mean, dispersion, w_own, w_sibling, w_concentration
        )
        >= 0.0
    ).to(tl.int32) << 3
    return tl.where(force_all, valid_mask, selected & valid_mask)


@triton.jit
def rejection_valid_child_mask(
    scale,
    ordinal,
    document,
    field_geometry,
    scale_count,
):
    """Return the four geometrically valid children of one counted row."""

    geometry = field_geometry + document * 5
    height = tl.load(geometry)
    width = tl.load(geometry + 1)
    level = tl.load(geometry + 2)
    cells_per_brick = tl.load(geometry + 3)
    admitted = tl.load(geometry + 4)
    child_scale = scale + 1
    exponent = tl.where(child_scale <= 1, level, level - child_scale + 1)
    span = 1 << tl.maximum(exponent, 0)
    cells = ((height + span - 1) // span) * ((width + span - 1) // span)
    child_capacity = tl.where(
        child_scale < admitted,
        (cells + cells_per_brick - 1) // cells_per_brick,
        0,
    )
    valid = tl.zeros(scale.shape, tl.int32)
    for slot in range(4):
        child_ordinal = tl.where(scale == 0, ordinal, ordinal * 4 + slot)
        slot_valid = (child_ordinal < child_capacity) & (
            (scale != 0) | (slot == 0)
        )
        valid |= slot_valid.to(tl.int32) << slot
    return tl.where(child_scale < scale_count, valid, 0)


@triton.jit
def _triton_mix_u64(value):
    value ^= value >> 30
    value *= tl.full(value.shape, 0xBF58476D1CE4E5B9, tl.uint64)
    value ^= value >> 27
    value *= tl.full(value.shape, 0x94D049BB133111EB, tl.uint64)
    value ^= value >> 31
    return value


@triton.jit
def _count_rejection_candidates_kernel(
    selected_masks,
    document_ids,
    scale_ids,
    row_base,
    logical_row_count,
    candidate_counts,
    document_capacity,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    terminal = tl.minimum(tl.load(logical_row_count), ROW_CAPACITY)
    live = row < terminal
    base = tl.load(row_base)
    document = tl.load(document_ids + base + row, mask=live, other=0)
    scale = tl.load(scale_ids + base + row, mask=live, other=0)
    selected = tl.load(selected_masks + row, mask=live, other=0).to(tl.int32)
    count = (
        (selected & 1)
        + ((selected >> 1) & 1)
        + ((selected >> 2) & 1)
        + ((selected >> 3) & 1)
    )
    tl.atomic_add(
        candidate_counts + scale * document_capacity + document,
        count,
        mask=live,
    )


@triton.jit
def _sample_rejection_budget_kernel(
    selected_masks,
    document_ids,
    scale_ids,
    ordinals,
    row_base,
    logical_row_count,
    budgets,
    tiebreak_seeds,
    candidate_counts,
    document_capacity,
    budget_minimum_scale,
    tiebreak_stream,
    uniform_scale,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    terminal = tl.minimum(tl.load(logical_row_count), ROW_CAPACITY)
    live = row < terminal
    base = tl.load(row_base)
    document = tl.load(document_ids + base + row, mask=live, other=0)
    scale = tl.load(scale_ids + base + row, mask=live, other=0)
    ordinal = tl.load(ordinals + base + row, mask=live, other=0)
    selected = tl.load(selected_masks + row, mask=live, other=0).to(tl.int32)
    budget = tl.load(budgets + document, mask=live, other=-1).to(tl.int64)
    candidates = tl.load(
        candidate_counts + scale * document_capacity + document,
        mask=live,
        other=1,
    ).to(tl.float32)
    probability = tl.minimum(
        1.0,
        tl.maximum(budget.to(tl.float32), 0.0) / tl.maximum(candidates, 1.0),
    )
    unconstrained = (budget < 0) | (scale + 1 < budget_minimum_scale)
    seed = tl.load(tiebreak_seeds + document, mask=live, other=0).to(tl.uint64)
    output = tl.zeros(row.shape, tl.int32)
    for slot in range(4):
        child = tl.where(scale == 0, ordinal, ordinal * 4 + slot).to(tl.uint64)
        counter = (
            seed
            ^ child
            ^ (scale + 1).to(tl.uint64)
            ^ tiebreak_stream.to(tl.uint64)
        )
        draw = ((_triton_mix_u64(counter) >> 40) & 0xFFFFFF).to(tl.float32)
        draw *= uniform_scale
        keep = unconstrained | (draw < probability)
        bit_live = (((selected >> slot) & 1) != 0) & keep
        output |= bit_live.to(tl.int32) << slot
    tl.store(selected_masks + row, output, mask=live)


def apply_counted_rejection_budget(
    *,
    selected_masks: torch.Tensor,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    row_base: torch.Tensor,
    logical_row_count: torch.Tensor,
    budgets: torch.Tensor,
    tiebreak_seeds: torch.Tensor,
    candidate_counts: torch.Tensor,
    budget_minimum_scale: int,
) -> None:
    """Sample one expected per-scale row budget without sorting or host work."""

    candidate_counts.zero_()
    row_capacity = selected_masks.shape[0]
    document_capacity = budgets.shape[0]
    grid = (triton.cdiv(row_capacity, 128),)
    _count_rejection_candidates_kernel[grid](
        selected_masks,
        document_ids,
        scale_ids,
        row_base,
        logical_row_count,
        candidate_counts,
        document_capacity,
        ROW_CAPACITY=row_capacity,
        BLOCK=128,
    )
    _sample_rejection_budget_kernel[grid](
        selected_masks,
        document_ids,
        scale_ids,
        ordinals,
        row_base,
        logical_row_count,
        budgets,
        tiebreak_seeds,
        candidate_counts,
        document_capacity,
        budget_minimum_scale,
        REJECTION_TIEBREAK_STREAM,
        _UNIFORM24_SCALE,
        ROW_CAPACITY=row_capacity,
        BLOCK=128,
    )


def _signed64(value: int) -> int:
    """Reinterpret an unsigned 64-bit constant as torch int64 bits."""

    value &= (1 << 64) - 1
    return value - (1 << 64) if value >= (1 << 63) else value


def _logical_shift_right(value: torch.Tensor, bits: int) -> torch.Tensor:
    """Unsigned right shift on int64 bit patterns (mask the sign fill)."""

    return (value >> bits) & ((1 << (64 - bits)) - 1)


def mix_u64(value: torch.Tensor) -> torch.Tensor:
    """Bit-exact int64 torch mirror of the Triton/CPU ``_mix_u64``.

    torch int64 multiplication wraps modulo 2**64 with two's-complement
    bit patterns, so the split-mix finalizer reproduces the uint64
    kernel exactly once the xor-shifts mask off the arithmetic sign
    fill.
    """

    value = value ^ _logical_shift_right(value, 30)
    value = value * _signed64(0xBF58476D1CE4E5B9)
    value = value ^ _logical_shift_right(value, 27)
    value = value * _signed64(0x94D049BB133111EB)
    value = value ^ _logical_shift_right(value, 31)
    return value


def uniform_u24(value: torch.Tensor) -> torch.Tensor:
    """Top-24-bit uniform in [0, 1), mirroring the sampler's ``_uniform_u24``."""

    return ((value >> 40) & 0xFFFFFF).to(torch.float32) * _UNIFORM24_SCALE


def draw_rejection_operands(
    sample_ids: torch.Tensor,
    *,
    sampling_seed: int,
    w_own_bounds: tuple[float, float],
    w_sibling_deviation_bounds: tuple[float, float],
    w_concentration_bounds: tuple[float, float],
    budget_bounds: tuple[int, int] | None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Draw one rejection-family operand tuple per document, statelessly.

    Mirrors the epsilon sampler's stateless hash convention exactly:
    ``base = identity ^ seed``, one split-mix per named stream constant,
    top-24-bit uniform.  A fixed configured value arrives as equal
    bounds and fills a constant without perturbing determinism (the
    stream positions of the other draws never depend on it).  Returns
    ``(w_own, w_sibling_deviation, w_concentration, budget,
    tiebreak_seed)`` with float32 weights, an int64 budget using the
    ``REJECTION_NO_BUDGET`` sentinel, and the int64 per-document
    tiebreak seed consumed by ``plan_sampled_epsilon_publication``.
    """

    base = sample_ids ^ _signed64(sampling_seed)

    def uniform(stream: int) -> torch.Tensor:
        return uniform_u24(mix_u64(base ^ _signed64(stream)))

    def weight(bounds: tuple[float, float], stream: int) -> torch.Tensor:
        low, high = float(bounds[0]), float(bounds[1])
        if low == high:
            return torch.full_like(
                sample_ids, low, dtype=torch.float32
            )
        return uniform(stream).mul_(high - low).add_(low)

    if budget_bounds is None:
        budget = torch.full_like(sample_ids, REJECTION_NO_BUDGET)
    else:
        low, high = int(budget_bounds[0]), int(budget_bounds[1])
        if low == high:
            budget = torch.full_like(sample_ids, low)
        else:
            span = high - low + 1
            budget = (
                (uniform(REJECTION_BUDGET_STREAM) * span)
                .to(torch.int64)
                .clamp_(max=span - 1)
                .add_(low)
            )
    return (
        weight(w_own_bounds, REJECTION_W_OWN_STREAM),
        weight(
            w_sibling_deviation_bounds,
            REJECTION_W_SIBLING_DEVIATION_STREAM,
        ),
        weight(
            w_concentration_bounds,
            REJECTION_W_CONCENTRATION_STREAM,
        ),
        budget,
        mix_u64(base ^ _signed64(REJECTION_TIEBREAK_SEED_STREAM)),
    )


def _parent_topology(
    scale_ids: torch.Tensor,
    document_ids: torch.Tensor,
    ordinals: torch.Tensor,
    document_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Locate each row's parent row and child slot in the sorted arena.

    Rows must be sorted by the composite ``(scale, document, ordinal)``
    key (the scale-major arena invariant) and ancestor-closed, so every
    detail row's parent is present and found by ``searchsorted``.  Scale
    1 shares the root span with scale 0, so its parent ordinal maps 1:1
    through child slot 0.  Scale-0 rows produce an out-of-range key
    whose clamped garbage index is harmless: no publication decision
    consults a scale-0 row's parent.
    """

    row_count = scale_ids.shape[0]
    ordinal_span = ordinals.max() + 1
    row_keys = (
        (scale_ids * document_count + document_ids) * ordinal_span + ordinals
    )
    parent_ordinals = torch.where(
        scale_ids == 1, ordinals, ordinals >> 2
    )
    child_slots = torch.where(
        scale_ids == 1, torch.zeros_like(ordinals), ordinals & 3
    )
    parent_keys = (
        ((scale_ids - 1) * document_count + document_ids) * ordinal_span
        + parent_ordinals
    )
    parent_rows = torch.searchsorted(row_keys, parent_keys).clamp_(
        max=row_count - 1
    )
    return parent_rows, child_slots


def parent_critical_edges(
    scale_ids: torch.Tensor,
    document_ids: torch.Tensor,
    ordinals: torch.Tensor,
    log_critical_epsilon: torch.Tensor,
    document_count: int,
) -> torch.Tensor:
    """Gather each row's parent's measured critical edge for its child slot."""

    parent_rows, child_slots = _parent_topology(
        scale_ids, document_ids, ordinals, document_count
    )
    return log_critical_epsilon[parent_rows, child_slots]


def sibling_rejection_scores(
    log_critical_epsilon: torch.Tensor,
    successor_masks: torch.Tensor,
    log_sampled_epsilon: torch.Tensor,
    w_own: torch.Tensor,
    w_sibling_deviation: torch.Tensor,
    w_concentration: torch.Tensor,
) -> torch.Tensor:
    """Per-edge linear scores of the rejection family, one [rows, 4] map.

    All operands are pre-gathered per row (``log_sampled_epsilon`` and
    the three weights are ``[rows]``).  Valid child slots come from the
    floor successor mask; the mean and mean-absolute-deviation reduce
    over valid slots only (empty rows clamp the count to one so leaf
    rows stay finite -- their scores are never consulted).  Scores at
    invalid slots may be arbitrary: no child row exists there, so
    nothing ever gathers them.
    """

    device = log_critical_epsilon.device
    slot_weights = torch.tensor(
        (1, 2, 4, 8), dtype=torch.uint8, device=device
    )
    valid = successor_masks[:, None].bitwise_and(slot_weights[None, :]).ne(0)
    counts = valid.sum(1).clamp_min(1).to(log_critical_epsilon.dtype)
    zero = torch.zeros(
        (), dtype=log_critical_epsilon.dtype, device=device
    )
    mean = torch.where(valid, log_critical_epsilon, zero).sum(1) / counts
    deviation = log_critical_epsilon - mean[:, None]
    dispersion = torch.where(valid, deviation.abs(), zero).sum(1) / counts
    return (
        w_own[:, None]
        * (log_critical_epsilon - log_sampled_epsilon[:, None])
        + w_sibling_deviation[:, None] * deviation
        + w_concentration[:, None] * dispersion[:, None]
    )


@dataclass(slots=True)
class SampledEpsilonPublicationPlan:
    """One arena's publication decision, ready for storage arrangement.

    ``destinations`` maps every arena row to its stable compacted
    position; dropped rows map to the one-past-the-end sentinel
    ``row_count``, so a caller scattering with ``index_copy_`` needs one
    spare row past the arena's logical extent.  Offsets are the
    recompacted scale-major layout, ``logical_row_count`` is the device
    scalar surviving-row count, and ``document_row_counts`` is the
    per-document count of ADMITTED rows (callers may publish it).
    """

    survive: torch.Tensor
    destinations: torch.Tensor
    successor_masks: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor
    logical_row_count: torch.Tensor
    document_row_counts: torch.Tensor


def plan_sampled_epsilon_publication(
    *,
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    log_critical_epsilon: torch.Tensor,
    successor_masks: torch.Tensor,
    log_relative_epsilon: torch.Tensor,
    minimum_threshold_scale: int,
    document_count: int,
    scale_count: int,
) -> SampledEpsilonPublicationPlan:
    """Publish the ground-truth sampled-epsilon subtree in O(rows).

    This is source presentation, not the learned A/B rejection policy. The
    measured critical field is subtree-monotone, so every row's parent-edge
    comparison is independent and already entails ancestor closure. No scale
    loop, sort, host read, or coefficient-capacity mask participates.
    """

    row_count = scale_ids.shape[0]
    log_epsilon = log_relative_epsilon.index_select(0, document_ids)
    parent_rows, child_slots = _parent_topology(
        scale_ids, document_ids, ordinals, document_count
    )
    parent_edges = log_critical_epsilon[parent_rows, child_slots]
    survive = scale_ids.lt(minimum_threshold_scale) | parent_edges.ge(
        log_epsilon
    )
    survivors = survive.to(torch.int64)
    inclusive_rows = survivors.cumsum(0)
    destinations = torch.where(
        survive,
        inclusive_rows - 1,
        torch.full_like(inclusive_rows, row_count),
    )
    edge_bits = log_critical_epsilon.ge(log_epsilon[:, None]).to(torch.uint8)
    threshold_masks = (
        edge_bits[:, 0]
        | (edge_bits[:, 1] << 1)
        | (edge_bits[:, 2] << 2)
        | (edge_bits[:, 3] << 3)
    )
    child_is_forced = scale_ids.add(1).lt(minimum_threshold_scale)
    pruned_masks = successor_masks & torch.where(
        child_is_forced,
        torch.full_like(successor_masks, 15),
        threshold_masks,
    )
    counts = torch.zeros(
        scale_count * document_count,
        dtype=torch.int64,
        device=scale_ids.device,
    )
    counts.scatter_add_(
        0, scale_ids * document_count + document_ids, survivors
    )
    inclusive = counts.cumsum(0).view(scale_count, document_count)
    exclusive = inclusive - counts.view(scale_count, document_count)
    scale_document_offsets = torch.cat(
        (exclusive, inclusive[:, -1:]), dim=1
    )
    scale_offsets = torch.cat(
        (exclusive[:, 0], inclusive[-1:, -1])
    )
    return SampledEpsilonPublicationPlan(
        survive=survive,
        destinations=destinations,
        successor_masks=pruned_masks,
        scale_offsets=scale_offsets,
        scale_document_offsets=scale_document_offsets,
        logical_row_count=inclusive_rows[-1],
        document_row_counts=counts.view(
            scale_count, document_count
        ).sum(0),
    )


def publish_sampled_epsilon_support(
    coefficients: PackedSparseHaarCoefficients,
    arena: SampledEpsilonPublicationArena,
    *,
    row_count: int,
    document_count: int,
    scale_count: int,
    minimum_threshold_scale: int,
) -> PackedSparseHaarCoefficients:
    """Scatter one measured floor tree into its sampled-epsilon subtree."""

    document_ids = coefficients.document_ids[:row_count]
    scale_ids = coefficients.scale_ids[:row_count]
    ordinals = coefficients.ordinals[:row_count]
    edges = coefficients.log_critical_epsilon[:row_count]
    plan = plan_sampled_epsilon_publication(
        document_ids=document_ids,
        scale_ids=scale_ids,
        ordinals=ordinals,
        log_critical_epsilon=edges,
        successor_masks=coefficients.successor_masks[:row_count],
        log_relative_epsilon=coefficients.log_relative_epsilon,
        minimum_threshold_scale=minimum_threshold_scale,
        document_count=document_count,
        scale_count=scale_count,
    )
    destinations = plan.destinations
    arena.values[: row_count + 1].index_copy_(
        0, destinations, coefficients.values[:row_count]
    )
    arena.document_ids[: row_count + 1].index_copy_(
        0, destinations, document_ids
    )
    arena.scale_ids[: row_count + 1].index_copy_(
        0, destinations, scale_ids
    )
    arena.ordinals[: row_count + 1].index_copy_(0, destinations, ordinals)
    arena.valid_counts[: row_count + 1].index_copy_(
        0, destinations, coefficients.valid_counts[:row_count]
    )
    arena.significant[: row_count + 1].index_copy_(
        0, destinations, coefficients.significant[:row_count]
    )
    arena.successor_masks[: row_count + 1].index_copy_(
        0, destinations, plan.successor_masks
    )
    arena.log_critical_epsilon[: row_count + 1].index_copy_(
        0, destinations, edges
    )
    scale_offsets = arena.scale_offsets[: scale_count + 1]
    scale_document_offsets = arena.scale_document_offsets[
        :scale_count, : document_count + 1
    ]
    scale_offsets.copy_(plan.scale_offsets)
    scale_document_offsets.copy_(plan.scale_document_offsets)
    arena.logical_row_count.copy_(plan.logical_row_count)
    return replace(
        coefficients,
        values=arena.values[:row_count],
        document_ids=arena.document_ids[:row_count],
        scale_ids=arena.scale_ids[:row_count],
        ordinals=arena.ordinals[:row_count],
        valid_counts=arena.valid_counts[:row_count],
        significant=arena.significant[:row_count],
        successor_masks=arena.successor_masks[:row_count],
        log_critical_epsilon=arena.log_critical_epsilon[:row_count],
        logical_row_count=arena.logical_row_count,
        scale_offsets=scale_offsets,
        scale_document_offsets=scale_document_offsets,
    )


__all__ = [
    "REJECTION_BUDGET_STREAM",
    "REJECTION_NO_BUDGET",
    "REJECTION_TIEBREAK_SEED_STREAM",
    "REJECTION_TIEBREAK_STREAM",
    "REJECTION_W_CONCENTRATION_STREAM",
    "REJECTION_W_OWN_STREAM",
    "REJECTION_W_SIBLING_DEVIATION_STREAM",
    "RejectionFamilyConfiguration",
    "SampledEpsilonPublicationArena",
    "SampledEpsilonPublicationPlan",
    "apply_counted_rejection_budget",
    "draw_rejection_operands",
    "mix_u64",
    "parent_critical_edges",
    "parse_rejection_family",
    "plan_sampled_epsilon_publication",
    "publish_sampled_epsilon_support",
    "rejection_score",
    "rejection_mask_from_logits",
    "rejection_valid_child_mask",
    "sibling_rejection_scores",
    "uniform_u24",
]
