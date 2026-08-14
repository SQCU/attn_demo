"""The one home of sparse ZTC coefficient publication semantics.

Owner rule: the survival/closure/mask/packing semantics that decide which
measured coefficient rows a source publishes as model input live in this
module only.  Data sources arrange operands (arenas, streams, storage,
layout) and call these functions; they never re-implement the rules
locally.  Production kernels remain the measurement engine (visited-tree
construction and critical-edge measurement for estimator supervision);
publication decisions do not live there either.

Parameterized rejection family
------------------------------

Publication is one linear scoring family over the floor-measured
logits, evaluated under an explicit per-document operand tuple
``(log_sampled_epsilon, w_own, w_sibling_deviation, w_concentration,
budget, tiebreak_seed)`` plus the global ``minimum_embedded_scales``.
For child slot ``i`` of row ``r`` in document ``d``:

    score_i(r) = w_own * (edge_i - log_epsilon_d)
               + w_sibling_deviation * (edge_i - mean_r)
               + w_concentration * dispersion_r

where ``edge_i`` is row ``r``'s floor-measured critical edge for child
slot ``i``, ``mean_r`` is the mean edge over the row's VALID child
slots, and ``dispersion_r`` is the mean absolute deviation of the
valid edges from ``mean_r``.  Slot validity source: bit ``i`` of the
row's floor-measured successor mask.  The production kernels pack that
mask from the reduced child-presence columns
(``pack_reduced_ztc_masks`` in ``sparse_haar_functional``) and the
frame source packs it from its ``descend`` visitation flags, so a set
bit is exactly "the child row exists in the visited floor arena" --
the same four-child validity every caller already relies on.  Scoring
uses only linear and absolute ops over the logits; masking is
vectorized selection, never per-element control flow.

Survival is ancestor-closed for arbitrary weights by construction: a
scale-major wavefront admits scales coarse to fine, ``S`` sequential
steps, fully vectorized within each scale.  A row at scale
``s >= minimum_embedded_scales`` survives iff its parent row survived
AND its parent's score for its child slot is >= 0.  A row at a forced
scale (``s < minimum_embedded_scales``) survives iff its parent
survived; scale 0 always survives, so by induction forced scales are
always admitted, subject only to the budget below.

Budget: when ``budget_d >= 0`` (``-1`` is the no-budget sentinel),
admission stays scale-major; within one scale the rows that pass the
wavefront gate are ranked per document by score, descending, with a
uniform random tiebreak, and admitted while the document's remaining
budget lasts.  Once the budget exhausts, every finer scale admits
nothing for that document: an admitted child always requires an
admitted parent, so the frontier simply ends.  Forced scales are
admitted first in the same scale-major order and COUNT AGAINST the
budget -- the budget is an embedding budget over published rows, so a
budget smaller than the forced-scale row count truncates even the
forced scales (scale-0 rows rank on the tiebreak alone; their
admission score is defined as zero because they have no parent edge).
At the ``(w_own=0, w_sibling_deviation=0, w_concentration=0)``
coordinate every gating score is an exact signed zero, so the gate
passes everything and ranking degenerates to the uniform tiebreak:
scale-prefix truncation with uniform in-scale draws, the historical
budgeted behavior as a declared family member.

Tiebreak stream: a stateless counter hash mirroring
``src/data/source_epsilon_sampling_triton.py`` (the ``_mix_u64``
split-mix finalizer and top-24-bit uniform), evaluated bit-exactly in
int64 torch ops.  Per row:
``u24(mix(mix((scale ^ tiebreak_seed_d) ^ REJECTION_TIEBREAK_STREAM)
^ ordinal))``.  The stream constant ``0xA4093822299F31D0`` continues
the pi-hex-digit stream family begun by the epsilon sampler's selector
(``0x243F6A88...``) and payload (``0x13198A2E...``) constants, as do
the per-document draw streams below.

Identity coordinate bit-compatibility (verified by argument): at
``(w_own=1, w_sibling_deviation=0, w_concentration=0, no budget)``
this plan reproduces the previous flat rule bit for bit.

- Score: every measured edge is finite (both producers clamp the
  relative magnitude to float32 tiny before the log), so the
  zero-weight terms are exact signed zeros, ``1.0 * x == x``, and the
  sum equals ``edge_i - log_epsilon_d`` exactly; IEEE subtraction of
  unequal floats never rounds to zero (gradual underflow), so
  ``score >= 0`` iff ``edge >= log_epsilon`` -- the previous per-row
  predicate.
- Parent-AND is implied by subtree-max monotonicity: a parent's own
  qualifying edge is the maximum magnitude over its subtree, which
  bounds every descendant's qualifying edge from above, so whenever a
  row's edge test passes, its parent's test passed too (and every
  scale below ``minimum_embedded_scales`` is admitted
  unconditionally).  The wavefront therefore admits exactly
  ``scale < minimum_embedded_scales or parent_edge >= log_epsilon``.
- Successor masks: bit ``i`` of a surviving row is re-derived as "the
  child row at slot ``i`` survived", ANDed with floor membership.  A
  floor bit is set exactly when the child row exists in the arena, and
  at the identity coordinate that child survives iff its scale is
  forced or its parent edge meets the threshold -- exactly the
  previous ``edge >= log_epsilon | forced_children`` bits under the
  same floor AND.
- Compaction, destinations, offsets, and the logical-row-count
  machinery are unchanged and consume the identical survival vector.

Every function is pure torch over explicit operands: no configuration
reads, no ambient state, no stream or device management.  Callers
invoke them under their own device/stream scope.  One boundary note:
the wavefront must slice the scale-major arena per scale, so the plan
performs one small device-to-host read of the per-scale boundaries;
both callers are already host-synchronized with production when they
plan publication (the analytic path reads the production status first,
the frame path is host-driven).
"""

from dataclasses import dataclass

import torch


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
    w_own: torch.Tensor,
    w_sibling_deviation: torch.Tensor,
    w_concentration: torch.Tensor,
    budget: torch.Tensor,
    tiebreak_seed: torch.Tensor,
    minimum_embedded_scales: int,
    document_count: int,
    scale_count: int,
) -> SampledEpsilonPublicationPlan:
    """Decide one measured arena's publication under the rejection family.

    The single entry point both the analytic production arena and the
    frame per-batch arena call: operands are the packed row identities,
    the floor-measured critical edges and successor masks, and the
    per-document rejection tuple (log sampled relative epsilon, the
    three family weights, the int64 budget with the
    ``REJECTION_NO_BUDGET`` sentinel, and the tiebreak seed).  Returns
    the survival flags, stable compaction destinations, re-derived
    successor masks, recompacted O(S*D) offsets, the device logical row
    count, and the per-document admitted row counts.
    """

    row_count = scale_ids.shape[0]
    device = scale_ids.device
    log_epsilon = log_relative_epsilon.index_select(0, document_ids)
    parent_rows, child_slots = _parent_topology(
        scale_ids, document_ids, ordinals, document_count
    )
    scores = sibling_rejection_scores(
        log_critical_epsilon,
        successor_masks,
        log_epsilon,
        w_own.index_select(0, document_ids),
        w_sibling_deviation.index_select(0, document_ids),
        w_concentration.index_select(0, document_ids),
    )
    admission_scores = torch.where(
        scale_ids.ge(1),
        scores[parent_rows, child_slots],
        torch.zeros((), dtype=scores.dtype, device=device),
    )
    row_seed = tiebreak_seed.index_select(0, document_ids)
    tiebreak = uniform_u24(
        mix_u64(
            mix_u64(
                (scale_ids ^ row_seed)
                ^ _signed64(REJECTION_TIEBREAK_STREAM)
            )
            ^ ordinals
        )
    )
    remaining = torch.where(
        budget.lt(0),
        torch.full_like(budget, _UNBOUNDED_BUDGET),
        budget,
    )
    boundaries = torch.searchsorted(
        scale_ids,
        torch.arange(
            scale_count + 1, dtype=scale_ids.dtype, device=device
        ),
    ).cpu()
    survive = torch.zeros(row_count, dtype=torch.bool, device=device)
    rejected_priority = torch.full(
        (), float("-inf"), dtype=scores.dtype, device=device
    )
    for scale in range(scale_count):
        begin = int(boundaries[scale])
        end = int(boundaries[scale + 1])
        if begin == end:
            continue
        scale_documents = document_ids[begin:end]
        if scale == 0:
            eligible = torch.ones(
                end - begin, dtype=torch.bool, device=device
            )
        else:
            eligible = survive.index_select(0, parent_rows[begin:end])
            if scale >= minimum_embedded_scales:
                eligible = eligible & admission_scores[begin:end].ge(0.0)
        priority = torch.where(
            eligible, admission_scores[begin:end], rejected_priority
        )
        order = torch.argsort(tiebreak[begin:end], stable=True)
        order = order.index_select(
            0,
            torch.argsort(
                priority.index_select(0, order),
                descending=True,
                stable=True,
            ),
        )
        order = order.index_select(
            0,
            torch.argsort(
                scale_documents.index_select(0, order), stable=True
            ),
        )
        ordered_documents = scale_documents.index_select(0, order)
        group_starts = torch.searchsorted(
            ordered_documents, ordered_documents
        )
        ranks = (
            torch.arange(end - begin, dtype=torch.int64, device=device)
            - group_starts
        )
        admitted_ordered = eligible.index_select(0, order) & ranks.lt(
            remaining.index_select(0, ordered_documents)
        )
        admitted = torch.zeros(
            end - begin, dtype=torch.bool, device=device
        )
        admitted.scatter_(0, order, admitted_ordered)
        survive[begin:end] = admitted
        spent = torch.zeros(
            document_count, dtype=torch.int64, device=device
        )
        spent.scatter_add_(0, scale_documents, admitted.to(torch.int64))
        remaining = remaining - spent
    survivors = survive.to(torch.int64)
    inclusive_rows = survivors.cumsum(0)
    destinations = torch.where(
        survive,
        inclusive_rows - 1,
        torch.full_like(inclusive_rows, row_count),
    )
    child_contributions = torch.where(
        scale_ids.ge(1) & survive,
        torch.ones_like(child_slots) << child_slots,
        torch.zeros_like(child_slots),
    )
    child_bits = torch.zeros(
        row_count, dtype=torch.int64, device=device
    )
    child_bits.scatter_add_(0, parent_rows, child_contributions)
    pruned_masks = successor_masks & child_bits.to(torch.uint8)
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


__all__ = [
    "REJECTION_BUDGET_STREAM",
    "REJECTION_NO_BUDGET",
    "REJECTION_TIEBREAK_SEED_STREAM",
    "REJECTION_TIEBREAK_STREAM",
    "REJECTION_W_CONCENTRATION_STREAM",
    "REJECTION_W_OWN_STREAM",
    "REJECTION_W_SIBLING_DEVIATION_STREAM",
    "SampledEpsilonPublicationPlan",
    "draw_rejection_operands",
    "mix_u64",
    "parent_critical_edges",
    "plan_sampled_epsilon_publication",
    "sibling_rejection_scores",
    "uniform_u24",
]
