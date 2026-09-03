"""One coefficient-row PDF and budget realization for every basis."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .basis_refinement_graph import (
    _refinement_log_epsilon_rate_curve,
    close_refinement_node_mask,
    induced_refinement_topology,
    select_refinement_nodes_from_node_mask,
)
from .basis_rows import (
    PackedBasisGraphField,
    PackedBasisCriticalEpsilonField,
    BasisRefinementSelection,
    PackedBasisRefinementTopology,
    PackedBasisRowLayout,
    select_basis_row_layout_positions,
)
from .document_lowering import (
    CompleteTaskBasisDocumentLayout,
    SelectedTaskBasisDocumentLayout,
)
from .product_refinement import bounded_maximum_stage
from .source_sampling import (
    exclusive_prefix_offsets,
    mix_uint64,
    packed_owner_ids,
    right_closed_counter_uniforms,
    unsigned_remainder,
)
from .task_basis_types import (
    UniformIntegerCoefficientRowBudgetDistribution,
    coefficient_row_budget_interval,
)


_EPSILON_ZTC_PAIR_COVER_CAPACITY = 1 << 18
_RAGGED_RACE_BLOCK = 256


class CoefficientRowPDFSelection(NamedTuple):
    """One scalar budget per document and one weight per complete row."""

    coefficient_row_budget: torch.Tensor
    complete_coefficient_pdf: torch.Tensor


class PackedCompactCoefficientRowBlocks(NamedTuple):
    """Power-of-two implicit row intervals for packed documents."""

    document_offsets: torch.Tensor
    document_row_counts: torch.Tensor
    document_ids: torch.Tensor
    row_counts: torch.Tensor
    complete_row_origins: torch.Tensor
    refinement_stages: torch.Tensor


class PackedCompactCoefficientRowPDF(NamedTuple):
    """One constant nonnegative row weight per compact interval."""

    block_weights: torch.Tensor


class PackedCompactCoefficientRacePrefix(NamedTuple):
    """Bounded weighted-race prefix unranked from compact intervals."""

    document_offsets: torch.Tensor
    document_ids: torch.Tensor
    block_positions: torch.Tensor
    block_local_positions: torch.Tensor
    complete_row_positions: torch.Tensor
    race_ranks: torch.Tensor


class PackedDocumentLogEpsilonProbabilityMeasure(NamedTuple):
    """One ragged probability measure over log-epsilon for each document.

    ``document_offsets`` partitions the aligned ``log_epsilon`` and
    ``probability_mass`` rows.  Each document's masses are the pushforward of
    its configured coefficient-row budget distribution through the shared
    intrinsic rate-coordinate law.  This measure produces a PDF; it is not a
    third operand of ``CoefficientRowPDFSelection``.
    """

    document_offsets: torch.Tensor
    log_epsilon: torch.Tensor
    probability_mass: torch.Tensor


def coefficient_row_budget_distribution_log_epsilon_probability_measure(
    topology: PackedBasisRefinementTopology,
    critical_epsilon: PackedBasisCriticalEpsilonField,
    configured_budget: int | UniformIntegerCoefficientRowBudgetDistribution,
) -> PackedDocumentLogEpsilonProbabilityMeasure:
    """Push one configured scalar-budget law through the intrinsic rate curve.

    A fixed integer is a point mass.  An inclusive-uniform integer law is
    integrated exactly by intersecting its support with the constant intervals
    of the shared intrinsic budget-to-log-epsilon step function.  The result is
    therefore ragged in documents and in their attainable epsilon coordinates;
    it never expands a potentially large integer budget interval and never
    samples a surrogate rate coordinate.

    This probability measure is preparation input to
    ``epsilon_ztc_complete_coefficient_row_pdf``.  That functional produces
    the ordinary complete-row PDF consumed beside one realized scalar budget
    by ``CoefficientRowPDFSelection``; the measure does not add a selector
    field.
    """

    minimum, maximum, budget_cardinality = (
        coefficient_row_budget_interval(configured_budget)
    )

    curve = _refinement_log_epsilon_rate_curve(topology, critical_epsilon)
    device = curve.document_offsets.device
    document_count = curve.document_offsets.shape[0] - 1
    level_counts = curve.document_offsets.diff()
    level_documents = packed_owner_ids(curve.document_offsets)
    level_positions = torch.arange(
        curve.log_epsilon.shape[0],
        dtype=torch.int64,
        device=device,
    )
    last_document_levels = level_positions + 1 == (
        curve.document_offsets.index_select(0, level_documents + 1)
    )
    safe_achieved = torch.cat(
        (
            curve.achieved_coefficient_rows,
            curve.achieved_coefficient_rows.new_zeros(1),
        )
    )
    next_achieved = safe_achieved.index_select(
        0,
        (level_positions + 1).clamp_max(curve.log_epsilon.shape[0]),
    )
    minimum_tensor = curve.document_offsets.new_tensor(minimum)
    maximum_tensor = curve.document_offsets.new_tensor(maximum)
    level_interval_lower = torch.maximum(
        curve.achieved_coefficient_rows,
        minimum_tensor,
    )
    level_interval_upper = torch.where(
        last_document_levels,
        maximum_tensor.expand_as(level_positions),
        torch.minimum(maximum_tensor, next_achieved - 1),
    )
    level_budget_counts = (
        level_interval_upper - level_interval_lower + 1
    ).clamp_min(0)

    has_levels = level_counts > 0
    first_level_positions = torch.where(
        has_levels,
        curve.document_offsets[:-1],
        curve.document_offsets.new_full(
            (document_count,),
            curve.log_epsilon.shape[0],
        ),
    )
    first_achieved = safe_achieved.index_select(0, first_level_positions)
    upper_budget_counts = torch.where(
        has_levels,
        (
            torch.minimum(maximum_tensor, first_achieved - 1)
            - minimum_tensor
            + 1
        ).clamp_min(0),
        curve.document_offsets.new_full(
            (document_count,),
            budget_cardinality,
        ),
    )

    upper_present = upper_budget_counts > 0
    level_present = level_budget_counts > 0
    measure_document_counts = upper_present.to(torch.int64)
    measure_document_counts.index_add_(
        0,
        level_documents,
        level_present.to(torch.int64),
    )
    measure_document_offsets = exclusive_prefix_offsets(
        measure_document_counts
    )
    measure_count = int(measure_document_offsets[-1].to(device="cpu"))
    ordered_log_epsilon = curve.log_epsilon.new_empty((measure_count,))
    ordered_budget_counts = curve.document_offsets.new_empty((measure_count,))
    upper_destinations = measure_document_offsets[:-1][upper_present]
    ordered_log_epsilon.index_copy_(
        0,
        upper_destinations,
        curve.upper_log_epsilon[upper_present],
    )
    ordered_budget_counts.index_copy_(
        0,
        upper_destinations,
        upper_budget_counts[upper_present],
    )
    level_present_prefix = exclusive_prefix_offsets(
        level_present.to(torch.int64)
    )
    level_document_origins = level_present_prefix.index_select(
        0,
        curve.document_offsets[:-1],
    )
    level_local_positions = level_present_prefix[:-1] - (
        level_document_origins.index_select(0, level_documents)
    )
    level_destinations = (
        measure_document_offsets.index_select(0, level_documents)
        + upper_present.to(torch.int64).index_select(0, level_documents)
        + level_local_positions
    )[level_present]
    ordered_log_epsilon.index_copy_(
        0,
        level_destinations,
        curve.log_epsilon[level_present],
    )
    ordered_budget_counts.index_copy_(
        0,
        level_destinations,
        level_budget_counts[level_present],
    )
    match bool(
        measure_document_counts.gt(0).all().item()
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "a coefficient-row budget law produced an empty document "
                "log-epsilon measure"
            )
    return PackedDocumentLogEpsilonProbabilityMeasure(
        document_offsets=measure_document_offsets,
        log_epsilon=ordered_log_epsilon,
        probability_mass=(
            ordered_budget_counts.to(torch.float64)
            / float(budget_cardinality)
        ),
    )


def coefficient_row_replay_uniforms(
    complete: PackedBasisRowLayout,
    source_identities: torch.Tensor,
    replay_seed: int,
) -> torch.Tensor:
    """Lower stable document and row identities to row-aligned U(0, 1].

    The replay seed is execution state, not a coordinate of
    ``CoefficientRowPDFSelection``. Source identities are document-aligned;
    complete-row positions remain the source-authored document-local ordinal.
    """

    identities = source_identities.to(
        dtype=torch.int64,
        device=complete.document_ids.device,
    ).index_select(0, complete.document_ids)
    row_keys = (
        mix_uint64(identities) ^ complete.complete_row_positions
    )
    return right_closed_counter_uniforms(
        0,
        replay_seed,
        0,
        row_keys,
    )


def document_coefficient_row_budgets(
    source_identities: torch.Tensor,
    configured_budget: int | UniformIntegerCoefficientRowBudgetDistribution,
    *,
    replay_seed: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Realize one configured scalar budget for each document identity.

    The returned int64 vector is the packed form of the policy's scalar budget;
    the replay seed remains operational draw state rather than a policy field.
    A literal integer is the point-mass distribution used by existing runs.
    """

    identities = torch.as_tensor(
        source_identities,
        dtype=torch.int64,
        device=device,
    )
    minimum, maximum, cardinality = coefficient_row_budget_interval(
        configured_budget
    )
    match minimum == maximum:
        case True:
            return torch.full_like(identities, minimum)
        case False:
            mixed = mix_uint64(
                mix_uint64(identities)
                ^ identities.new_tensor(replay_seed)
                ^ identities.new_tensor(0x425544474554)
            )
            return minimum + unsigned_remainder(
                mixed,
                torch.full_like(identities, cardinality),
            )


def _compact_dyadic_permutation(
    positions: torch.Tensor,
    counts: torch.Tensor,
    keys: torch.Tensor,
) -> torch.Tensor:
    """Directly permute counters inside aligned power-of-two domains."""

    masks = counts - 1
    shifts = torch.clamp(
        torch.round(torch.log2(counts.to(torch.float64))).to(torch.int64) // 2,
        min=1,
    )
    add_0 = mix_uint64(keys ^ keys.new_tensor(0x5052505F41444430))
    multiplier = mix_uint64(keys ^ keys.new_tensor(0x5052505F4D554C54)) | 1
    add_1 = mix_uint64(keys ^ keys.new_tensor(0x5052505F41444431))
    values = torch.bitwise_and(positions + add_0, masks)
    values = torch.bitwise_and(values ^ (values >> shifts), masks)
    values = torch.bitwise_and(values * multiplier, masks)
    values = torch.bitwise_and(values ^ (values >> shifts), masks)
    values = torch.bitwise_and(values + add_1, masks)
    return torch.bitwise_and(values ^ (values >> shifts), masks)


@triton.jit(do_not_specialize=["position_count", "stride"])
def _ragged_prefix_scan_step_kernel(
    source,
    local_positions,
    destination,
    position_count,
    stride,
    BLOCK: tl.constexpr,
):
    positions = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = positions < position_count
    local = tl.load(local_positions + positions, mask=live, other=0)
    values = tl.load(source + positions, mask=live, other=0.0)
    has_predecessor = live & (local >= stride)
    preceding = tl.load(
        source + positions - stride,
        mask=has_predecessor,
        other=0.0,
    )
    tl.store(destination + positions, values + preceding, mask=live)


def _ragged_prefix_sum(
    values: torch.Tensor,
    local_positions: torch.Tensor,
) -> torch.Tensor:
    """Inclusive scan of every explicit ragged segment on the device."""

    position_count = values.shape[0]
    if position_count == 0:
        return values
    source = values
    destination = torch.empty_like(values)
    stride = 1
    while stride < position_count:
        _ragged_prefix_scan_step_kernel[
            (triton.cdiv(position_count, _RAGGED_RACE_BLOCK),)
        ](
            source,
            local_positions,
            destination,
            position_count,
            stride,
            BLOCK=_RAGGED_RACE_BLOCK,
        )
        source, destination = destination, source
        stride <<= 1
    return source


@triton.jit(do_not_specialize=["position_count", "run_span"])
def _ragged_lexicographic_merge_step_kernel(
    source_arrivals,
    source_ties,
    source_positions,
    document_ids,
    document_offsets,
    destination_arrivals,
    destination_ties,
    destination_positions,
    position_count,
    run_span,
    BLOCK: tl.constexpr,
):
    positions = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = positions < position_count
    document = tl.load(document_ids + positions, mask=live, other=0)
    document_begin = tl.load(
        document_offsets + document, mask=live, other=0
    )
    document_end = tl.load(
        document_offsets + document + 1, mask=live, other=0
    )
    local = positions - document_begin
    pair_begin = document_begin + (local // run_span) * run_span
    half_span = run_span // 2
    middle = tl.minimum(pair_begin + half_span, document_end)
    pair_end = tl.minimum(pair_begin + run_span, document_end)
    source_is_left = positions < middle
    own_begin = tl.where(source_is_left, pair_begin, middle)
    other_begin = tl.where(source_is_left, middle, pair_begin)
    other_end = tl.where(source_is_left, pair_end, middle)

    arrival = tl.load(source_arrivals + positions, mask=live, other=0.0)
    tie = tl.load(source_ties + positions, mask=live, other=0)
    payload = tl.load(source_positions + positions, mask=live, other=0)
    low = other_begin
    high = other_end
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        probe = (low + high) // 2
        other_arrival = tl.load(
            source_arrivals + probe, mask=searching, other=0.0
        )
        other_tie = tl.load(
            source_ties + probe, mask=searching, other=0
        )
        other_precedes = (other_arrival < arrival) | (
            (other_arrival == arrival)
            & (
                (other_tie < tie)
                | ((other_tie == tie) & ~source_is_left)
            )
        )
        low = tl.where(searching & other_precedes, probe + 1, low)
        high = tl.where(searching & ~other_precedes, probe, high)
        searching = live & (low < high)

    destination = pair_begin + (positions - own_begin) + (low - other_begin)
    tl.store(destination_arrivals + destination, arrival, mask=live)
    tl.store(destination_ties + destination, tie, mask=live)
    tl.store(destination_positions + destination, payload, mask=live)


def _ragged_lexicographic_order(
    arrivals: torch.Tensor,
    ties: torch.Tensor,
    document_ids: torch.Tensor,
    document_offsets: torch.Tensor,
) -> torch.Tensor:
    """Order one ragged relation by ``(arrival, tie)`` inside documents."""

    position_count = arrivals.shape[0]
    positions = torch.arange(
        position_count,
        dtype=torch.int64,
        device=arrivals.device,
    )
    if position_count < 2:
        return positions
    # Both merge buffers are private: the caller still needs its canonical
    # complete-row positions after this ordering reduction returns.
    source_arrivals = arrivals.clone()
    source_ties = ties.clone()
    source_positions = positions
    destination_arrivals = torch.empty_like(arrivals)
    destination_ties = torch.empty_like(ties)
    destination_positions = torch.empty_like(positions)
    run_span = 2
    while run_span // 2 < position_count:
        _ragged_lexicographic_merge_step_kernel[
            (triton.cdiv(position_count, _RAGGED_RACE_BLOCK),)
        ](
            source_arrivals,
            source_ties,
            source_positions,
            document_ids,
            document_offsets,
            destination_arrivals,
            destination_ties,
            destination_positions,
            position_count,
            run_span,
            BLOCK=_RAGGED_RACE_BLOCK,
        )
        source_arrivals, destination_arrivals = (
            destination_arrivals,
            source_arrivals,
        )
        source_ties, destination_ties = destination_ties, source_ties
        source_positions, destination_positions = (
            destination_positions,
            source_positions,
        )
        run_span <<= 1
    return source_positions


def _compact_coefficient_row_race_prefix(
    blocks: PackedCompactCoefficientRowBlocks,
    pdf: PackedCompactCoefficientRowPDF,
    source_identities: torch.Tensor,
    coefficient_row_budgets: torch.Tensor,
    mandatory_row_counts: torch.Tensor,
    *,
    replay_seed: int,
) -> PackedCompactCoefficientRacePrefix:
    """Materialize only the sufficient prefix of an implicit weighted race.

    For block ``g`` this constructs ``min(n_g, E_d + 1)`` exponential order
    statistics by one device-only segmented prefix scan of independent
    order-statistic gaps. A separate counter stream drives a direct dyadic
    permutation, hence every emitted block-local row is distinct without random
    state, collision repair, cycle walking, a heap, or a per-arrival loop. One
    ragged lexicographic merge reduction orders arrivals inside their existing
    document segments and directly gathers the first ``E_d + 1`` ranks, where
    ``E_d = max(mandatory_floor_d, budget_d)``.

    Replay equivalence is to the repository counter-random abstraction, not
    literal equality with the old fully materialized row-hash order. Storage
    remains proportional to ``sum_g min(n_g, E_document(g) + 1)``; neither
    scan nor merge enumerates a host-side set of segment lengths.
    """

    weights = pdf.block_weights
    identities = source_identities
    budgets = coefficient_row_budgets
    floors = mandatory_row_counts

    ceilings = torch.maximum(budgets, floors)
    block_ceilings = ceilings.index_select(0, blocks.document_ids)
    bounded_slots = torch.minimum(blocks.row_counts, block_ceilings)
    slot_counts = torch.where(
        weights.gt(0),
        bounded_slots + bounded_slots.lt(blocks.row_counts).to(torch.int64),
        torch.zeros_like(blocks.row_counts),
    )
    slot_offsets = exclusive_prefix_offsets(slot_counts)
    slot_blocks = packed_owner_ids(slot_offsets)
    slots = torch.arange(
        slot_blocks.shape[0],
        dtype=torch.int64,
        device=blocks.row_counts.device,
    )
    local_ranks = slots - slot_offsets.index_select(0, slot_blocks)
    documents = blocks.document_ids.index_select(0, slot_blocks)
    counts = blocks.row_counts.index_select(0, slot_blocks)
    origins = blocks.complete_row_origins.index_select(0, slot_blocks)
    block_keys = mix_uint64(
        mix_uint64(identities.index_select(0, documents))
        ^ mix_uint64(origins)
        ^ origins.new_tensor(replay_seed)
    )
    gap_uniforms = right_closed_counter_uniforms(
        0,
        replay_seed,
        0x474150,
        mix_uint64(
            block_keys
            ^ local_ranks
            ^ local_ranks.new_tensor(0x4741505F5354524D)
        ),
    )
    gaps = -torch.log(
        gap_uniforms.clamp_min(torch.finfo(torch.float64).tiny)
    ) / (
        (counts - local_ranks).to(torch.float64)
        * weights.index_select(0, slot_blocks)
    )
    arrivals = _ragged_prefix_sum(gaps, local_ranks)
    block_local_positions = _compact_dyadic_permutation(
        local_ranks,
        counts,
        mix_uint64(block_keys ^ block_keys.new_tensor(0x5052505F5354524D)),
    )
    complete_positions = origins + block_local_positions
    candidate_document_offsets = slot_offsets.index_select(
        0, blocks.document_offsets
    )
    order = _ragged_lexicographic_order(
        arrivals,
        complete_positions,
        documents,
        candidate_document_offsets,
    )
    positive_document_rows = torch.zeros_like(
        blocks.document_row_counts
    ).index_add(
        0,
        blocks.document_ids,
        torch.where(
            weights.gt(0),
            blocks.row_counts,
            torch.zeros_like(blocks.row_counts),
        ),
    )
    prefix_counts = torch.minimum(positive_document_rows, ceilings + 1)
    prefix_offsets = exclusive_prefix_offsets(prefix_counts)
    prefix_documents = packed_owner_ids(prefix_offsets)
    prefix_positions = torch.arange(
        prefix_documents.shape[0],
        dtype=torch.int64,
        device=prefix_documents.device,
    )
    race_ranks = prefix_positions - prefix_offsets.index_select(
        0, prefix_documents
    )
    retained_order = order.index_select(
        0,
        candidate_document_offsets.index_select(0, prefix_documents)
        + race_ranks,
    )
    return PackedCompactCoefficientRacePrefix(
        document_offsets=prefix_offsets,
        document_ids=prefix_documents,
        block_positions=slot_blocks.index_select(0, retained_order),
        block_local_positions=block_local_positions.index_select(
            0, retained_order
        ),
        complete_row_positions=complete_positions.index_select(
            0, retained_order
        ),
        race_ranks=race_ranks,
    )


def _bounded_dense_ragged_lexicographic_order(
    arrivals: torch.Tensor,
    local_positions: torch.Tensor,
    document_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    positive_support: torch.Tensor,
    prefix_counts: torch.Tensor,
) -> torch.Tensor:
    """Select and order an exact bounded prefix from opaque dense row keys.

    Eight fixed byte-radix selection passes identify each document's retained
    arrival threshold while inspecting every positive key. Only rows below
    that threshold, plus the document-local tie prefix at the threshold, enter
    the bounded ragged ordering. No complete ordering, maximum document length,
    or per-document host dispatch is introduced.
    """

    device = arrivals.device
    document_count = document_offsets.shape[0] - 1
    live_documents = prefix_counts.gt(0)
    active = positive_support & live_documents.index_select(0, document_ids)
    remaining_ranks = (prefix_counts - 1).clamp_min(0)

    arrival_bits = arrivals.contiguous().view(torch.int64)
    signed_floor = arrival_bits.new_tensor(torch.iinfo(torch.int64).min)
    signed_order_keys = torch.where(
        arrival_bits < 0,
        torch.bitwise_xor(torch.bitwise_not(arrival_bits), signed_floor),
        arrival_bits,
    )
    unsigned_order_bits = torch.bitwise_xor(
        signed_order_keys, signed_floor
    )
    radix_width = 256
    radix_positions = torch.arange(
        radix_width,
        dtype=torch.int64,
        device=device,
    )
    for shift in range(56, -1, -8):
        digits = torch.bitwise_and(
            torch.bitwise_right_shift(unsigned_order_bits, shift),
            radix_width - 1,
        )
        histogram = torch.zeros(
            document_count * radix_width,
            dtype=torch.int64,
            device=device,
        ).index_add(
            0,
            document_ids * radix_width + digits,
            active.to(torch.int64),
        ).reshape(document_count, radix_width)
        cumulative = torch.cumsum(histogram, dim=1)
        selected_digits = torch.sum(
            remaining_ranks[:, None] >= cumulative,
            dim=1,
        ).clamp_max(radix_width - 1)
        preceding_counts = torch.sum(
            histogram
            * (radix_positions[None] < selected_digits[:, None]),
            dim=1,
        )
        remaining_ranks = remaining_ranks - preceding_counts
        active = active & digits.eq(
            selected_digits.index_select(0, document_ids)
        )

    maximum_key = torch.iinfo(torch.int64).max
    threshold_keys = torch.full(
        (document_count,),
        maximum_key,
        dtype=torch.int64,
        device=device,
    ).scatter_reduce(
        0,
        document_ids,
        torch.where(active, signed_order_keys, maximum_key),
        reduce="amin",
        include_self=True,
    )
    document_thresholds = threshold_keys.index_select(0, document_ids)
    below_threshold = (
        positive_support
        & live_documents.index_select(0, document_ids)
        & signed_order_keys.lt(document_thresholds)
    )
    below_counts = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=device,
    ).index_add(0, document_ids, below_threshold.to(torch.int64))
    threshold_counts = prefix_counts - below_counts

    threshold_prefix = torch.cat(
        (
            prefix_counts.new_zeros(1),
            torch.cumsum(active.to(torch.int64), dim=0),
        )
    )
    threshold_origins = threshold_prefix.index_select(
        0, document_offsets[:-1]
    )
    threshold_ranks = (
        threshold_prefix[1:]
        - threshold_origins.index_select(0, document_ids)
        - 1
    )
    retained = below_threshold | (
        active
        & threshold_ranks.lt(
            threshold_counts.index_select(0, document_ids)
        )
    )
    prefix_offsets = exclusive_prefix_offsets(prefix_counts)
    prefix_documents = packed_owner_ids(prefix_offsets)
    retained_prefix = torch.cat(
        (
            prefix_counts.new_zeros(1),
            torch.cumsum(retained.to(torch.int64), dim=0),
        )
    )
    retained_origins = retained_prefix.index_select(0, document_offsets[:-1])
    retained_storage_ranks = (
        retained_prefix[1:]
        - retained_origins.index_select(0, document_ids)
        - 1
    )
    bounded_count = prefix_documents.shape[0]
    discarded_destination = prefix_counts.new_tensor(bounded_count)
    destinations = torch.where(
        retained,
        prefix_offsets.index_select(0, document_ids)
        + retained_storage_ranks,
        discarded_destination,
    )
    complete_positions = torch.arange(
        arrivals.shape[0],
        dtype=torch.int64,
        device=device,
    )
    retained_positions = torch.full(
        (bounded_count + 1,),
        torch.iinfo(torch.int64).max,
        dtype=torch.int64,
        device=device,
    ).scatter_reduce(
        0,
        destinations,
        complete_positions,
        reduce="amin",
        include_self=True,
    )[:-1]
    retained_order = _ragged_lexicographic_order(
        arrivals.index_select(0, retained_positions),
        local_positions.index_select(0, retained_positions),
        document_ids.index_select(0, retained_positions),
        prefix_offsets,
    )
    return retained_positions.index_select(0, retained_order)


def _dense_complete_coefficient_row_pdf_race_prefix(
    blocks: PackedCompactCoefficientRowBlocks,
    complete_coefficient_pdf: torch.Tensor,
    source_identities: torch.Tensor,
    coefficient_row_budgets: torch.Tensor,
    mandatory_row_counts: torch.Tensor,
    *,
    replay_seed: int,
) -> PackedCompactCoefficientRacePrefix:
    """Join an opaque complete-row PDF to an implicit layout and bound its race.

    An arbitrary dense PDF necessarily exposes every complete-row mass.  This
    reduction inspects those masses against implicit document-local ordinals,
    but constructs no coefficient address, topology, value, or complete row
    layout.  Only the first ``max(budget, floor) + 1`` positive-mass arrivals
    per document survive the ragged merge into the compact ancestor-closure
    boundary.  Structured PDFs use their direct compact race producers and do
    not enter this dense inspection path.
    """

    device = blocks.row_counts.device
    document_count = blocks.document_row_counts.shape[0]
    document_row_offsets = exclusive_prefix_offsets(
        blocks.document_row_counts
    )
    complete_documents = torch.repeat_interleave(
        torch.arange(document_count, dtype=torch.int64, device=device),
        blocks.document_row_counts,
        output_size=complete_coefficient_pdf.shape[0],
    )
    complete_positions = torch.arange(
        complete_documents.shape[0],
        dtype=torch.int64,
        device=device,
    )
    complete_local_positions = (
        complete_positions
        - document_row_offsets.index_select(0, complete_documents)
    )
    weights = complete_coefficient_pdf.to(dtype=torch.float64, device=device)
    identities = source_identities.to(
        dtype=torch.int64,
        device=device,
    ).index_select(0, complete_documents)
    uniforms = right_closed_counter_uniforms(
        0,
        replay_seed,
        0,
        mix_uint64(identities) ^ complete_local_positions,
    )
    arrivals = _weighted_row_race_keys(weights, uniforms)

    positive_counts = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=device,
    ).index_add(
        0,
        complete_documents,
        weights.gt(0).to(torch.int64),
    )
    ceilings = torch.maximum(
        coefficient_row_budgets.to(dtype=torch.int64, device=device),
        mandatory_row_counts.to(dtype=torch.int64, device=device),
    )
    prefix_counts = torch.minimum(positive_counts, ceilings + 1)
    prefix_offsets = exclusive_prefix_offsets(prefix_counts)
    prefix_documents = packed_owner_ids(prefix_offsets)
    prefix_positions = torch.arange(
        prefix_documents.shape[0],
        dtype=torch.int64,
        device=device,
    )
    race_ranks = prefix_positions - prefix_offsets.index_select(
        0,
        prefix_documents,
    )
    retained_complete_positions = _bounded_dense_ragged_lexicographic_order(
        arrivals,
        complete_local_positions,
        complete_documents,
        document_row_offsets,
        weights.gt(0),
        prefix_counts,
    )
    retained_local_positions = (
        retained_complete_positions
        - document_row_offsets.index_select(0, prefix_documents)
    )
    block_global_ends = (
        document_row_offsets.index_select(0, blocks.document_ids)
        + blocks.complete_row_origins
        + blocks.row_counts
    )
    block_positions = torch.searchsorted(
        block_global_ends,
        retained_complete_positions,
        right=True,
    )
    return PackedCompactCoefficientRacePrefix(
        document_offsets=prefix_offsets,
        document_ids=prefix_documents,
        block_positions=block_positions,
        block_local_positions=(
            retained_local_positions
            - blocks.complete_row_origins.index_select(0, block_positions)
        ),
        complete_row_positions=retained_local_positions,
        race_ranks=race_ranks,
    )


def compact_coefficient_row_pdf_race_prefix(
    blocks: PackedCompactCoefficientRowBlocks,
    pdf: PackedCompactCoefficientRowPDF | torch.Tensor,
    source_identities: torch.Tensor,
    coefficient_row_budgets: torch.Tensor,
    mandatory_row_counts: torch.Tensor,
    *,
    replay_seed: int,
) -> PackedCompactCoefficientRacePrefix:
    """Realize one PDF relation against implicit complete-row identity."""

    match pdf:
        case PackedCompactCoefficientRowPDF():
            return _compact_coefficient_row_race_prefix(
                blocks,
                pdf,
                source_identities,
                coefficient_row_budgets,
                mandatory_row_counts,
                replay_seed=replay_seed,
            )
        case torch.Tensor():
            return _dense_complete_coefficient_row_pdf_race_prefix(
                blocks,
                pdf,
                source_identities,
                coefficient_row_budgets,
                mandatory_row_counts,
                replay_seed=replay_seed,
            )


def _document_normalized_row_pdf(
    complete: PackedBasisRowLayout,
    complete_coefficient_pdf: torch.Tensor,
) -> torch.Tensor:
    """Normalize positive document mass while preserving a zero-mass PDF."""

    row_weights = complete_coefficient_pdf.to(
        dtype=torch.float64,
        device=complete.document_ids.device,
    )
    match bool(
        (torch.isfinite(row_weights) & (row_weights >= 0)).all().item()
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "a complete coefficient-row PDF contains a nonfinite or "
                "negative weight"
            )
    document_count = complete.document_offsets.shape[0] - 1
    document_mass = row_weights.new_zeros(document_count)
    document_mass.index_add_(
        0,
        complete.document_ids,
        row_weights,
    )
    row_document_mass = document_mass.index_select(
        0,
        complete.document_ids,
    )
    positive_document_mass = row_document_mass > 0
    normalization_mass = torch.where(
        positive_document_mass,
        row_document_mass,
        torch.ones_like(row_document_mass),
    )
    return torch.where(
        positive_document_mass,
        row_weights / normalization_mass,
        torch.zeros_like(row_weights),
    )


def _weighted_row_race_keys(
    normalized_row_pdf: torch.Tensor,
    replay_uniforms: torch.Tensor,
) -> torch.Tensor:
    """Replayable exponential-race keys for weighted sampling without replacement."""

    tiny = torch.finfo(normalized_row_pdf.dtype).tiny
    uniforms = replay_uniforms.to(
        dtype=normalized_row_pdf.dtype,
        device=normalized_row_pdf.device,
    )
    exponential = -torch.log(uniforms.clamp_min(tiny))
    return torch.where(
        normalized_row_pdf > 0,
        torch.log(exponential) - torch.log(normalized_row_pdf),
        torch.full_like(normalized_row_pdf, torch.inf),
    )


def _document_weighted_row_ranks(
    complete: PackedBasisRowLayout,
    race_keys: torch.Tensor,
    positive_support: torch.Tensor,
) -> torch.Tensor:
    """Return every complete row's document-local weighted race rank."""

    row_positions = torch.arange(
        race_keys.shape[0],
        dtype=torch.int64,
        device=race_keys.device,
    )
    key_order = torch.argsort(race_keys, stable=True)
    keyed_rows = row_positions.index_select(0, key_order)
    document_order = torch.argsort(
        complete.document_ids.index_select(0, keyed_rows),
        stable=True,
    )
    race_order = keyed_rows.index_select(0, document_order)
    race_documents = complete.document_ids.index_select(
        0,
        race_order,
    )
    ordered_ranks = row_positions - complete.document_offsets.index_select(
        0,
        race_documents,
    )
    row_ranks = torch.empty_like(race_order)
    row_ranks.index_copy_(0, race_order, ordered_ranks)
    return torch.where(
        positive_support,
        row_ranks,
        torch.full_like(row_ranks, row_ranks.shape[0]),
    )


def _node_activation_ranks(
    topology: PackedBasisRefinementTopology,
    row_race_ranks: torch.Tensor,
) -> torch.Tensor:
    """Reduce each node to its earliest descendant weighted-race rank."""

    index = topology.index
    unactivated_rank = row_race_ranks.shape[0]
    activation_ranks = torch.full_like(
        index.node_stages,
        unactivated_rank,
    )
    activation_ranks.scatter_reduce_(
        0,
        index.coefficient_node_positions,
        row_race_ranks,
        reduce="amin",
        include_self=True,
    )
    maximum_stage = bounded_maximum_stage(index.node_stages)
    for stage in reversed(range(1, maximum_stage + 1)):
        stage_nodes = torch.nonzero(index.node_stages.eq(stage)).flatten()
        activation_ranks.scatter_reduce_(
            0,
            index.parent_positions.index_select(0, stage_nodes),
            activation_ranks.index_select(0, stage_nodes),
            reduce="amin",
            include_self=True,
        )
    return activation_ranks


def select_activation_rank_node_budget(
    document_race_offsets: torch.Tensor,
    node_document_ids: torch.Tensor,
    node_activation_ranks: torch.Tensor,
    node_costs: torch.Tensor,
    minimum_retained_nodes: torch.Tensor,
    document_budgets: torch.Tensor,
) -> torch.Tensor:
    """Apply one scalar budget cut to document-local node activations.

    ``node_activation_ranks`` gives each node's earliest document-local race
    rank.  ``node_costs`` gives its scalar charge, while
    ``minimum_retained_nodes`` names the already-closed unavoidable floor.
    The reduction aggregates every non-floor charge at its activation rank,
    admits the longest cumulative prefix beneath ``max(floor, budget)``, and
    returns the retained-node mask.  It depends on no basis geometry or graph
    representation; explicit and implicit topologies supply only these scalar
    relations.
    """

    device = document_race_offsets.device
    document_count = document_race_offsets.shape[0] - 1
    node_documents = node_document_ids.to(dtype=torch.int64, device=device)
    activation_ranks = node_activation_ranks.to(
        dtype=torch.int64,
        device=device,
    )
    costs = node_costs.to(dtype=torch.int64, device=device)
    floor = minimum_retained_nodes.to(dtype=torch.bool, device=device)

    floor_costs = costs.new_zeros(document_count)
    floor_costs.index_add_(
        0,
        node_documents[floor],
        costs[floor],
    )

    document_race_counts = document_race_offsets.diff()
    activates = ~floor & activation_ranks.lt(
        document_race_counts.index_select(0, node_documents)
    )
    activation_slots = document_race_offsets.index_select(
        0,
        node_documents[activates],
    ) + activation_ranks[activates]
    race_slot_count = int(document_race_offsets[-1].to(device="cpu"))
    activation_costs = costs.new_zeros(race_slot_count)
    activation_costs.index_add_(
        0,
        activation_slots,
        costs[activates],
    )

    race_document_ids = packed_owner_ids(document_race_offsets)
    cumulative_costs = activation_costs.cumsum(0)
    cumulative_origins = exclusive_prefix_offsets(activation_costs).index_select(
        0,
        document_race_offsets[:-1],
    )
    document_cumulative_costs = cumulative_costs - cumulative_origins.index_select(
        0,
        race_document_ids,
    )
    budgets = document_budgets.to(dtype=torch.int64, device=device)
    ceilings = torch.maximum(floor_costs, budgets)
    accepted_slots = (
        document_cumulative_costs
        + floor_costs.index_select(0, race_document_ids)
        <= ceilings.index_select(0, race_document_ids)
    )
    accepted_prefix_lengths = torch.bincount(
        race_document_ids[accepted_slots],
        minlength=document_count,
    )
    return floor | (
        activation_ranks
        < accepted_prefix_lengths.index_select(0, node_documents)
    )


def select_bounded_coefficient_row_race_prefix_budget(
    complete: CompleteTaskBasisDocumentLayout,
    row_race_ranks: torch.Tensor,
    document_budgets: torch.Tensor,
) -> SelectedTaskBasisDocumentLayout:
    """Apply the sole ranked cut to an already-bounded candidate topology.

    Compact callers first unrank at most ``E + 1`` race rows and their
    ancestors. This reduction allocates only against that bounded explicit
    frontier; it never accepts or constructs an implicit complete layout.
    """

    rows = complete.prepared.rows
    topology = complete.topology
    index = topology.index
    if row_race_ranks.shape != (rows.addresses.shape[0],):
        raise ValueError("coefficient-row race ranks are not row-aligned")
    node_activation_ranks = _node_activation_ranks(
        topology,
        row_race_ranks.to(dtype=torch.int64, device=rows.addresses.device),
    )
    minimum_retained_nodes = close_refinement_node_mask(
        topology,
        torch.zeros_like(topology.node_mandatory),
    )
    node_row_counts = index.node_coefficient_offsets.diff()
    node_documents = index.root_spans.document_ids.index_select(
        0, index.node_root_span_positions
    )
    retained_nodes = select_activation_rank_node_budget(
        rows.document_offsets,
        node_documents,
        node_activation_ranks,
        node_row_counts,
        minimum_retained_nodes,
        document_budgets,
    )
    return _realize_basis_selection_layout(
        complete,
        select_refinement_nodes_from_node_mask(topology, retained_nodes),
    )


def select_coefficient_row_pdf_budget(
    complete: CompleteTaskBasisDocumentLayout,
    selection: CoefficientRowPDFSelection,
    source_identities: torch.Tensor,
    *,
    replay_seed: int,
) -> SelectedTaskBasisDocumentLayout:
    """Select one complete-row PDF under a per-document row budget.

    The PDF has exactly one nonnegative weight per complete coefficient row.
    Each document is normalized and sampled independently by a replayable
    weighted-without-replacement exponential race. All row keys, ranks, node
    activation ranks, and cumulative costs are tensor reductions. Each node's
    activation rank is the minimum rank among rows in its descendant subtree,
    so every node and all rows it owns are charged exactly once. The scalar row
    budget admits one ranked cut; it is not a serial draw or a knapsack fill.
    Roots and the ancestor closure of source-mandatory nodes are the unavoidable
    floor, including when that floor already exceeds the budget. Final rows and
    rejection intervals are gathered by the shared causal graph reduction.

    This operation consumes no coefficient geometry, value, intrinsic-epsilon,
    or energy tensor. It returns only selected complete-row storage positions,
    their row layout, and the induced topology. Geometry adjustment, value and
    energy attachment, and the post-analysis rate receipt belong to the
    separate ``materialize_selected_task_basis_documents`` operation; the
    complete-value fold consumes row energy while constructing the intrinsic
    field and retains no row-aligned energy product.
    """

    rows = complete.prepared.rows
    normalized_pdf = _document_normalized_row_pdf(
        rows,
        selection.complete_coefficient_pdf,
    )
    race_keys = _weighted_row_race_keys(
        normalized_pdf,
        coefficient_row_replay_uniforms(
            rows,
            source_identities,
            replay_seed,
        ),
    )
    row_race_ranks = _document_weighted_row_ranks(
        rows,
        race_keys,
        normalized_pdf > 0,
    )
    return select_bounded_coefficient_row_race_prefix_budget(
        complete,
        row_race_ranks,
        selection.coefficient_row_budget,
    )


def _uniform_coefficient_row_weights(
    document_ids: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Evaluate the sole equal row-weight functional on one packed relation."""

    return torch.ones(
        document_ids.shape[0],
        dtype=dtype,
        device=document_ids.device,
    )


def uniform_complete_coefficient_row_pdf(
    complete: PackedBasisRowLayout,
) -> torch.Tensor:
    """Package uniform weights aligned with explicit complete rows."""

    return _uniform_coefficient_row_weights(complete.document_ids)


def uniform_compact_coefficient_row_pdf(
    blocks: PackedCompactCoefficientRowBlocks,
) -> PackedCompactCoefficientRowPDF:
    """Package uniform weights aligned with compact coefficient blocks."""

    return PackedCompactCoefficientRowPDF(
        _uniform_coefficient_row_weights(
            blocks.document_ids,
            dtype=torch.float64,
        )
    )


def _fine_to_coarse_log_linear_coefficient_row_weights(
    document_offsets: torch.Tensor,
    document_ids: torch.Tensor,
    refinement_stages: torch.Tensor,
    source_identities: torch.Tensor,
    *,
    replay_seed: int,
) -> torch.Tensor:
    """Evaluate the sole document-stage log-linear row-weight functional."""

    identities = source_identities.to(
        dtype=torch.int64, device=document_ids.device
    )
    document_count = document_offsets.shape[0] - 1
    match tuple(identities.shape):
        case (count,) if count == document_count:
            pass
        case unsupported:
            raise ValueError(
                "log-linear coefficient-row PDF requires exactly one source "
                f"identity per document, got shape {unsupported!r} for "
                f"{document_count} documents"
            )
    endpoints = right_closed_counter_uniforms(
        0, replay_seed, 0x4C4F474C494E, identities
    )
    maximum_stage = torch.zeros(
        document_count, dtype=torch.int64, device=document_ids.device
    )
    maximum_stage.scatter_reduce_(
        0,
        document_ids,
        refinement_stages,
        reduce="amax",
        include_self=True,
    )
    aligned_maximum = maximum_stage.index_select(0, document_ids)
    fractions = torch.where(
        aligned_maximum.gt(0),
        refinement_stages.to(torch.float64)
        / aligned_maximum.to(torch.float64).clamp_min(1),
        torch.zeros_like(refinement_stages, dtype=torch.float64),
    )
    return torch.exp(
        fractions * torch.log(endpoints).index_select(0, document_ids)
    )


def fine_to_coarse_log_linear_compact_coefficient_row_pdf(
    blocks: PackedCompactCoefficientRowBlocks,
    source_identities: torch.Tensor,
    *,
    replay_seed: int,
) -> PackedCompactCoefficientRowPDF:
    """Package log-linear weights aligned with compact coefficient blocks."""

    return PackedCompactCoefficientRowPDF(
        _fine_to_coarse_log_linear_coefficient_row_weights(
            blocks.document_offsets,
            blocks.document_ids,
            blocks.refinement_stages,
            source_identities,
            replay_seed=replay_seed,
        )
    )


def fine_to_coarse_log_linear_complete_coefficient_row_pdf(
    complete: PackedBasisRowLayout,
    source_identities: torch.Tensor,
    *,
    replay_seed: int,
) -> torch.Tensor:
    """Return the value-free exponential survival prior over graph stages.

    For document ``d``, a replayable endpoint ``u_d`` is drawn from the shared
    discrete ``U(0, 1]`` lowering using its immutable source identity and replay
    seed. A row at literal refinement stage ``s`` in a document whose maximum
    present stage is ``S_d`` receives

    ``exp((s / S_d) * log(u_d))``.

    The coarsest stage therefore has weight one, the finest stage has a
    literally uniform retention endpoint, and intermediate weights are linear
    in log probability. A document with only stage zero receives the uniform
    PDF. Roots and source-mandatory nodes remain the existing selector's
    unconditional floor; ancestry, row costs, and the scalar budget are not
    recomputed here. The replay seed is draw state and does not add a field to
    ``CoefficientRowPDFSelection``.
    """

    return _fine_to_coarse_log_linear_coefficient_row_weights(
        complete.document_offsets,
        complete.document_ids,
        complete.refinement_stages,
        source_identities,
        replay_seed=replay_seed,
    )


def epsilon_ztc_complete_coefficient_row_pdf(
    complete: PackedBasisRowLayout,
    complete_edge_field: PackedBasisGraphField,
    rate_measure: PackedDocumentLogEpsilonProbabilityMeasure,
) -> torch.Tensor:
    """Integrate one complete epsilon-ZTC edge field into complete-row weights.

    ``complete_edge_field.values`` has columns ``[log_critical_epsilon,
    positive_precision]`` and one row for every child in the complete graph's
    present CSR edge relation.  For edge ``e`` owned by document ``d``, this
    reduction evaluates

    ``sum_z mass[d, z] * sigmoid(precision[e] * (critical[e] - z))``.

    The resulting conditional transition priority is scattered to the edge's
    child node and gathered through each complete coefficient row's explicit
    refinement-node position.  Every row owned by one node consequently has
    the same edge priority, while connector-only nodes allocate no row.
    Roots have zero weight because the shared selector retains them
    unconditionally.  No path product appears here: the edge field describes
    child survival conditional on its accepted-parent prefix, while
    ``select_coefficient_row_pdf_budget`` owns the one ancestor-closure and
    exact node-cost reduction.

    Edge-level offsets define the one packed ragged edge/measure relation.
    Fixed-capacity physical covers lower that relation to segmented
    log-sum-exp reductions, without document-, edge-, or atom-level Python
    control flow and without allocating its complete Cartesian expansion.
    Field evaluation, segmented integration, scatter, and gather remain
    independent of source kind, support rank, arity, or refinement depth.
    """

    index = complete_edge_field.index
    child_nodes = complete_edge_field.field_node_positions
    field_values = complete_edge_field.values.to(torch.float64)
    match (
        tuple(field_values.shape),
        torch.equal(child_nodes, index.child_positions),
        bool(torch.isfinite(field_values).all().item()),
        bool((field_values[:, 1] > 0).all().item())
        if field_values.ndim == 2 and field_values.shape[1] == 2
        else False,
    ):
        case ((edge_count, 2), True, True, True) if (
            edge_count == child_nodes.shape[0]
        ):
            pass
        case _:
            raise ValueError(
                "epsilon-ZTC PDF integration requires one finite "
                "[log-critical-epsilon, positive-precision] row for every "
                "present CSR edge in exact order"
            )
    edge_root_spans = index.node_root_span_positions.index_select(
        0,
        child_nodes,
    )
    edge_documents = index.root_spans.document_ids.index_select(
        0,
        edge_root_spans,
    )
    rate_document_offsets = rate_measure.document_offsets.to(
        dtype=torch.int64,
        device=child_nodes.device,
    )
    document_count = index.root_spans.document_offsets.shape[0] - 1
    measure_log_epsilon = rate_measure.log_epsilon.to(
        dtype=torch.float64,
        device=field_values.device,
    )
    measure_mass = rate_measure.probability_mass.to(
        dtype=torch.float64,
        device=field_values.device,
    )
    match tuple(rate_document_offsets.shape):
        case (offset_count,) if offset_count == document_count + 1:
            pass
        case unsupported:
            raise ValueError(
                "log-epsilon measure offsets must have exactly one terminal "
                f"offset for {document_count} documents, got {unsupported!r}"
            )
    match measure_log_epsilon.shape == measure_mass.shape:
        case True:
            pass
        case False:
            raise ValueError(
                "log-epsilon coordinates and probability masses are not "
                "aligned"
            )
    match (
        bool((rate_document_offsets.diff() > 0).all().item()),
        int(rate_document_offsets[0].item()) == 0,
        int(rate_document_offsets[-1].item()) == measure_log_epsilon.shape[0],
        bool((~torch.isnan(measure_log_epsilon)).all().item()),
        bool(
            (torch.isfinite(measure_mass) & (measure_mass >= 0)).all().item()
        ),
    ):
        case True, True, True, True, True:
            pass
        case _:
            raise ValueError(
                "epsilon-ZTC PDF integration requires one nonempty valid "
                "ragged log-epsilon probability measure per document"
            )

    atom_documents = packed_owner_ids(rate_document_offsets)
    document_mass = measure_mass.new_zeros(document_count)
    document_mass.index_add_(0, atom_documents, measure_mass)
    match bool(
        torch.isclose(
            document_mass,
            torch.ones_like(document_mass),
            rtol=1e-10,
            atol=1e-12,
        ).all().item()
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "log-epsilon probability mass does not sum to one per "
                "document"
            )

    match bool(
        (edge_documents[1:] >= edge_documents[:-1]).all().item()
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "epsilon-ZTC PDF integration requires the canonical packed "
                "document-contiguous CSR edge order"
            )
    edge_atom_counts = rate_document_offsets.diff().index_select(
        0,
        edge_documents,
    )
    edge_pair_offsets = exclusive_prefix_offsets(edge_atom_counts)
    match bool(
        (edge_pair_offsets[1:] > edge_pair_offsets[:-1]).all().item()
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "epsilon-ZTC edge/measure pair offsets overflowed their "
                "packed int64 relation"
            )
    edge_log_priority = field_values.new_full(
        (child_nodes.shape[0],),
        -torch.inf,
    )
    measure_log_mass = torch.log(measure_mass)
    pair_count = int(edge_pair_offsets[-1].to(device="cpu"))
    for pair_cover_begin in range(
        0,
        pair_count,
        _EPSILON_ZTC_PAIR_COVER_CAPACITY,
    ):
        pair_cover_end = min(
            pair_cover_begin + _EPSILON_ZTC_PAIR_COVER_CAPACITY,
            pair_count,
        )
        pair_positions = torch.arange(
            pair_cover_begin,
            pair_cover_end,
            dtype=torch.int64,
            device=field_values.device,
        )
        pair_edges = torch.searchsorted(
            edge_pair_offsets[1:],
            pair_positions,
            right=True,
        )
        pair_documents = edge_documents.index_select(0, pair_edges)
        pair_atoms = (
            rate_document_offsets.index_select(0, pair_documents)
            + pair_positions
            - edge_pair_offsets.index_select(0, pair_edges)
        )
        pair_field_values = field_values.index_select(0, pair_edges)
        pair_log_priority = (
            measure_log_mass.index_select(0, pair_atoms)
            + torch.nn.functional.logsigmoid(
                pair_field_values[:, 1]
                * (
                    pair_field_values[:, 0]
                    - measure_log_epsilon.index_select(0, pair_atoms)
                )
            )
        )

        segment_starts = torch.ones_like(pair_edges, dtype=torch.bool)
        segment_starts[1:] = pair_edges[1:] != pair_edges[:-1]
        pair_segment_ids = segment_starts.to(torch.int64).cumsum(0) - 1
        segment_log_max = pair_log_priority.new_full(
            pair_log_priority.shape,
            -torch.inf,
        )
        segment_log_max.scatter_reduce_(
            0,
            pair_segment_ids,
            pair_log_priority,
            reduce="amax",
            include_self=True,
        )
        pair_log_max = segment_log_max.index_select(
            0,
            pair_segment_ids,
        )
        finite_pair_segment = torch.isfinite(pair_log_max)
        finite_pair_log_priority = torch.where(
            finite_pair_segment,
            pair_log_priority,
            torch.zeros_like(pair_log_priority),
        )
        finite_pair_log_max = torch.where(
            finite_pair_segment,
            pair_log_max,
            torch.zeros_like(pair_log_max),
        )
        segment_scaled_mass = torch.zeros_like(pair_log_priority)
        segment_scaled_mass.index_add_(
            0,
            pair_segment_ids,
            torch.exp(
                finite_pair_log_priority - finite_pair_log_max
            )
            * finite_pair_segment.to(pair_log_priority.dtype),
        )
        present_segment_ids = pair_segment_ids[segment_starts]
        covered_edges = pair_edges[segment_starts]
        covered_log_max = segment_log_max.index_select(
            0,
            present_segment_ids,
        )
        covered_scaled_mass = segment_scaled_mass.index_select(
            0,
            present_segment_ids,
        )
        covered_log_priority = torch.where(
            torch.isfinite(covered_log_max),
            covered_log_max + torch.log(covered_scaled_mass),
            torch.full_like(covered_log_max, -torch.inf),
        )
        edge_log_priority.index_copy_(
            0,
            covered_edges,
            torch.logaddexp(
                edge_log_priority.index_select(0, covered_edges),
                covered_log_priority,
            ),
        )

    edge_document_log_scale = field_values.new_full(
        (document_count,),
        -torch.inf,
    )
    edge_document_log_scale.scatter_reduce_(
        0,
        edge_documents,
        edge_log_priority,
        reduce="amax",
        include_self=True,
    )
    scaled_edge_log_priority = edge_log_priority - (
        edge_document_log_scale.index_select(0, edge_documents)
    )
    finite_edge_priority = torch.isfinite(edge_log_priority)
    edge_priority = torch.where(
        finite_edge_priority,
        torch.exp(scaled_edge_log_priority),
        torch.zeros_like(edge_log_priority),
    )
    match bool(
        (
            ~finite_edge_priority
            | ((edge_priority > 0) & torch.isfinite(edge_priority))
        ).all().item()
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "a finite positive epsilon-ZTC transition priority "
                "underflowed during complete-row PDF realization"
            )

    node_priority = field_values.new_zeros(index.node_stages.shape[0])
    node_priority.index_copy_(0, child_nodes, edge_priority)
    node_priority = torch.where(
        index.parent_positions < 0,
        torch.zeros_like(node_priority),
        node_priority,
    )
    return node_priority.index_select(
        0,
        complete.refinement_node_positions,
    )


def _realize_basis_selection_layout(
    complete: CompleteTaskBasisDocumentLayout,
    selected: BasisRefinementSelection,
) -> SelectedTaskBasisDocumentLayout:
    """Restrict the value-free row and topology products once."""

    coefficient_positions = selected.coefficient_positions
    topology = induced_refinement_topology(complete.topology, selected)
    selected_layout = select_basis_row_layout_positions(
        complete.prepared.rows,
        coefficient_positions,
    )
    nodes = topology.index.coefficient_node_positions
    selected_layout = selected_layout._replace(
        root_span_positions=topology.index.node_root_span_positions.index_select(
            0,
            nodes,
        ),
        refinement_stages=topology.index.node_stages.index_select(0, nodes),
        refinement_node_positions=nodes,
    )
    return SelectedTaskBasisDocumentLayout(
        coefficient_positions,
        selected_layout,
        topology,
    )


def complete_coefficient_row_selection_layout(
    complete: CompleteTaskBasisDocumentLayout,
) -> SelectedTaskBasisDocumentLayout:
    """Expose the exact complete row/topology relation for exogenous passes.

    This is not a PDF/budget selector.  It preserves every present graph node,
    including connector-only subtrees that own no coefficient row, while using
    the one shared selection-layout realization for row and topology binding.
    """

    return _realize_basis_selection_layout(
        complete,
        select_refinement_nodes_from_node_mask(
            complete.topology,
            torch.ones_like(complete.topology.node_mandatory),
        ),
    )


__all__ = [
    "CoefficientRowPDFSelection",
    "PackedCompactCoefficientRacePrefix",
    "PackedCompactCoefficientRowBlocks",
    "PackedCompactCoefficientRowPDF",
    "PackedDocumentLogEpsilonProbabilityMeasure",
    "compact_coefficient_row_pdf_race_prefix",
    "coefficient_row_budget_distribution_log_epsilon_probability_measure",
    "coefficient_row_replay_uniforms",
    "complete_coefficient_row_selection_layout",
    "document_coefficient_row_budgets",
    "epsilon_ztc_complete_coefficient_row_pdf",
    "fine_to_coarse_log_linear_complete_coefficient_row_pdf",
    "fine_to_coarse_log_linear_compact_coefficient_row_pdf",
    "select_activation_rank_node_budget",
    "select_coefficient_row_pdf_budget",
    "select_bounded_coefficient_row_race_prefix_budget",
    "uniform_complete_coefficient_row_pdf",
    "uniform_compact_coefficient_row_pdf",
]
