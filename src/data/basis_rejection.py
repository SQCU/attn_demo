"""One coefficient-row PDF and budget realization for every basis."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .basis_refinement_graph import (
    induced_refinement_topology,
    log_epsilon_rate_curve,
    select_refinement_nodes_from_node_mask,
)
from .basis_rows import (
    PackedBasisGraphField,
    PackedBasisCriticalEpsilonField,
    PackedBasisRefinementTopology,
    PackedBasisRowLayout,
    select_basis_row_layout_positions,
)
from .document_lowering import (
    CompleteTaskBasisDocumentLayout,
    SelectedTaskBasisDocumentLayout,
    TaskBasisGeometryLayout,
)
from .source_sampling import (
    exclusive_prefix_offsets,
    mix_uint64,
    packed_owner_ids,
    right_closed_counter_uniforms,
    unsigned_remainder,
)
from .task_basis_types import (
    Selection,
    UniformPDF,
    UniformBudget,
    budget_interval,
)


_EPSILON_ZTC_ATOM_BLOCK = 256
_RAGGED_RACE_BLOCK = 256
_SWAP_BLOCK = 256


class PackedCompactCoefficientRowBlocks(NamedTuple):
    """Power-of-two row segments, including algebraic strided repeats.

    Descriptor ``g`` denotes the canonical document-local rows

    ``complete_row_origins[g] + i * repeat_strides[g] + j``

    where ``0 <= i < repeat_counts[g]`` and
    ``0 <= j < row_counts[g]``. The refinement stage and compact PDF weight
    are constant across the descriptor.
    """

    document_offsets: torch.Tensor
    document_row_counts: torch.Tensor
    document_maximum_refinement_stages: torch.Tensor
    document_ids: torch.Tensor
    row_counts: torch.Tensor
    complete_row_origins: torch.Tensor
    refinement_stages: torch.Tensor
    repeat_counts: torch.Tensor
    repeat_strides: torch.Tensor


class BlockPDF(NamedTuple):
    """One constant nonnegative row weight per compact interval."""

    block_weights: torch.Tensor


class RacePrefix(NamedTuple):
    """Bounded weighted-race prefix in canonical complete-row identity."""

    document_offsets: torch.Tensor
    document_ids: torch.Tensor
    complete_row_positions: torch.Tensor
    race_ranks: torch.Tensor


class PackedEdgeRowSegments(NamedTuple):
    """Canonical coefficient-row segments owned by present graph edges.

    Segment ``s`` gathers edge ``edge_positions[s]`` and writes its scalar PDF
    weight to

    ``document_row_offsets[edge_document_ids[edge_positions[s]]]``
    ``+ row_origins[s] + i * repeat_strides[s] + j``

    for ``0 <= i < repeat_counts[s]`` and
    ``0 <= j < row_counts[s]``. Multiple segments may name one edge; the
    segments partition the non-root coefficient rows. Root rows are the
    zero-weight complement. ``row_count`` is the construction-owned host
    cardinality used to allocate that final dense PDF without a device read.
    """

    row_count: int
    document_row_offsets: torch.Tensor
    edge_document_ids: torch.Tensor
    edge_positions: torch.Tensor
    row_origins: torch.Tensor
    row_counts: torch.Tensor
    repeat_counts: torch.Tensor
    repeat_strides: torch.Tensor


class EdgeDomain(NamedTuple):
    """Target-free graph, geometry, and row lowering for edge inference."""

    topology: PackedBasisRefinementTopology
    geometry: TaskBasisGeometryLayout
    row_segments: PackedEdgeRowSegments
    runtime_scalar_counts: torch.Tensor
    address_column_counts: torch.Tensor


def explicit_edge_domain(
    layout: CompleteTaskBasisDocumentLayout,
) -> EdgeDomain:
    """Project one complete occupied topology into canonical row segments."""

    prepared = layout.prepared
    index = layout.topology.index
    child_nodes = index.child_positions
    edge_row_counts = (
        index.node_coefficient_offsets.index_select(0, child_nodes + 1)
        - index.node_coefficient_offsets.index_select(0, child_nodes)
    )
    edge_positions = torch.arange(
        child_nodes.shape[0],
        dtype=torch.int64,
        device=child_nodes.device,
    )
    segment_edges = edge_positions.repeat_interleave(edge_row_counts)
    segment_offsets = exclusive_prefix_offsets(edge_row_counts)
    segment_positions = torch.arange(
        segment_edges.shape[0],
        dtype=torch.int64,
        device=child_nodes.device,
    )
    serialized_rows = (
        index.node_coefficient_offsets.index_select(
            0, child_nodes.index_select(0, segment_edges)
        )
        + segment_positions
        - segment_offsets.index_select(0, segment_edges)
    )
    source_rows = prepared.serialized_input_row_positions.index_select(
        0, serialized_rows
    )
    edge_roots = index.node_root_span_positions.index_select(0, child_nodes)
    edge_documents = index.root_spans.document_ids.index_select(0, edge_roots)
    starts = torch.ones(
        source_rows.shape[0], dtype=torch.bool, device=source_rows.device
    )
    starts[1:] = (
        segment_edges[1:].ne(segment_edges[:-1])
        | source_rows[1:].ne(source_rows[:-1] + 1)
    )
    boundaries = torch.nonzero(torch.cat((
        starts,
        starts.new_ones(1),
    ))).flatten()
    run_starts = boundaries[:-1]
    run_limits = boundaries[1:]
    run_edges = segment_edges.index_select(0, run_starts)
    run_documents = edge_documents.index_select(0, run_edges)
    run_origins = source_rows.index_select(0, run_starts)
    run_counts = run_limits - run_starts
    return EdgeDomain(
        topology=layout.topology,
        geometry=prepared.geometry,
        row_segments=PackedEdgeRowSegments(
            row_count=prepared.rows.addresses.shape[0],
            document_row_offsets=prepared.rows.document_offsets,
            edge_document_ids=edge_documents,
            edge_positions=run_edges,
            row_origins=(
                run_origins
                - prepared.rows.document_offsets.index_select(
                    0, run_documents
                )
            ),
            row_counts=run_counts,
            repeat_counts=run_counts.new_ones(run_counts.shape[0]),
            repeat_strides=run_counts,
        ),
        runtime_scalar_counts=prepared.runtime_scalar_counts,
        address_column_counts=prepared.address_column_counts,
    )


class LogEpsilonMeasure(NamedTuple):
    """One ragged probability measure over log-epsilon for each document.

    ``document_offsets`` partitions the logical prefix of the aligned
    ``log_epsilon`` and ``probability_mass`` storage; any trailing rows are
    construction-owned physical slack. Each document's masses are the
    pushforward of its configured coefficient-row budget distribution through
    the shared intrinsic rate-coordinate law. This measure produces a PDF; it
    is not a third operand of ``Selection``.
    """

    document_offsets: torch.Tensor
    log_epsilon: torch.Tensor
    probability_mass: torch.Tensor


def log_epsilon_measure(
    topology: PackedBasisRefinementTopology,
    critical_epsilon: PackedBasisCriticalEpsilonField,
    configured_budget: int | UniformBudget,
) -> LogEpsilonMeasure:
    """Push one configured scalar-budget law through the intrinsic rate curve.

    A fixed integer is a point mass.  An inclusive-uniform integer law is
    integrated exactly by intersecting its support with the constant intervals
    of the shared intrinsic budget-to-log-epsilon step function.  The result is
    therefore ragged in documents and in their intrinsic curve coordinates.
    Zero-mass intervals remain in the construction-owned physical capacity;
    it never expands a potentially large integer budget interval, dynamically
    compacts measure atoms, or samples a surrogate rate coordinate.

    This probability measure is preparation input to
    ``epsilon_row_pdf``. That functional produces
    the ordinary complete-row PDF consumed beside one realized scalar budget
    by ``Selection``; the measure does not add a selector
    field.
    """

    minimum, maximum, budget_cardinality = (
        budget_interval(configured_budget)
    )

    curve = log_epsilon_rate_curve(topology, critical_epsilon)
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
    # The host already owns this structural upper bound. Present candidates
    # form the logical prefix [0, Q), while absent candidates are bijected onto
    # the physical slack suffix [Q, D + L). All tensors therefore retain their
    # construction-owned shapes without a Boolean-indexed dynamic output.
    measure_capacity = document_count + curve.log_epsilon.shape[0]
    ordered_log_epsilon = curve.log_epsilon.new_empty((measure_capacity,))
    ordered_budget_counts = curve.document_offsets.new_empty(
        (measure_capacity,)
    )
    upper_destinations = measure_document_offsets[:-1]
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
    )
    candidate_present = torch.cat((upper_present, level_present))
    candidate_present_destinations = torch.cat(
        (upper_destinations, level_destinations)
    )
    candidate_absent_positions = exclusive_prefix_offsets(
        (~candidate_present).to(torch.int64)
    )[:-1]
    candidate_destinations = torch.where(
        candidate_present,
        candidate_present_destinations,
        measure_document_offsets[-1] + candidate_absent_positions,
    )
    ordered_log_epsilon.index_copy_(
        0,
        candidate_destinations,
        torch.cat((curve.upper_log_epsilon, curve.log_epsilon)),
    )
    ordered_budget_counts.index_copy_(
        0,
        candidate_destinations,
        torch.cat((upper_budget_counts, level_budget_counts)),
    )
    return LogEpsilonMeasure(
        document_offsets=measure_document_offsets,
        log_epsilon=ordered_log_epsilon,
        probability_mass=(
            ordered_budget_counts.to(torch.float64)
            / float(budget_cardinality)
        ),
    )


def edge_measure(
    domain: EdgeDomain,
    predicted_field: torch.Tensor,
    configured_budget: int | UniformBudget,
) -> LogEpsilonMeasure:
    """Push the independent budget law through one predicted edge field."""

    index = domain.topology.index
    critical = predicted_field.new_full(
        (index.node_stages.shape[0],),
        torch.inf,
        dtype=torch.float64,
    )
    critical.index_copy_(
        0,
        index.child_positions,
        predicted_field[:, 0].to(torch.float64),
    )
    return log_epsilon_measure(
        domain.topology,
        PackedBasisCriticalEpsilonField(critical),
        configured_budget,
    )


def document_coefficient_row_budgets(
    source_identities: torch.Tensor,
    configured_budget: int | UniformBudget,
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
    minimum, maximum, cardinality = budget_interval(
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


def _compact_product_permutation(
    positions: torch.Tensor,
    segment_widths: torch.Tensor,
    repeat_counts: torch.Tensor,
    keys: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Biject counters onto arbitrary-repeat, dyadic-width coordinates.

    The first dyadic permutation maps the segment coordinate. A keyed modular
    translation then shears the arbitrary-size repeat coordinate by that
    permuted segment coordinate. The second dyadic permutation is keyed by the
    translated repeat coordinate. Each step is reversible while holding its
    other coordinate fixed, so their composition is a bijection on the exact
    Cartesian product without masking by its non-dyadic cardinality, collision
    repair, cycle walking, or serial proposal.
    """

    repeat_positions = torch.div(
        positions,
        segment_widths,
        rounding_mode="floor",
    )
    segment_positions = torch.remainder(positions, segment_widths)
    permuted_segments = _compact_dyadic_permutation(
        segment_positions,
        segment_widths,
        mix_uint64(keys ^ keys.new_tensor(0x50524F445F534547)),
    )
    repeat_translations = unsigned_remainder(
        mix_uint64(
            keys
            ^ mix_uint64(permuted_segments)
            ^ keys.new_tensor(0x50524F445F524550)
        ),
        repeat_counts,
    )
    permuted_repeats = torch.remainder(
        repeat_positions - (repeat_counts - repeat_translations),
        repeat_counts,
    )
    permuted_segments = _compact_dyadic_permutation(
        permuted_segments,
        segment_widths,
        mix_uint64(
            keys
            ^ mix_uint64(permuted_repeats)
            ^ keys.new_tensor(0x50524F445F534852)
        ),
    )
    return permuted_repeats, permuted_segments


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


@triton.jit
def _swap_mix(values):
    additive = tl.full(
        values.shape, -7046029254386353131, tl.int64
    ).to(tl.uint64)
    multiplier_a = tl.full(
        values.shape, -4658895280553007687, tl.int64
    ).to(tl.uint64)
    multiplier_b = tl.full(
        values.shape, -7723592293110705685, tl.int64
    ).to(tl.uint64)
    values += additive
    values = (values ^ (values >> 30)) * multiplier_a
    values = (values ^ (values >> 27)) * multiplier_b
    return values ^ (values >> 31)


@triton.jit(do_not_specialize=["position_count"])
def _swap_permute_kernel(
    positions,
    cardinalities,
    document_keys,
    output,
    position_count,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offsets < position_count
    values = tl.load(positions + offsets, mask=live, other=0).to(tl.uint64)
    cardinality = tl.load(
        cardinalities + offsets, mask=live, other=1
    ).to(tl.uint64)
    document_key = tl.load(
        document_keys + offsets, mask=live, other=0
    ).to(tl.uint64)
    round_salt = tl.full(values.shape, 0x535741500000, tl.uint64)
    pair_salt = tl.full(values.shape, 0x5041495253574150, tl.uint64)

    for round_ordinal in tl.static_range(0, 16):
        round_key = _swap_mix(
            document_key ^ (round_salt + round_ordinal)
        )
        pivot = round_key % cardinality
        partner = tl.where(
            pivot >= values,
            pivot - values,
            cardinality - (values - pivot),
        )
        pair_key = tl.minimum(values, partner)
        swap = (
            _swap_mix(
                round_key ^ _swap_mix(pair_key) ^ pair_salt
            )
            & 1
        ) != 0
        values = tl.where(swap & (values != partner), partner, values)

    shift_salt = tl.full(values.shape, 0x53484946545F5052, tl.uint64)
    shift = _swap_mix(document_key ^ shift_salt) % cardinality
    wrap_threshold = cardinality - shift
    values = tl.where(
        values >= wrap_threshold,
        values - wrap_threshold,
        values + shift,
    )
    tl.store(output + offsets, values, mask=live)


def _swap_permute(
    positions: torch.Tensor,
    cardinalities: torch.Tensor,
    document_keys: torch.Tensor,
) -> torch.Tensor:
    """Apply a fixed counter-keyed bijection to arbitrary finite domains."""

    result = torch.empty_like(positions)
    position_count = positions.numel()
    if position_count == 0:
        return result
    _swap_permute_kernel[
        (triton.cdiv(position_count, _SWAP_BLOCK),)
    ](
        positions,
        cardinalities,
        document_keys,
        result,
        position_count,
        BLOCK=_SWAP_BLOCK,
    )
    return result


def _race_counts(
    populations: torch.Tensor,
    budgets: torch.Tensor,
    floors: torch.Tensor,
) -> torch.Tensor:
    """Saturate ``min(population, max(budget, floor) + 1)`` exactly."""

    bounded = torch.minimum(populations, torch.maximum(budgets, floors))
    return bounded + bounded.lt(populations).to(torch.int64)


def _uniform_race_prefix(
    document_row_counts: torch.Tensor,
    source_identities: torch.Tensor,
    coefficient_row_budgets: torch.Tensor,
    mandatory_row_counts: torch.Tensor,
    *,
    replay_seed: int,
) -> RacePrefix:
    """Unrank the sufficient equal-weight prefix in each complete domain."""

    device = document_row_counts.device
    identities = source_identities.to(dtype=torch.int64, device=device)
    budgets = coefficient_row_budgets.to(dtype=torch.int64, device=device)
    floors = mandatory_row_counts.to(dtype=torch.int64, device=device)
    prefix_counts = _race_counts(document_row_counts, budgets, floors)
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
    row_cardinalities = document_row_counts.index_select(
        0,
        prefix_documents,
    )
    identity_keys = mix_uint64(
        mix_uint64(identities)
        ^ identities.new_tensor(replay_seed)
        ^ identities.new_tensor(0x554E49464F524D)
    ).index_select(0, prefix_documents)
    return RacePrefix(
        document_offsets=prefix_offsets,
        document_ids=prefix_documents,
        complete_row_positions=_swap_permute(
            race_ranks,
            row_cardinalities,
            identity_keys,
        ),
        race_ranks=race_ranks,
    )


def _block_race_prefix(
    blocks: PackedCompactCoefficientRowBlocks,
    pdf: BlockPDF,
    source_identities: torch.Tensor,
    coefficient_row_budgets: torch.Tensor,
    mandatory_row_counts: torch.Tensor,
    *,
    replay_seed: int,
) -> RacePrefix:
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
    block_populations = blocks.row_counts * blocks.repeat_counts
    bounded_slots = torch.minimum(block_populations, block_ceilings)
    slot_counts = torch.where(
        weights.gt(0),
        bounded_slots + bounded_slots.lt(block_populations).to(torch.int64),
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
    counts = block_populations.index_select(0, slot_blocks)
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
    repeat_positions, segment_positions = _compact_product_permutation(
        local_ranks,
        blocks.row_counts.index_select(0, slot_blocks),
        blocks.repeat_counts.index_select(0, slot_blocks),
        mix_uint64(block_keys ^ block_keys.new_tensor(0x5052505F5354524D)),
    )
    complete_positions = (
        origins
        + repeat_positions
        * blocks.repeat_strides.index_select(0, slot_blocks)
        + segment_positions
    )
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
            block_populations,
            torch.zeros_like(blocks.row_counts),
        ),
    )
    prefix_counts = _race_counts(
        positive_document_rows,
        budgets,
        floors,
    )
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
    return RacePrefix(
        document_offsets=prefix_offsets,
        document_ids=prefix_documents,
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


def _dense_race_prefix(
    document_row_offsets: torch.Tensor,
    complete_coefficient_pdf: torch.Tensor,
    source_identities: torch.Tensor,
    coefficient_row_budgets: torch.Tensor,
    mandatory_row_counts: torch.Tensor,
    *,
    replay_seed: int,
) -> RacePrefix:
    """Join an opaque complete-row PDF to an implicit layout and bound its race.

    An arbitrary dense PDF necessarily exposes every complete-row mass.  This
    reduction inspects those masses against implicit document-local ordinals,
    but constructs no coefficient address, topology, value, or complete row
    layout.  Only the first ``max(budget, floor) + 1`` positive-mass arrivals
    per document survive the ragged merge into the compact ancestor-closure
    boundary. Structured PDFs use their direct compact race and do
    not enter this dense inspection path.
    """

    device = document_row_offsets.device
    document_row_counts = document_row_offsets.diff()
    document_count = document_row_counts.shape[0]
    complete_documents = torch.repeat_interleave(
        torch.arange(document_count, dtype=torch.int64, device=device),
        document_row_counts,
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
    budgets = coefficient_row_budgets.to(dtype=torch.int64, device=device)
    floors = mandatory_row_counts.to(dtype=torch.int64, device=device)
    prefix_counts = _race_counts(
        positive_counts,
        budgets,
        floors,
    )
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
    return RacePrefix(
        document_offsets=prefix_offsets,
        document_ids=prefix_documents,
        complete_row_positions=retained_local_positions,
        race_ranks=race_ranks,
    )


def race_prefix(
    domain: PackedCompactCoefficientRowBlocks | PackedBasisRowLayout,
    selection: Selection[
        UniformPDF | BlockPDF | torch.Tensor,
        torch.Tensor,
    ],
    source_identities: torch.Tensor,
    mandatory_row_counts: torch.Tensor,
    *,
    replay_seed: int,
) -> RacePrefix:
    """Realize one bounded PDF race in canonical complete-row identity."""

    match domain, selection:
        case (
            PackedCompactCoefficientRowBlocks() as blocks,
            Selection(UniformPDF(), budgets),
        ):
            return _uniform_race_prefix(
                blocks.document_row_counts,
                source_identities,
                budgets,
                mandatory_row_counts,
                replay_seed=replay_seed,
            )
        case (
            PackedBasisRowLayout() as rows,
            Selection(UniformPDF(), budgets),
        ):
            return _uniform_race_prefix(
                rows.document_offsets.diff(),
                source_identities,
                budgets,
                mandatory_row_counts,
                replay_seed=replay_seed,
            )
        case (
            PackedCompactCoefficientRowBlocks() as blocks,
            Selection(BlockPDF() as pdf, budgets),
        ):
            return _block_race_prefix(
                blocks,
                pdf,
                source_identities,
                budgets,
                mandatory_row_counts,
                replay_seed=replay_seed,
            )
        case (
            PackedCompactCoefficientRowBlocks() as blocks,
            Selection(torch.Tensor() as pdf, budgets),
        ):
            return _dense_race_prefix(
                exclusive_prefix_offsets(blocks.document_row_counts),
                pdf,
                source_identities,
                budgets,
                mandatory_row_counts,
                replay_seed=replay_seed,
            )
        case (
            PackedBasisRowLayout() as rows,
            Selection(torch.Tensor() as pdf, budgets),
        ):
            return _dense_race_prefix(
                rows.document_offsets,
                pdf,
                source_identities,
                budgets,
                mandatory_row_counts,
                replay_seed=replay_seed,
            )
        case unsupported:
            raise TypeError(
                "unsupported coefficient-row race domain and PDF "
                f"{unsupported!r}"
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


def select_activation_rank_node_budget(
    document_race_offsets: torch.Tensor,
    race_slot_count: int,
    node_document_ids: torch.Tensor,
    node_activation_ranks: torch.Tensor,
    node_costs: torch.Tensor,
    minimum_retained_nodes: torch.Tensor,
    document_budgets: torch.Tensor,
) -> torch.Tensor:
    """Apply one scalar budget cut to document-local node activations.

    ``race_slot_count`` is the retained host shape of the aligned race-rank
    tensor. ``node_activation_ranks`` gives each node's earliest document-local
    race rank.  ``node_costs`` gives its scalar charge, while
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


def _fine_to_coarse_log_linear_coefficient_row_weights(
    document_ids: torch.Tensor,
    refinement_stages: torch.Tensor,
    document_maximum_refinement_stages: torch.Tensor,
    source_identities: torch.Tensor,
    *,
    replay_seed: int,
) -> torch.Tensor:
    """Evaluate the sole document-stage log-linear row-weight functional."""

    identities = source_identities.to(
        dtype=torch.int64, device=document_ids.device
    )
    maximum_stages = document_maximum_refinement_stages.to(
        dtype=torch.int64,
        device=document_ids.device,
    )
    document_count = maximum_stages.shape[0]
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
    aligned_maximum = maximum_stages.index_select(0, document_ids)
    fractions = torch.where(
        aligned_maximum.gt(0),
        refinement_stages.to(torch.float64)
        / aligned_maximum.to(torch.float64).clamp_min(1),
        torch.zeros_like(refinement_stages, dtype=torch.float64),
    )
    return torch.exp(
        fractions * torch.log(endpoints).index_select(0, document_ids)
    )


def log_linear_row_pdf(
    domain: PackedCompactCoefficientRowBlocks | PackedBasisRowLayout,
    source_identities: torch.Tensor,
    *,
    replay_seed: int,
) -> BlockPDF | torch.Tensor:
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
    ``Selection``.
    """

    match domain:
        case PackedCompactCoefficientRowBlocks() as blocks:
            return BlockPDF(
                _fine_to_coarse_log_linear_coefficient_row_weights(
                    blocks.document_ids,
                    blocks.refinement_stages,
                    blocks.document_maximum_refinement_stages,
                    source_identities,
                    replay_seed=replay_seed,
                )
            )
        case PackedBasisRowLayout() as rows:
            return _fine_to_coarse_log_linear_coefficient_row_weights(
                rows.document_ids,
                rows.refinement_stages,
                rows.document_maximum_refinement_stages,
                source_identities,
                replay_seed=replay_seed,
            )
        case unsupported:
            raise TypeError(f"unsupported coefficient-row domain {unsupported!r}")


@triton.jit(
    do_not_specialize=[
        "edge_count",
        "field_row_stride",
        "field_column_stride",
    ]
)
def _epsilon_ztc_edge_log_priority_kernel(
    field_values,
    field_row_stride,
    field_column_stride,
    edge_documents,
    measure_document_offsets,
    measure_log_epsilon,
    measure_mass,
    edge_log_priority,
    edge_count,
    ATOM_BLOCK: tl.constexpr,
):
    """Integrate one document-local measure independently for every edge."""

    edge = tl.program_id(0)
    live = edge < edge_count
    document = tl.load(edge_documents + edge, mask=live, other=0)
    atom = tl.load(
        measure_document_offsets + document,
        mask=live,
        other=0,
    )
    atom_end = tl.load(
        measure_document_offsets + document + 1,
        mask=live,
        other=0,
    )
    field_row = field_values + edge * field_row_stride
    critical = tl.load(field_row, mask=live, other=0.0)
    precision = tl.load(
        field_row + field_column_stride,
        mask=live,
        other=1.0,
    )
    running_log_max = tl.full((1,), -float("inf"), tl.float64)
    running_scaled_mass = tl.full((1,), 0.0, tl.float64)
    while atom < atom_end:
        atoms = atom + tl.arange(0, ATOM_BLOCK)
        atom_live = live & (atoms < atom_end)
        log_epsilon = tl.load(
            measure_log_epsilon + atoms,
            mask=atom_live,
            other=0.0,
        )
        mass = tl.load(measure_mass + atoms, mask=atom_live, other=0.0)
        logits = precision * (critical - log_epsilon)
        log_sigmoid = (
            tl.minimum(logits, 0.0)
            - tl.log(1.0 + tl.exp(-tl.abs(logits)))
        )
        positive_mass = atom_live & (mass > 0.0)
        log_terms = tl.where(
            positive_mass,
            tl.log(mass) + log_sigmoid,
            -float("inf"),
        )
        block_log_max = tl.max(log_terms, axis=0)
        block_present = block_log_max > -float("inf")
        safe_block_log_max = tl.where(block_present, block_log_max, 0.0)
        block_scaled_mass = tl.sum(
            tl.where(
                positive_mass,
                tl.exp(log_terms - safe_block_log_max),
                0.0,
            ),
            axis=0,
        )
        running_present = running_scaled_mass > 0.0
        combined_present = running_present | block_present
        combined_log_max = tl.maximum(running_log_max, block_log_max)
        safe_combined_log_max = tl.where(combined_present, combined_log_max, 0.0)
        running_scaled_mass = (
            tl.where(
                running_present,
                running_scaled_mass
                * tl.exp(running_log_max - safe_combined_log_max),
                0.0,
            )
            + tl.where(
                block_present,
                block_scaled_mass
                * tl.exp(block_log_max - safe_combined_log_max),
                0.0,
            )
        )
        running_log_max = tl.where(
            combined_present,
            combined_log_max,
            -float("inf"),
        )
        atom += ATOM_BLOCK
    integrated = tl.where(
        running_scaled_mass > 0.0,
        running_log_max + tl.log(running_scaled_mass),
        -float("inf"),
    )
    tl.store(edge_log_priority + edge, integrated, mask=live)


def _epsilon_ztc_edge_log_priority(
    field_values: torch.Tensor,
    edge_documents: torch.Tensor,
    rate_measure: LogEpsilonMeasure,
) -> torch.Tensor:
    """Evaluate all present edges in parallel without materializing pairs."""

    edge_count = field_values.shape[0]
    edge_log_priority = field_values.new_empty((edge_count,))
    _epsilon_ztc_edge_log_priority_kernel[(max(edge_count, 1),)](
        field_values,
        field_values.stride(0),
        field_values.stride(1),
        edge_documents,
        rate_measure.document_offsets.to(
            dtype=torch.int64,
            device=field_values.device,
        ),
        rate_measure.log_epsilon.to(
            dtype=torch.float64,
            device=field_values.device,
        ),
        rate_measure.probability_mass.to(
            dtype=torch.float64,
            device=field_values.device,
        ),
        edge_log_priority,
        edge_count,
        ATOM_BLOCK=_EPSILON_ZTC_ATOM_BLOCK,
    )
    return edge_log_priority


def epsilon_row_pdf(
    domain: PackedBasisRowLayout | PackedEdgeRowSegments,
    edge_field: PackedBasisGraphField | torch.Tensor,
    rate_measure: LogEpsilonMeasure,
) -> torch.Tensor:
    """Integrate one epsilon-ZTC edge field into canonical row weights.

    ``edge_field.values`` has columns ``[log_critical_epsilon,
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
    The compact layout selector owns the one ancestor closure and exact
    node-cost reduction.

    Document offsets bind every independent edge program directly to its
    packed measure atoms. Fixed-capacity atom blocks perform an online
    log-sum-exp reduction, without document-, edge-, or atom-level Python
    control flow and without allocating an edge/atom Cartesian expansion.
    Field evaluation, segmented integration, scatter, and gather remain
    independent of source kind, support rank, arity, or refinement depth.
    """

    match domain, edge_field:
        case (
            PackedBasisRowLayout() as complete,
            PackedBasisGraphField() as field,
        ):
            index = field.index
            child_nodes = field.field_node_positions
            field_values = field.values.to(torch.float64)
            edge_root_spans = index.node_root_span_positions.index_select(
                0,
                child_nodes,
            )
            edge_documents = index.root_spans.document_ids.index_select(
                0,
                edge_root_spans,
            )
        case PackedEdgeRowSegments() as segments, torch.Tensor() as values:
            field_values = values.to(torch.float64)
            edge_documents = segments.edge_document_ids.to(
                dtype=torch.int64,
                device=field_values.device,
            )
        case unsupported:
            raise TypeError(
                "unsupported epsilon edge field and row domain "
                f"{unsupported!r}"
            )
    edge_log_priority = _epsilon_ztc_edge_log_priority(
        field_values,
        edge_documents,
        rate_measure,
    )

    document_count = rate_measure.document_offsets.shape[0] - 1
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
    match domain, edge_field:
        case (
            PackedBasisRowLayout() as complete,
            PackedBasisGraphField() as field,
        ):
            index = field.index
            node_priority = field_values.new_zeros(index.node_stages.shape[0])
            node_priority.index_copy_(
                0, field.field_node_positions, edge_priority
            )
            node_priority = torch.where(
                index.parent_positions < 0,
                torch.zeros_like(node_priority),
                node_priority,
            )
            return node_priority.index_select(
                0,
                complete.refinement_node_positions,
            )
        case PackedEdgeRowSegments() as segments, torch.Tensor():
            segment_populations = (
                segments.row_counts * segments.repeat_counts
            )
            segment_offsets = exclusive_prefix_offsets(segment_populations)
            segment_ids = packed_owner_ids(segment_offsets)
            positions = torch.arange(
                segment_ids.shape[0],
                dtype=torch.int64,
                device=field_values.device,
            )
            segment_local = positions - segment_offsets.index_select(
                0, segment_ids
            )
            widths = segments.row_counts.index_select(0, segment_ids)
            repeats = torch.div(
                segment_local,
                widths,
                rounding_mode="floor",
            )
            local = torch.remainder(segment_local, widths)
            segment_edges = segments.edge_positions.index_select(
                0, segment_ids
            )
            documents = segments.edge_document_ids.index_select(
                0, segment_edges
            )
            destinations = (
                segments.document_row_offsets.index_select(0, documents)
                + segments.row_origins.index_select(0, segment_ids)
                + repeats
                * segments.repeat_strides.index_select(0, segment_ids)
                + local
            )
            row_pdf = field_values.new_zeros(segments.row_count)
            row_pdf.index_copy_(
                0,
                destinations,
                edge_priority.index_select(0, segment_edges),
            )
            return row_pdf
        case unsupported:
            raise TypeError(
                "unsupported epsilon edge field and row domain "
                f"{unsupported!r}"
            )


def select_nodes(
    complete: CompleteTaskBasisDocumentLayout,
    retained_nodes: torch.Tensor,
) -> SelectedTaskBasisDocumentLayout:
    """Induce the selected relation from one already closed node mask."""

    selected = select_refinement_nodes_from_node_mask(
        complete.topology,
        retained_nodes,
    )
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


__all__ = [
    "BlockPDF",
    "EdgeDomain",
    "PackedCompactCoefficientRowBlocks",
    "RacePrefix",
    "LogEpsilonMeasure",
    "PackedEdgeRowSegments",
    "race_prefix",
    "log_epsilon_measure",
    "document_coefficient_row_budgets",
    "edge_measure",
    "epsilon_row_pdf",
    "explicit_edge_domain",
    "log_linear_row_pdf",
    "select_activation_rank_node_budget",
    "select_nodes",
]
