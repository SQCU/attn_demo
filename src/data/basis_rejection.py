"""One coefficient-row PDF and budget realization for every basis."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .basis_refinement_graph import log_epsilon_rate_curve
from .basis_rows import (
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
from .product_refinement import (
    _ragged_lexicographic_order,
    close_product_refinement_nodes,
    reindex_product_refinement,
)
from .ragged_search_triton import find_ragged_segment
from .source_sampling import (
    exclusive_prefix_offsets,
    mix_uint64,
    mix_uint64_tl,
    packed_owner_ids,
    right_closed_counter_uniforms,
    right_closed_counter_uniforms_tl,
    unsigned_remainder,
)
from .task_basis_types import Selection, UniformBudget, UniformPDF, budget_interval

_EPSILON_ZTC_ATOM_BLOCK = 256
_RAGGED_RACE_BLOCK = 256
_SWAP_BLOCK = 256


class PackedCompactCoefficientRowBlocks(NamedTuple):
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
    block_weights: torch.Tensor


class RacePrefix(NamedTuple):
    document_offsets: torch.Tensor
    document_ids: torch.Tensor
    complete_row_positions: torch.Tensor
    race_ranks: torch.Tensor


class PackedEdgeRowSegments(NamedTuple):
    row_count: int
    document_row_offsets: torch.Tensor
    edge_document_ids: torch.Tensor
    edge_positions: torch.Tensor
    row_origins: torch.Tensor
    row_counts: torch.Tensor
    repeat_counts: torch.Tensor
    repeat_strides: torch.Tensor


class EdgeDomain(NamedTuple):
    topology: PackedBasisRefinementTopology
    geometry: TaskBasisGeometryLayout
    row_segments: PackedEdgeRowSegments
    runtime_scalar_counts: torch.Tensor
    address_column_counts: torch.Tensor


class LogEpsilonMeasure(NamedTuple):
    document_offsets: torch.Tensor
    log_epsilon: torch.Tensor
    probability_mass: torch.Tensor


def explicit_edge_domain(layout: CompleteTaskBasisDocumentLayout) -> EdgeDomain:
    """Project one complete occupied topology into canonical row segments."""
    prepared, index = layout.prepared, layout.topology.index
    child_nodes = index.child_positions
    edge_row_counts = index.node_coefficient_offsets.index_select(0, child_nodes + 1) - index.node_coefficient_offsets.index_select(0, child_nodes)
    edge_pos = torch.arange(child_nodes.shape[0], dtype=torch.int64, device=child_nodes.device)
    seg_edges = edge_pos.repeat_interleave(edge_row_counts)
    seg_offs = exclusive_prefix_offsets(edge_row_counts)
    seg_pos = torch.arange(seg_edges.shape[0], dtype=torch.int64, device=child_nodes.device)
    serialized = index.node_coefficient_offsets.index_select(0, child_nodes.index_select(0, seg_edges)) + seg_pos - seg_offs.index_select(0, seg_edges)
    src_rows = prepared.serialized_input_row_positions.index_select(0, serialized)
    edge_docs = index.root_spans.document_ids.index_select(0, index.node_root_span_positions.index_select(0, child_nodes))
    starts = torch.ones(src_rows.shape[0], dtype=torch.bool, device=src_rows.device)
    starts[1:] = seg_edges[1:].ne(seg_edges[:-1]) | src_rows[1:].ne(src_rows[:-1] + 1)
    bounds = torch.cat((starts, starts.new_ones(1))).nonzero().flatten()
    run_starts, run_counts = bounds[:-1], bounds[1:] - bounds[:-1]
    run_edges = seg_edges.index_select(0, run_starts)
    run_origins = src_rows.index_select(0, run_starts) - prepared.rows.document_offsets.index_select(0, edge_docs.index_select(0, run_edges))
    return EdgeDomain(
        layout.topology, prepared.geometry,
        PackedEdgeRowSegments(prepared.rows.addresses.shape[0], prepared.rows.document_offsets,
                              edge_docs, run_edges, run_origins, run_counts,
                              run_counts.new_ones(run_counts.shape[0]), run_counts),
        prepared.runtime_scalar_counts, prepared.address_column_counts,
    )


def log_epsilon_measure(
    topology: PackedBasisRefinementTopology,
    critical_epsilon: PackedBasisCriticalEpsilonField,
    configured_budget: int | UniformBudget,
) -> LogEpsilonMeasure:
    """Push one configured scalar-budget law through the intrinsic rate curve."""
    minimum, maximum, budget_card = budget_interval(configured_budget)
    curve = log_epsilon_rate_curve(topology, critical_epsilon)
    dev = curve.document_offsets.device
    doc_count, n_lvl = curve.document_offsets.shape[0] - 1, curve.log_epsilon.shape[0]
    lvl_counts = curve.document_offsets.diff()
    lvl_docs = packed_owner_ids(curve.document_offsets, row_count=n_lvl)
    lvl_pos = torch.arange(n_lvl, dtype=torch.int64, device=dev)
    last_lvl = lvl_pos + 1 == curve.document_offsets.index_select(0, lvl_docs + 1)
    safe_ach = torch.cat((curve.achieved_coefficient_rows, curve.achieved_coefficient_rows.new_zeros(1)))
    next_ach = safe_ach.index_select(0, (lvl_pos + 1).clamp_max(n_lvl))
    min_t, max_t = curve.document_offsets.new_tensor(minimum), curve.document_offsets.new_tensor(maximum)
    lvl_lo = torch.maximum(curve.achieved_coefficient_rows, min_t)
    lvl_hi = torch.where(last_lvl, max_t.expand_as(lvl_pos), torch.minimum(max_t, next_ach - 1))
    lvl_budgets = (lvl_hi - lvl_lo + 1).clamp_min(0)
    has_lvl = lvl_counts > 0
    first_pos = torch.where(has_lvl, curve.document_offsets[:-1], curve.document_offsets.new_full((doc_count,), n_lvl))
    upper_budgets = torch.where(has_lvl, (torch.minimum(max_t, safe_ach.index_select(0, first_pos) - 1) - min_t + 1).clamp_min(0),
                                curve.document_offsets.new_full((doc_count,), budget_card))
    up_pres, lvl_pres = upper_budgets > 0, lvl_budgets > 0
    m_counts = up_pres.to(torch.int64).index_add_(0, lvl_docs, lvl_pres.to(torch.int64))
    m_offs = exclusive_prefix_offsets(m_counts)
    cap = doc_count + n_lvl
    out_log_eps, out_cnt = curve.log_epsilon.new_empty((cap,)), curve.document_offsets.new_empty((cap,))
    lvl_pref = exclusive_prefix_offsets(lvl_pres.to(torch.int64))
    lvl_local = lvl_pref[:-1] - lvl_pref.index_select(0, curve.document_offsets[:-1]).index_select(0, lvl_docs)
    lvl_dst = m_offs.index_select(0, lvl_docs) + up_pres.to(torch.int64).index_select(0, lvl_docs) + lvl_local
    cand_pres = torch.cat((up_pres, lvl_pres))
    cand_dst = torch.where(cand_pres, torch.cat((m_offs[:-1], lvl_dst)), m_offs[-1] + exclusive_prefix_offsets((~cand_pres).to(torch.int64))[:-1])
    out_log_eps.index_copy_(0, cand_dst, torch.cat((curve.upper_log_epsilon, curve.log_epsilon)))
    out_cnt.index_copy_(0, cand_dst, torch.cat((upper_budgets, lvl_budgets)))
    return LogEpsilonMeasure(m_offs, out_log_eps, out_cnt.to(torch.float64) / float(budget_card))


def edge_measure(domain: EdgeDomain, predicted_field: torch.Tensor, configured_budget: int | UniformBudget) -> LogEpsilonMeasure:
    """Push the independent budget law through one predicted edge field."""
    index = domain.topology.index
    critical = predicted_field.new_full((index.node_stages.shape[0],), torch.inf, dtype=torch.float64)
    critical.index_copy_(0, index.child_positions, predicted_field[:, 0].to(torch.float64))
    return log_epsilon_measure(domain.topology, PackedBasisCriticalEpsilonField(critical), configured_budget)


def document_coefficient_row_budgets(
    source_identities: torch.Tensor, configured_budget: int | UniformBudget,
    *, replay_seed: int, device: torch.device | str,
) -> torch.Tensor:
    """Realize one configured scalar budget for each document identity."""
    identities = torch.as_tensor(source_identities, dtype=torch.int64, device=device)
    minimum, maximum, card = budget_interval(configured_budget)
    if minimum == maximum:
        return torch.full_like(identities, minimum)
    mixed = mix_uint64(mix_uint64(identities) ^ identities.new_tensor(replay_seed) ^ identities.new_tensor(0x425544474554))
    return minimum + unsigned_remainder(mixed, torch.full_like(identities, card))


def _compact_dyadic_permutation(positions: torch.Tensor, counts: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    masks = counts - 1
    shifts = torch.clamp(torch.round(torch.log2(counts.to(torch.float64))).to(torch.int64) // 2, min=1)
    add_0 = mix_uint64(keys ^ keys.new_tensor(0x5052505F41444430))
    mul = mix_uint64(keys ^ keys.new_tensor(0x5052505F4D554C54)) | 1
    add_1 = mix_uint64(keys ^ keys.new_tensor(0x5052505F41444431))
    v = torch.bitwise_and(positions + add_0, masks)
    v = torch.bitwise_and(v ^ (v >> shifts), masks)
    v = torch.bitwise_and(v * mul, masks)
    v = torch.bitwise_and(v ^ (v >> shifts), masks)
    v = torch.bitwise_and(v + add_1, masks)
    return torch.bitwise_and(v ^ (v >> shifts), masks)


def _compact_product_permutation(positions, seg_widths, repeat_counts, keys) -> tuple[torch.Tensor, torch.Tensor]:
    rep_pos = torch.div(positions, seg_widths, rounding_mode="floor")
    seg_pos = torch.remainder(positions, seg_widths)
    p_seg = _compact_dyadic_permutation(seg_pos, seg_widths, mix_uint64(keys ^ keys.new_tensor(0x50524F445F534547)))
    rep_trans = unsigned_remainder(mix_uint64(keys ^ mix_uint64(p_seg) ^ keys.new_tensor(0x50524F445F524550)), repeat_counts)
    p_rep = torch.remainder(rep_pos - (repeat_counts - rep_trans), repeat_counts)
    p_seg = _compact_dyadic_permutation(p_seg, seg_widths, mix_uint64(keys ^ mix_uint64(p_rep) ^ keys.new_tensor(0x50524F445F534852)))
    return p_rep, p_seg


@triton.jit(do_not_specialize=["position_count", "stride"])
def _ragged_prefix_scan_step_kernel(source, local_positions, destination, position_count, stride, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = pos < position_count
    local = tl.load(local_positions + pos, mask=live, other=0)
    val = tl.load(source + pos, mask=live, other=0.0)
    prev = tl.load(source + pos - stride, mask=live & (local >= stride), other=0.0)
    tl.store(destination + pos, val + prev, mask=live)


def _ragged_prefix_sum(values: torch.Tensor, local_positions: torch.Tensor) -> torch.Tensor:
    n = values.shape[0]
    if n == 0:
        return values
    src, dst, stride = values, torch.empty_like(values), 1
    while stride < n:
        _ragged_prefix_scan_step_kernel[(triton.cdiv(n, _RAGGED_RACE_BLOCK),)](src, local_positions, dst, n, stride, BLOCK=_RAGGED_RACE_BLOCK)
        src, dst, stride = dst, src, stride << 1
    return src


@triton.jit(do_not_specialize=["position_count", "document_count"])
def _uniform_race_prefix_kernel(
    document_offsets, cardinalities, document_keys, output_documents, output_ranks, output,
    position_count, document_count, BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offsets < position_count
    document = find_ragged_segment(document_offsets, document_count, offsets, live)
    rank = offsets - tl.load(document_offsets + document, live, other=0)
    values = rank.to(tl.uint64)
    tl.store(output_documents + offsets, document, live)
    tl.store(output_ranks + offsets, rank, live)
    card = tl.load(cardinalities + document, live, other=1).to(tl.uint64)
    doc_key = tl.load(document_keys + document, live, other=0).to(tl.uint64)
    round_salt = tl.full(values.shape, 0x535741500000, tl.uint64)
    pair_salt = tl.full(values.shape, 0x5041495253574150, tl.uint64)
    for round_ordinal in tl.static_range(0, 16):
        rk = mix_uint64_tl(doc_key ^ (round_salt + round_ordinal))
        pivot = rk % card
        partner = tl.where(pivot >= values, pivot - values, card - (values - pivot))
        swap = (mix_uint64_tl(rk ^ mix_uint64_tl(tl.minimum(values, partner)) ^ pair_salt) & 1) != 0
        values = tl.where(swap & (values != partner), partner, values)
    shift = mix_uint64_tl(doc_key ^ tl.full(values.shape, 0x53484946545F5052, tl.uint64)) % card
    wrap = card - shift
    tl.store(output + offsets, tl.where(values >= wrap, values - wrap, values + shift), mask=live)


def _race_counts(populations: torch.Tensor, budgets: torch.Tensor, floors: torch.Tensor) -> torch.Tensor:
    bounded = torch.minimum(populations, torch.maximum(budgets, floors))
    return bounded + bounded.lt(populations).to(torch.int64)


def _uniform_race_prefix(doc_row_counts, source_identities, budgets, floors, *, replay_seed: int) -> RacePrefix:
    dev = doc_row_counts.device
    ids, bud, flr = (x.to(dtype=torch.int64, device=dev) for x in (source_identities, budgets, floors))
    prefix_offsets = exclusive_prefix_offsets(_race_counts(doc_row_counts, bud, flr))
    count = int(prefix_offsets[-1].item())
    p_docs, ranks, positions = (torch.empty(count, dtype=torch.int64, device=dev) for _ in range(3))
    keys = mix_uint64(mix_uint64(ids) ^ replay_seed ^ 0x554E49464F524D)
    if count:
        _uniform_race_prefix_kernel[(triton.cdiv(count, _SWAP_BLOCK),)](
            prefix_offsets, doc_row_counts, keys, p_docs, ranks, positions, count, doc_row_counts.shape[0], BLOCK=_SWAP_BLOCK,
        )
    return RacePrefix(prefix_offsets, p_docs, positions, ranks)


def _block_race_prefix(blocks: PackedCompactCoefficientRowBlocks, pdf: BlockPDF, source_identities, budgets, floors, *, replay_seed: int) -> RacePrefix:
    weights = pdf.block_weights
    block_pop = blocks.row_counts * blocks.repeat_counts
    bounded = torch.minimum(block_pop, torch.maximum(budgets, floors).index_select(0, blocks.document_ids))
    slot_counts = torch.where(weights.gt(0), bounded + bounded.lt(block_pop).to(torch.int64), torch.zeros_like(blocks.row_counts))
    slot_offs = exclusive_prefix_offsets(slot_counts)
    slot_blocks = packed_owner_ids(slot_offs)
    local_ranks = torch.arange(slot_blocks.shape[0], dtype=torch.int64, device=blocks.row_counts.device) - slot_offs.index_select(0, slot_blocks)
    docs, counts = blocks.document_ids.index_select(0, slot_blocks), block_pop.index_select(0, slot_blocks)
    origins = blocks.complete_row_origins.index_select(0, slot_blocks)
    block_keys = mix_uint64(mix_uint64(source_identities.index_select(0, docs)) ^ mix_uint64(origins) ^ origins.new_tensor(replay_seed))
    gap_u = right_closed_counter_uniforms(0, replay_seed, 0x474150, mix_uint64(block_keys ^ local_ranks ^ local_ranks.new_tensor(0x4741505F5354524D)))
    gaps = -torch.log(gap_u.clamp_min(torch.finfo(torch.float64).tiny)) / ((counts - local_ranks).to(torch.float64) * weights.index_select(0, slot_blocks))
    arrivals = _ragged_prefix_sum(gaps, local_ranks)
    p_rep, p_seg = _compact_product_permutation(
        local_ranks, blocks.row_counts.index_select(0, slot_blocks), blocks.repeat_counts.index_select(0, slot_blocks),
        mix_uint64(block_keys ^ block_keys.new_tensor(0x5052505F5354524D)),
    )
    complete_pos = origins + p_rep * blocks.repeat_strides.index_select(0, slot_blocks) + p_seg
    cand_doc_offs = slot_offs.index_select(0, blocks.document_offsets)
    order = _ragged_lexicographic_order(arrivals, complete_pos, docs, cand_doc_offs)
    pos_rows = torch.zeros_like(blocks.document_row_counts).index_add_(0, blocks.document_ids, torch.where(weights.gt(0), block_pop, torch.zeros_like(blocks.row_counts)))
    p_offs = exclusive_prefix_offsets(_race_counts(pos_rows, budgets, floors))
    p_docs = packed_owner_ids(p_offs)
    ranks = torch.arange(p_docs.shape[0], dtype=torch.int64, device=p_docs.device) - p_offs.index_select(0, p_docs)
    retained = order.index_select(0, cand_doc_offs.index_select(0, p_docs) + ranks)
    return RacePrefix(p_offs, p_docs, complete_pos.index_select(0, retained), ranks)


@triton.jit
def _dense_arrival_keys_kernel(pdf, offsets, identities, arrivals, positive_counts, count, documents, seed, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = row < count
    document = find_ragged_segment(offsets, documents, row, live)
    local = row - tl.load(offsets + document, live, other=0)
    counter = mix_uint64_tl(tl.load(identities + document, live, other=0).to(tl.uint64)) ^ local.to(tl.uint64)
    zero = tl.full((BLOCK,), 0, tl.uint64)
    uniforms = right_closed_counter_uniforms_tl(zero, seed, zero, counter)
    weight = tl.load(pdf + row, live, other=0).to(tl.float64)
    tl.store(arrivals + row, tl.where(weight > 0, libdevice.log(-libdevice.log(uniforms)) - libdevice.log(weight), float("inf")), live)
    tl.atomic_add(positive_counts + document, tl.full((BLOCK,), 1, tl.int64), live & (weight > 0), sem="relaxed")


@triton.jit
def _arrival_unsigned_key_tl(arrival):
    bits = arrival.to(tl.uint64, bitcast=True)
    return tl.where((bits >> 63) != 0, ~bits, bits ^ (1 << 63))


@triton.jit
def _dense_radix_histogram_kernel(arrivals, pdf, offsets, prefixes, prefix_counts, histogram, count, documents, SHIFT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = row < count
    document = find_ragged_segment(offsets, documents, row, live)
    key = _arrival_unsigned_key_tl(tl.load(arrivals + row, live, other=0))
    prefix = tl.load(prefixes + document, live, other=0)
    active = live & (tl.load(pdf + row, live, other=0) > 0) & (tl.load(prefix_counts + document, live, other=0) > 0)
    if SHIFT < 56:
        active = active & ((key >> (SHIFT + 8)) == (prefix >> (SHIFT + 8)))
    tl.atomic_add(histogram + document * 256 + ((key >> SHIFT) & 255), tl.full((BLOCK,), 1, tl.int64), active, sem="relaxed")


@triton.jit
def _dense_radix_digit_kernel(histogram, prefixes, ranks, SHIFT: tl.constexpr):
    document = tl.program_id(0)
    digit = tl.arange(0, 256)
    counts = tl.load(histogram + document * 256 + digit)
    rank = tl.load(ranks + document)
    selected = tl.minimum(tl.sum((rank >= tl.cumsum(counts, 0)).to(tl.int32), 0), 255)
    tl.store(prefixes + document, tl.load(prefixes + document) | (selected.to(tl.uint64) << SHIFT))
    tl.store(ranks + document, rank - tl.sum(tl.where(digit < selected, counts, 0), 0))


@triton.jit
def _publish_dense_prefix_kernel(arrivals, pdf, offsets, prefixes, ranks, output_offsets, positions, BLOCK: tl.constexpr):
    document = tl.program_id(0)
    begin, limit = tl.load(offsets + document), tl.load(offsets + document + 1)
    out_begin, out_limit = tl.load(output_offsets + document), tl.load(output_offsets + document + 1)
    threshold, ties_needed = tl.load(prefixes + document), tl.load(ranks + document) + 1
    ties_seen = tl.full((), 0, tl.int64)
    retained = tl.full((), 0, tl.int64)
    cursor = begin
    while (cursor < limit) & (out_begin < out_limit):
        row = cursor + tl.arange(0, BLOCK).to(tl.int64)
        live = row < limit
        key = _arrival_unsigned_key_tl(tl.load(arrivals + row, live, other=0))
        positive = live & (tl.load(pdf + row, live, other=0) > 0)
        equal = positive & (key == threshold)
        keep = positive & ((key < threshold) | (equal & (tl.cumsum(equal.to(tl.int64), 0) + ties_seen <= ties_needed)))
        tl.store(positions + out_begin + retained + tl.cumsum(keep.to(tl.int64), 0) - 1, row, keep)
        ties_seen += tl.sum(equal.to(tl.int64), 0)
        retained += tl.sum(keep.to(tl.int64), 0)
        cursor += BLOCK


def _dense_race_prefix(doc_row_offs, pdf, source_identities, budgets, floors, *, replay_seed: int) -> RacePrefix:
    dev = doc_row_offs.device
    pdf = pdf.to(device=dev)
    ids, bud, flr = (x.to(device=dev, dtype=torch.int64) for x in (source_identities, budgets, floors))
    docs, count = doc_row_offs.shape[0] - 1, pdf.shape[0]
    arrivals = torch.empty(count, dtype=torch.float64, device=dev)
    pos_counts = torch.zeros(docs, dtype=torch.int64, device=dev)
    if count:
        _dense_arrival_keys_kernel[(triton.cdiv(count, 256),)](pdf, doc_row_offs, ids, arrivals, pos_counts, count, docs, replay_seed, BLOCK=256)
    p_counts = _race_counts(pos_counts, bud, flr)
    p_offs = exclusive_prefix_offsets(p_counts)
    p_docs = packed_owner_ids(p_offs)
    positions = torch.empty_like(p_docs)
    if positions.numel():
        prefixes, ranks = torch.zeros(docs, dtype=torch.uint64, device=dev), (p_counts - 1).clamp_min(0)
        hist = torch.empty((docs, 256), dtype=torch.int64, device=dev)
        for shift in range(56, -1, -8):
            hist.zero_()
            _dense_radix_histogram_kernel[(triton.cdiv(count, 256),)](arrivals, pdf, doc_row_offs, prefixes, p_counts, hist, count, docs, SHIFT=shift, BLOCK=256)
            _dense_radix_digit_kernel[(docs,)](hist, prefixes, ranks, SHIFT=shift)
        _publish_dense_prefix_kernel[(docs,)](arrivals, pdf, doc_row_offs, prefixes, ranks, p_offs, positions, BLOCK=256)
    local_pos = positions - doc_row_offs.index_select(0, p_docs)
    order = _ragged_lexicographic_order(arrivals.index_select(0, positions), local_pos, p_docs, p_offs)
    return RacePrefix(p_offs, p_docs, local_pos.index_select(0, order), torch.arange(positions.shape[0], dtype=torch.int64, device=dev) - p_offs.index_select(0, p_docs))


def race_prefix(
    domain: PackedCompactCoefficientRowBlocks | PackedBasisRowLayout,
    selection: Selection[UniformPDF | BlockPDF | torch.Tensor, torch.Tensor],
    source_identities: torch.Tensor, mandatory_row_counts: torch.Tensor, *, replay_seed: int,
) -> RacePrefix:
    """Realize one bounded PDF race in canonical complete-row identity."""
    match domain, selection:
        case PackedCompactCoefficientRowBlocks() as b, Selection(UniformPDF(), bud):
            return _uniform_race_prefix(b.document_row_counts, source_identities, bud, mandatory_row_counts, replay_seed=replay_seed)
        case PackedBasisRowLayout() as r, Selection(UniformPDF(), bud):
            return _uniform_race_prefix(r.document_offsets.diff(), source_identities, bud, mandatory_row_counts, replay_seed=replay_seed)
        case PackedCompactCoefficientRowBlocks() as b, Selection(BlockPDF() as pdf, bud):
            return _block_race_prefix(b, pdf, source_identities, bud, mandatory_row_counts, replay_seed=replay_seed)
        case PackedCompactCoefficientRowBlocks() as b, Selection(torch.Tensor() as pdf, bud):
            return _dense_race_prefix(exclusive_prefix_offsets(b.document_row_counts), pdf, source_identities, bud, mandatory_row_counts, replay_seed=replay_seed)
        case PackedBasisRowLayout() as r, Selection(torch.Tensor() as pdf, bud):
            return _dense_race_prefix(r.document_offsets, pdf, source_identities, bud, mandatory_row_counts, replay_seed=replay_seed)
        case unsupported:
            raise TypeError(f"unsupported coefficient-row race domain and PDF {unsupported!r}")


@triton.jit
def _segment_cost_sum_tl(left_owner, left_cost, right_owner, right_cost):
    return right_owner, tl.where(left_owner == right_owner, left_cost + right_cost, right_cost)


@triton.jit
def _activation_costs_kernel(offsets, documents, ranks, costs, floor, floor_costs, activation_costs, count, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = row < count
    doc = tl.load(documents + row, live, other=0)
    rank = tl.load(ranks + row, live, other=0)
    cost = tl.load(costs + row, live, other=0).to(tl.int64)
    mandatory = tl.load(floor + row, live, other=0).to(tl.int1)
    begin, limit = tl.load(offsets + doc, live, other=0), tl.load(offsets + doc + 1, live, other=0)
    _, floor_sum = tl.associative_scan((doc, tl.where(live & mandatory, cost, 0)), 0, _segment_cost_sum_tl)
    next_doc = tl.load(documents + row + 1, row + 1 < count, other=-1)
    terminal = live & ((doc != next_doc) | (tl.arange(0, BLOCK) == BLOCK - 1))
    tl.atomic_add(floor_costs + doc, floor_sum, terminal & (floor_sum != 0), sem="relaxed")
    tl.atomic_add(activation_costs + begin + rank, cost, live & ~mandatory & (rank < limit - begin), sem="relaxed")


@triton.jit
def _accepted_activation_prefix_kernel(offsets, cumulative, floor_costs, budgets, lengths, documents, BLOCK: tl.constexpr):
    doc = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = doc < documents
    begin, limit = tl.load(offsets + doc, live, other=0), tl.load(offsets + doc + 1, live, other=0)
    origin = tl.load(cumulative + begin, live, other=0)
    allowance = tl.maximum(tl.load(budgets + doc, live, other=0) - tl.load(floor_costs + doc, live, other=0), 0)
    low, high = begin, limit
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), 0) > 0:
        mid = (low + high) // 2
        ok = tl.load(cumulative + mid + 1, searching, other=0) - origin <= allowance
        low = tl.where(searching & ok, mid + 1, low)
        high = tl.where(searching & ~ok, mid, high)
        searching = live & (low < high)
    tl.store(lengths + doc, low - begin, live)


@triton.jit
def _retained_activation_nodes_kernel(documents, ranks, floor, lengths, retained, count, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = row < count
    doc = tl.load(documents + row, live, other=0)
    tl.store(retained + row, tl.load(floor + row, live, other=0).to(tl.int1) | (tl.load(ranks + row, live, other=0) < tl.load(lengths + doc, live, other=0)), live)


def select_activation_rank_node_budget(
    doc_race_offsets: torch.Tensor, race_slot_count: int, node_doc_ids: torch.Tensor,
    node_activation_ranks: torch.Tensor, node_costs: torch.Tensor,
    min_retained_nodes: torch.Tensor, doc_budgets: torch.Tensor,
) -> torch.Tensor:
    """Apply one scalar budget cut to document-local node activations."""
    dev, doc_count, count = doc_race_offsets.device, doc_race_offsets.shape[0] - 1, node_doc_ids.shape[0]
    floor_costs = torch.zeros(doc_count, dtype=torch.int64, device=dev)
    act_costs = torch.zeros(race_slot_count, dtype=torch.int64, device=dev)
    if count:
        _activation_costs_kernel[(triton.cdiv(count, 256),)](doc_race_offsets, node_doc_ids, node_activation_ranks, node_costs, min_retained_nodes, floor_costs, act_costs, count, BLOCK=256)
    lengths = torch.empty_like(floor_costs)
    if doc_count:
        _accepted_activation_prefix_kernel[(triton.cdiv(doc_count, 128),)](doc_race_offsets, exclusive_prefix_offsets(act_costs), floor_costs, doc_budgets, lengths, doc_count, BLOCK=128)
    retained = torch.empty(count, dtype=torch.bool, device=dev)
    if count:
        _retained_activation_nodes_kernel[(triton.cdiv(count, 256),)](node_doc_ids, node_activation_ranks, min_retained_nodes, lengths, retained, count, BLOCK=256)
    return retained


def _log_linear_weights(doc_ids, stages, max_stages, source_identities, *, replay_seed: int) -> torch.Tensor:
    ids = source_identities.to(dtype=torch.int64, device=doc_ids.device)
    max_s = max_stages.to(dtype=torch.int64, device=doc_ids.device)
    if tuple(ids.shape) != (max_s.shape[0],):
        raise ValueError(f"log-linear coefficient-row PDF requires shape ({max_s.shape[0]},), got {tuple(ids.shape)!r}")
    endpoints = right_closed_counter_uniforms(0, replay_seed, 0x4C4F474C494E, ids)
    aligned_max = max_s.index_select(0, doc_ids)
    frac = torch.where(aligned_max.gt(0), stages.to(torch.float64) / aligned_max.to(torch.float64).clamp_min(1), torch.zeros_like(stages, dtype=torch.float64))
    return torch.exp(frac * torch.log(endpoints).index_select(0, doc_ids))


def log_linear_row_pdf(domain: PackedCompactCoefficientRowBlocks | PackedBasisRowLayout, source_identities: torch.Tensor, *, replay_seed: int) -> BlockPDF | torch.Tensor:
    """Return the value-free exponential survival prior over graph stages."""
    match domain:
        case PackedCompactCoefficientRowBlocks() as b:
            return BlockPDF(_log_linear_weights(b.document_ids, b.refinement_stages, b.document_maximum_refinement_stages, source_identities, replay_seed=replay_seed))
        case PackedBasisRowLayout() as r:
            return _log_linear_weights(r.document_ids, r.refinement_stages, r.document_maximum_refinement_stages, source_identities, replay_seed=replay_seed)
        case unsupported:
            raise TypeError(f"unsupported coefficient-row domain {unsupported!r}")


@triton.jit(do_not_specialize=["edge_count", "field_row_stride", "field_column_stride"])
def _epsilon_ztc_edge_log_priority_kernel(
    field_values, field_row_stride, field_column_stride, edge_documents,
    measure_document_offsets, measure_log_epsilon, measure_mass, edge_log_priority,
    edge_count, ATOM_BLOCK: tl.constexpr,
):
    edge = tl.program_id(0)
    live = edge < edge_count
    doc = tl.load(edge_documents + edge, mask=live, other=0)
    atom = tl.load(measure_document_offsets + doc, mask=live, other=0)
    atom_end = tl.load(measure_document_offsets + doc + 1, mask=live, other=0)
    row = field_values + edge * field_row_stride
    critical, precision = tl.load(row, mask=live, other=0.0), tl.load(row + field_column_stride, mask=live, other=1.0)
    run_max, run_mass = tl.full((), -float("inf"), tl.float64), tl.full((), 0.0, tl.float64)
    while atom < atom_end:
        atoms = atom + tl.arange(0, ATOM_BLOCK)
        a_live = live & (atoms < atom_end)
        mass = tl.load(measure_mass + atoms, mask=a_live, other=0.0)
        logits = precision * (critical - tl.load(measure_log_epsilon + atoms, mask=a_live, other=0.0))
        log_sig = tl.minimum(logits, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(logits)))
        pos = a_live & (mass > 0.0)
        terms = tl.where(pos, tl.log(mass) + log_sig, -float("inf"))
        blk_max = tl.max(terms, axis=0)
        blk_ok = blk_max > -float("inf")
        safe_bm = tl.where(blk_ok, blk_max, 0.0)
        blk_mass = tl.sum(tl.where(pos, tl.exp(terms - safe_bm), 0.0), axis=0)
        run_ok = run_mass > 0.0
        comb_ok = run_ok | blk_ok
        comb_max = tl.maximum(run_max, blk_max)
        safe_cm = tl.where(comb_ok, comb_max, 0.0)
        run_mass = tl.where(run_ok, run_mass * tl.exp(run_max - safe_cm), 0.0) + tl.where(blk_ok, blk_mass * tl.exp(blk_max - safe_cm), 0.0)
        run_max = tl.where(comb_ok, comb_max, -float("inf"))
        atom += ATOM_BLOCK
    tl.store(edge_log_priority + edge, tl.where(run_mass > 0.0, run_max + tl.log(run_mass), -float("inf")), mask=live)


def epsilon_row_pdf(segments: PackedEdgeRowSegments, edge_field: torch.Tensor, rate_measure: LogEpsilonMeasure) -> torch.Tensor:
    """Integrate one epsilon-ZTC edge field into canonical row weights."""
    fv = edge_field.to(torch.float64)
    edge_docs = segments.edge_document_ids.to(dtype=torch.int64, device=fv.device)
    edge_log_p = fv.new_empty((fv.shape[0],))
    _epsilon_ztc_edge_log_priority_kernel[(max(fv.shape[0], 1),)](
        fv, fv.stride(0), fv.stride(1), edge_docs,
        rate_measure.document_offsets.to(dtype=torch.int64, device=fv.device),
        rate_measure.log_epsilon.to(dtype=torch.float64, device=fv.device),
        rate_measure.probability_mass.to(dtype=torch.float64, device=fv.device),
        edge_log_p, fv.shape[0], ATOM_BLOCK=_EPSILON_ZTC_ATOM_BLOCK,
    )
    doc_scale = fv.new_full((rate_measure.document_offsets.shape[0] - 1,), -torch.inf).scatter_reduce_(0, edge_docs, edge_log_p, reduce="amax", include_self=True)
    edge_p = torch.where(torch.isfinite(edge_log_p), torch.exp(edge_log_p - doc_scale.index_select(0, edge_docs)), torch.zeros_like(edge_log_p))
    seg_offs = exclusive_prefix_offsets(segments.row_counts * segments.repeat_counts)
    seg_ids = packed_owner_ids(seg_offs)
    seg_local = torch.arange(seg_ids.shape[0], dtype=torch.int64, device=fv.device) - seg_offs.index_select(0, seg_ids)
    widths = segments.row_counts.index_select(0, seg_ids)
    reps, local = torch.div(seg_local, widths, rounding_mode="floor"), torch.remainder(seg_local, widths)
    seg_edges = segments.edge_positions.index_select(0, seg_ids)
    docs = segments.edge_document_ids.index_select(0, seg_edges)
    dst = segments.document_row_offsets.index_select(0, docs) + segments.row_origins.index_select(0, seg_ids) + reps * segments.repeat_strides.index_select(0, seg_ids) + local
    row_pdf = fv.new_zeros(segments.row_count)
    row_pdf.index_copy_(0, dst, edge_p.index_select(0, seg_edges))
    return row_pdf


def select_nodes(complete: CompleteTaskBasisDocumentLayout, causal_node_positions: torch.Tensor) -> SelectedTaskBasisDocumentLayout:
    """Close requested nodes and induce their causally ordered relation."""
    closed = close_product_refinement_nodes(complete.topology.index, causal_node_positions)
    topology = complete.topology._replace(
        index=reindex_product_refinement(complete.topology.index, closed),
        node_mandatory=complete.topology.node_mandatory.index_select(0, closed),
    )
    coeff_pos = complete.prepared.input_serialized_row_positions.index_select(0, topology.index.coefficient_row_positions)
    nodes = topology.index.coefficient_node_positions
    layout = select_basis_row_layout_positions(complete.prepared.rows, coeff_pos)._replace(
        root_span_positions=topology.index.node_root_span_positions.index_select(0, nodes),
        refinement_stages=topology.index.node_stages.index_select(0, nodes),
        refinement_node_positions=nodes,
    )
    return SelectedTaskBasisDocumentLayout(coeff_pos, layout, topology)


__all__ = [
    "BlockPDF", "EdgeDomain", "LogEpsilonMeasure", "PackedCompactCoefficientRowBlocks",
    "PackedEdgeRowSegments", "RacePrefix", "document_coefficient_row_budgets", "edge_measure",
    "epsilon_row_pdf", "explicit_edge_domain", "log_epsilon_measure", "log_linear_row_pdf",
    "race_prefix", "select_activation_rank_node_budget", "select_nodes",
]
