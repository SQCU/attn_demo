"""Causal epsilon-ZTC reduction over one occupied product-refinement forest.

The source supplies explicit root spans, product paths, present CSR edges, and
coefficient alignment. This module constructs one target per present edge and
realizes an ancestor-closed retained node/coefficient relation. Selection
consumes the already-analyzed complete coefficient relation; rejected rows do
not enter the selected transfer, embedding, sequence allocation, or attention
relation.

There are no modality cases, scalar path codes, fixed arities, successor
bitmasks, or independent sparsification orderings.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_rows import (
    PackedBasisGraphField,
    PackedBasisCriticalEpsilonField,
    PackedBasisRefinementTopology,
    live_row_energy,
)
from .product_refinement import (
    refinement_subtree_maximum,
    ProductRefinementIndex,
)
from .finite_schedule import exclusive_prefix_offsets, run_group_ids
from .source_sampling import packed_owner_ids


class PackedRefinementLogEpsilonRateCoordinates(NamedTuple):
    """One aligned rate-observation slot per source document.

    ``observed`` selects documents with a finite coefficient-bearing
    transition. ``achieved_coefficient_rows`` records the indivisible-node
    floor-side rate represented by each selected log-epsilon coordinate.
    """

    observed: torch.Tensor
    sampled_log_epsilon: torch.Tensor
    achieved_coefficient_rows: torch.Tensor


class LogEpsilonRateCurve(NamedTuple):
    """The exact ragged intrinsic budget-to-log-epsilon step function.

    ``document_offsets`` partitions the two level-aligned tensors.  For one
    document, ``achieved_coefficient_rows[j]`` is the inclusive first integer
    budget mapped to ``log_epsilon[j]``.  Budgets below the first achieved
    level map to the document-aligned ``upper_log_epsilon``.  Documents with
    no finite coefficient-bearing transition have ``observed == False`` and
    use zero as their inert coordinate.

    This is the one rate curve consumed both by realized sampled-budget
    coordinates and by probability-measure pushforward.  It is not a
    selection policy or another coefficient selector.
    """

    document_offsets: torch.Tensor
    log_epsilon: torch.Tensor
    achieved_coefficient_rows: torch.Tensor
    upper_log_epsilon: torch.Tensor
    observed: torch.Tensor
    minimum_coefficient_rows: torch.Tensor


def refinement_topology(
    *,
    index: ProductRefinementIndex,
    serialized_coefficient_mandatory: torch.Tensor,
) -> PackedBasisRefinementTopology:
    """Publish one value-free ordered forest and its mandatory-node closure."""

    node_count = index.node_stages.shape[0]
    mandatory_count = torch.zeros(
        node_count,
        dtype=torch.int64,
        device=serialized_coefficient_mandatory.device,
    ).index_add(
        0,
        index.coefficient_node_positions,
        serialized_coefficient_mandatory.to(torch.int64),
    )
    return PackedBasisRefinementTopology(index, mandatory_count > 0)


def critical_epsilon_field(
    topology: PackedBasisRefinementTopology,
    serialized_coefficient_log_epsilon: torch.Tensor,
) -> PackedBasisCriticalEpsilonField:
    """Reduce coefficient support values to the critical node field."""

    index = topology.index
    node_count = index.node_stages.shape[0]
    own_log_epsilon = torch.full(
        (node_count,),
        -torch.inf,
        dtype=serialized_coefficient_log_epsilon.dtype,
        device=serialized_coefficient_log_epsilon.device,
    )
    own_log_epsilon.scatter_reduce_(
        0,
        index.coefficient_node_positions,
        serialized_coefficient_log_epsilon,
        reduce="amax",
        include_self=True,
    )
    return PackedBasisCriticalEpsilonField(
        refinement_subtree_maximum(own_log_epsilon, index)
    )


def close_refinement_node_mask(
    topology: PackedBasisRefinementTopology,
    retained_nodes: torch.Tensor,
) -> torch.Tensor:
    """Close one node mask through roots, mandatory rows, and ancestry.

    Idempotent; the complete-row PDF/budget reduction and source-declared
    coefficient-mask comparators reach realization through this one closure.
    """

    index = topology.index
    raw_retained = topology.node_mandatory | retained_nodes
    raw_retained[index.parent_positions < 0] = True
    return refinement_subtree_maximum(raw_retained, index)


def log_epsilon_rate_curve(
    topology: PackedBasisRefinementTopology,
    critical_epsilon: PackedBasisCriticalEpsilonField,
) -> LogEpsilonRateCurve:
    """Construct the complete intrinsic epsilon-selection rate curve.

    Roots and the ancestor closure of mandatory nodes form the unavoidable
    floor.  Every other graph node is an indivisible transition whose cost is
    its number of coefficient rows; connector-only nodes cost zero.

    Adjacent distinct finite critical values use an overflow-safe midpoint
    raised to at least the next representable value above the excluded lower
    level.  The no-discretionary-row extreme uses ``nextafter(max, +inf)``
    because epsilon selection is inclusive; the all-finite-rows extreme uses
    the minimum finite critical value itself.
    """

    index = topology.index
    minimum_retained = close_refinement_node_mask(topology, topology.node_mandatory)
    node_counts = index.node_coefficient_offsets.diff()
    node_documents = index.root_spans.document_ids.index_select(
        0,
        index.node_root_span_positions,
    )
    document_count = index.root_spans.document_offsets.shape[0] - 1
    floor = node_counts.new_zeros(document_count)
    floor.index_add_(
        0,
        node_documents[minimum_retained],
        node_counts[minimum_retained],
    )
    discretionary = ~minimum_retained & torch.isfinite(
        critical_epsilon.critical_log_epsilon
    )
    critical = critical_epsilon.critical_log_epsilon[discretionary]
    costs = node_counts[discretionary]
    documents = node_documents[discretionary]

    critical_order = torch.argsort(critical, descending=True, stable=True)
    critical_ordered_documents = documents.index_select(0, critical_order)
    document_order = torch.argsort(
        critical_ordered_documents,
        stable=True,
    )
    order = critical_order.index_select(0, document_order)
    ordered_critical = critical.index_select(0, order)
    ordered_costs = costs.index_select(0, order)
    ordered_documents = documents.index_select(0, order)
    ordered_positions = torch.arange(
        ordered_critical.shape[0],
        dtype=torch.int64,
        device=ordered_critical.device,
    )
    previous_positions = (ordered_positions - 1).clamp_min(0)
    level_starts = ordered_positions.eq(0) | ordered_documents.ne(
        ordered_documents.index_select(0, previous_positions)
    ) | ordered_critical.ne(
        ordered_critical.index_select(0, previous_positions)
    )
    level_ids = run_group_ids(level_starts)
    level_id_positions = level_ids[level_starts]
    level_cost_storage = torch.zeros_like(ordered_costs)
    level_cost_storage.index_add_(0, level_ids, ordered_costs)
    level_costs = level_cost_storage.index_select(0, level_id_positions)
    level_critical = ordered_critical[level_starts]
    level_documents = ordered_documents[level_starts]

    level_counts = torch.bincount(
        level_documents,
        minlength=document_count,
    )
    level_offsets = exclusive_prefix_offsets(level_counts)
    cumulative_level_costs = level_costs.cumsum(0)
    cumulative_with_origin = exclusive_prefix_offsets(level_costs)
    document_cost_origins = cumulative_with_origin.index_select(
        0,
        level_offsets[:-1],
    )
    document_level_costs = cumulative_level_costs - (
        document_cost_origins.index_select(0, level_documents)
    )
    achieved_at_levels = document_level_costs + floor.index_select(
        0,
        level_documents,
    )
    level_count = level_critical.shape[0]
    safe_critical = torch.cat(
        (level_critical, level_critical.new_zeros(1))
    )
    has_levels = level_counts > 0
    first_level_positions = torch.where(
        has_levels,
        level_offsets[:-1],
        level_offsets.new_full((document_count,), level_count),
    )
    first_levels = safe_critical.index_select(0, first_level_positions)
    upper_extremes = torch.nextafter(
        first_levels,
        torch.full_like(first_levels, torch.inf),
    )

    level_positions = torch.arange(
        level_count,
        dtype=torch.int64,
        device=level_critical.device,
    )
    last_document_levels = level_positions + 1 == level_offsets.index_select(
        0,
        level_documents + 1,
    )
    next_levels = safe_critical.index_select(
        0,
        (level_positions + 1).clamp_max(level_count),
    )
    safe_midpoint = level_critical * 0.5 + next_levels * 0.5
    strict_above_next = torch.nextafter(next_levels, level_critical)
    interior_threshold = torch.minimum(
        level_critical,
        torch.maximum(safe_midpoint, strict_above_next),
    )
    threshold_after_level = torch.where(
        last_document_levels,
        level_critical,
        interior_threshold,
    )
    total_discretionary_cost = node_counts.new_zeros(document_count)
    total_discretionary_cost.index_add_(
        0,
        level_documents,
        level_costs,
    )
    observed = total_discretionary_cost > 0
    return LogEpsilonRateCurve(
        document_offsets=level_offsets,
        log_epsilon=threshold_after_level,
        achieved_coefficient_rows=achieved_at_levels,
        upper_log_epsilon=torch.where(
            observed,
            upper_extremes,
            torch.zeros_like(upper_extremes),
        ),
        observed=observed,
        minimum_coefficient_rows=floor,
    )


def refinement_log_epsilon_rate_coordinates(
    topology: PackedBasisRefinementTopology,
    critical_epsilon: PackedBasisCriticalEpsilonField,
    row_budgets: torch.Tensor,
) -> PackedRefinementLogEpsilonRateCoordinates:
    """Evaluate the intrinsic rate curve at one scalar budget per document.

    The selected coordinate represents the largest attainable coefficient-row
    count no greater than the sampled budget, except when the mandatory floor
    itself exceeds that budget.  This is only a same-rate coordinate.  It does
    not replace a codec donor's realized support target.
    """

    curve = log_epsilon_rate_curve(topology, critical_epsilon)
    level_documents = packed_owner_ids(
        curve.document_offsets, row_count=curve.log_epsilon.shape[0],
    )
    feasible_levels = curve.achieved_coefficient_rows <= (
        row_budgets.index_select(0, level_documents)
    )
    feasible_level_counts = torch.bincount(
        level_documents[feasible_levels],
        minlength=row_budgets.shape[0],
    )
    level_count = curve.log_epsilon.shape[0]
    selected_level_positions = torch.where(
        feasible_level_counts > 0,
        curve.document_offsets[:-1] + feasible_level_counts - 1,
        curve.document_offsets.new_full((row_budgets.shape[0],), level_count),
    )
    safe_log_epsilon = torch.cat(
        (curve.log_epsilon, curve.log_epsilon.new_zeros(1))
    )
    safe_achieved = torch.cat(
        (
            curve.achieved_coefficient_rows,
            curve.achieved_coefficient_rows.new_zeros(1),
        )
    )
    has_feasible_level = feasible_level_counts > 0
    sampled = torch.where(
        has_feasible_level,
        safe_log_epsilon.index_select(0, selected_level_positions),
        curve.upper_log_epsilon,
    )
    floor = curve.minimum_coefficient_rows
    achieved = torch.where(
        has_feasible_level,
        safe_achieved.index_select(0, selected_level_positions),
        floor,
    )
    return PackedRefinementLogEpsilonRateCoordinates(
        observed=curve.observed,
        sampled_log_epsilon=torch.where(
            curve.observed,
            sampled,
            torch.zeros_like(sampled),
        ),
        achieved_coefficient_rows=torch.where(
            curve.observed,
            achieved,
            torch.zeros_like(achieved),
        ),
    )


def intrinsic_refinement_field(
    topology: PackedBasisRefinementTopology,
    critical_epsilon: PackedBasisCriticalEpsilonField,
) -> PackedBasisGraphField:
    """Expose one transition coordinate for every present CSR edge."""

    child_nodes = topology.index.child_positions
    return PackedBasisGraphField(
        values=critical_epsilon.critical_log_epsilon.index_select(
            0,
            child_nodes,
        )[:, None],
        document_offsets=exclusive_prefix_offsets(torch.bincount(
            topology.index.root_spans.document_ids.index_select(
                0, topology.index.node_root_span_positions.index_select(0, child_nodes),
            ),
            minlength=topology.index.root_spans.document_offsets.shape[0] - 1,
        )),
    )


def realized_refinement_field(
    complete: PackedBasisRefinementTopology,
    realized: PackedBasisRefinementTopology,
    document_offsets: torch.Tensor,
) -> PackedBasisGraphField:
    """Expose one Boolean ancestor-closure target per present CSR edge."""

    realized_presence_by_original = torch.zeros(
        complete.index.original_node_positions.shape[0],
        dtype=torch.bool,
        device=complete.index.original_node_positions.device,
    )
    realized_presence_by_original.index_fill_(
        0,
        realized.index.original_node_positions,
        True,
    )
    complete_presence = realized_presence_by_original.index_select(
        0,
        complete.index.original_node_positions,
    )
    child_nodes = complete.index.child_positions
    return PackedBasisGraphField(
        values=(
            complete_presence.index_select(0, child_nodes).to(torch.float32)
            * 2.0
            - 1.0
        )[:, None],
        document_offsets=document_offsets,
    )


RMS_MODE_DOCUMENT = "document_coefficient_row_l2_rms_v1"
RMS_MODE_CAUSAL_WINDOW = "causal_window_rms"


class EpsilonZTCResult(NamedTuple):
    pruned_stages: tuple[torch.Tensor, ...]
    epsilon: float
    sigma_doc: float
    total_nodes: int
    kept_nodes: int
    void_nodes: int
    void_fraction: float
    critical_eps: torch.Tensor


def _f64_2d(values) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        dev = torch.device("cpu") if values.device.type == "mps" else values.device
        arr = values.detach().to(device=dev, dtype=torch.float64)
    else:
        arr = torch.as_tensor(values, dtype=torch.float64)
    return arr[:, None] if arr.ndim == 1 else arr


def _i64_1d(values, device: torch.device | None = None) -> torch.Tensor:
    raw = values.detach() if isinstance(values, torch.Tensor) else values
    if device is None and isinstance(values, torch.Tensor) and values.device.type == "mps":
        device = torch.device("cpu")
    return torch.as_tensor(raw, dtype=torch.int64, device=device).reshape(-1)


def _live_energy_f64(row_values, valid_counts=None) -> torch.Tensor:
    v = _f64_2d(row_values)
    if v.shape[0] == 0:
        return v.new_empty(0)
    if valid_counts is None:
        return v.square().sum(1)
    vc = _i64_1d(valid_counts, v.device)
    if vc.numel() != v.shape[0]:
        raise ValueError(f"valid_counts length {vc.numel()} != n_rows {v.shape[0]}")
    return live_row_energy(v, vc, dtype=torch.float64)


def document_row_l2_rms(row_values, valid_counts=None) -> tuple[torch.Tensor, float]:
    """Exact ``document_coefficient_row_l2_rms_v1`` over live lanes."""
    energy = _live_energy_f64(row_values, valid_counts)
    if energy.numel() == 0:
        return energy, 0.0
    return energy.sqrt(), float(energy.mean().sqrt().item())


def causal_window_rms(
    row_values,
    window_ids,
    valid_counts=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal per-arrival-window RMS over each window B_j independently."""
    energy = _live_energy_f64(row_values, valid_counts)
    if energy.numel() == 0:
        return energy, energy
    wids = _i64_1d(window_ids, energy.device)
    if wids.numel() != energy.numel():
        raise ValueError(f"window_ids length {wids.numel()} != n_rows {energy.numel()}")
    _uniq, inv, counts = torch.unique(wids, return_inverse=True, return_counts=True)
    win_sum = energy.new_zeros(counts.shape[0]).index_add_(0, inv, energy)
    win_sigmas = (win_sum / counts.to(torch.float64)).sqrt()
    return energy.sqrt(), win_sigmas.index_select(0, inv)


def _subtree_max_parents(
    crit: torch.Tensor,
    parents: torch.Tensor,
    node_win: torch.Tensor | None = None,
) -> torch.Tensor:
    n_nodes = parents.numel()
    if n_nodes == 0:
        return crit
    valid_p = (parents >= 0) & (parents < n_nodes) & (
        parents != torch.arange(n_nodes, device=parents.device)
    )
    if node_win is not None:
        safe_p = torch.where(valid_p, parents, 0)
        win_anc = torch.where(valid_p & (node_win.index_select(0, safe_p) < 0), parents, -1)
        for _ in range(n_nodes.bit_length() + 1):
            live = win_anc >= 0
            if not bool(live.any()):
                break
            idx = live.nonzero().flatten()
            pa = win_anc.index_select(0, idx)
            node_win.scatter_reduce_(0, pa, node_win.index_select(0, idx), reduce="amax", include_self=True)
            nxt = win_anc.index_select(0, pa)
            win_anc.index_copy_(0, idx, torch.where(nxt == pa, -1, nxt))
        cw = node_win
        pw = node_win.index_select(0, safe_p)
        valid_p = valid_p & ((cw < 0) | (pw < 0) | (cw == pw))
    anc = torch.where(valid_p, parents, -1)
    for _ in range(n_nodes.bit_length() + 1):
        live = anc >= 0
        if not bool(live.any()):
            break
        idx = live.nonzero().flatten()
        pa = anc.index_select(0, idx)
        crit.scatter_reduce_(0, pa, crit.index_select(0, idx), reduce="amax", include_self=True)
        nxt = anc.index_select(0, pa)
        anc.index_copy_(0, idx, torch.where(nxt == pa, -1, nxt))
    return crit


def compute_critical_epsilon_rows(
    row_values,
    row_node_positions,
    parent_positions,
    valid_counts=None,
    *,
    tiny: float = 1e-30,
    rms_mode: str = RMS_MODE_DOCUMENT,
    window_ids=None,
    node_window_ids=None,
) -> tuple[torch.Tensor, torch.Tensor, float | torch.Tensor]:
    """Row-level critical epsilon field for document or causal-window RMS."""
    node_win: torch.Tensor | None = None
    match rms_mode:
        case "document_coefficient_row_l2_rms_v1":
            row_norms, sigma_out = document_row_l2_rms(row_values, valid_counts)
            row_eps = row_norms / max(sigma_out, 1e-12)
        case "causal_window_rms":
            if window_ids is None:
                raise ValueError("causal_window_rms requires explicit arrival identities")
            wids = _i64_1d(window_ids)
            row_norms, row_sigmas = causal_window_rms(row_values, wids, valid_counts)
            row_eps = row_norms / row_sigmas.clamp_min(1e-12)
            sigma_out = row_sigmas
            wids = wids.to(row_eps.device)
        case _:
            raise ValueError(f"unsupported rms_mode: {rms_mode!r}")

    dev = row_eps.device
    rnodes = _i64_1d(row_node_positions, dev)
    parents = _i64_1d(parent_positions, dev)
    n_nodes = parents.numel()
    row_log_eps = row_eps.clamp_min(tiny).log()
    crit = row_eps.new_zeros(n_nodes)
    valid_r = (rnodes >= 0) & (rnodes < n_nodes)
    if rms_mode == RMS_MODE_CAUSAL_WINDOW:
        if node_window_ids is not None:
            node_win = _i64_1d(node_window_ids, dev).clone()
        elif n_nodes > 0 and rnodes.numel() > 0:
            node_win = parents.new_full((n_nodes,), -1)
            node_win[rnodes[valid_r]] = wids[valid_r]
    if rnodes.numel() and n_nodes > 0:
        if bool(valid_r.all()):
            crit.scatter_reduce_(0, rnodes, row_eps, reduce="amax", include_self=True)
        else:
            crit.scatter_reduce_(0, rnodes[valid_r], row_eps[valid_r], reduce="amax", include_self=True)
    return _subtree_max_parents(crit, parents, node_win), row_log_eps, sigma_out


def compute_critical_epsilon(hier) -> tuple[torch.Tensor, float]:
    """Document-local per-row L2 RMS sigma_doc and bottom-up subtree-max A_v."""
    c = hier.channels
    row_parts, node_parts = [], []
    for s_idx, st in enumerate(hier.stages):
        lo, hi = hier.stage_node_offsets[s_idx], hier.stage_node_offsets[s_idx + 1]
        rows = st.reshape(-1, c)
        subbands = rows.shape[0] // max(1, hi - lo)
        row_parts.append(rows)
        node_parts.append(torch.arange(lo, hi, dtype=torch.int64, device=rows.device).repeat_interleave(subbands))
    all_rows = torch.cat(row_parts, 0) if row_parts else torch.empty((0, c), dtype=torch.int64)
    all_rnodes = torch.cat(node_parts, 0) if node_parts else torch.empty(0, dtype=torch.int64)
    crit, _log_eps, sigma_doc = compute_critical_epsilon_rows(all_rows, all_rnodes, hier.node_parents)
    return crit, float(sigma_doc)


def apply_epsilon_ztc(hier, epsilon: float) -> EpsilonZTCResult:
    """Prune non-root subtrees with subtree-max critical_eps < epsilon to exact void (0)."""
    crit, sigma_doc = compute_critical_epsilon(hier)
    total_nodes = crit.numel()
    root_end = hier.stage_node_offsets[1] if len(hier.stage_node_offsets) > 1 else total_nodes
    keep = crit >= float(epsilon)
    keep[:root_end] = True
    pruned = []
    for s_idx, st in enumerate(hier.stages):
        lo, hi = hier.stage_node_offsets[s_idx], hier.stage_node_offsets[s_idx + 1]
        mask = keep[lo:hi].to(st.device)
        if bool(mask.all()):
            pruned.append(st.clone())
        else:
            arr = st.reshape(hi - lo, -1).clone()
            arr[~mask] = 0
            pruned.append(arr.reshape(-1))
    kept = int(keep.sum().item())
    void = total_nodes - kept
    return EpsilonZTCResult(tuple(pruned), float(epsilon), sigma_doc, total_nodes, kept, void,
                            void / max(1, total_nodes), crit)


def verify_blackwell_nesting(hier, eps_coarse: float, eps_fine: float) -> bool:
    """Verify eps_coarse >= eps_fine => K(eps_coarse) <= K(eps_fine) with identical values."""
    if eps_coarse < eps_fine:
        raise ValueError("Blackwell nesting requires eps_coarse >= eps_fine")
    direct, fine = apply_epsilon_ztc(hier, eps_coarse), apply_epsilon_ztc(hier, eps_fine)
    return all(
        bool((sf[d := sd != 0] != 0).all()) and bool(torch.equal(sd[d], sf[d]))
        for sd, sf in zip(direct.pruned_stages, fine.pruned_stages, strict=True)
    )


def verify_blackwell_nesting_rows(
    row_values,
    row_node_positions,
    parent_positions,
    eps_coarse: float,
    eps_fine: float,
    valid_counts=None,
    *,
    node_stages=None,
    rms_mode: str = RMS_MODE_DOCUMENT,
    window_ids=None,
) -> bool:
    """Verify row-level Blackwell nesting K(eps_coarse) <= K(eps_fine) for either RMS mode."""
    if eps_coarse < eps_fine:
        raise ValueError("Blackwell nesting requires eps_coarse >= eps_fine")
    crit, _log_eps, _sigma = compute_critical_epsilon_rows(
        row_values, row_node_positions, parent_positions,
        valid_counts=valid_counts, rms_mode=rms_mode, window_ids=window_ids,
    )
    parents = _i64_1d(parent_positions, crit.device)
    is_root = (_i64_1d(node_stages, crit.device) == 0) if node_stages is not None else (parents < 0)
    keep_coarse = (crit >= float(eps_coarse)) | is_root
    keep_fine = (crit >= float(eps_fine)) | is_root
    if not bool(keep_fine[keep_coarse].all()):
        return False
    valid = (parents >= 0) & (parents < parents.numel())
    vp = parents[valid]
    return all(bool((keep[vp] | ~keep[valid]).all()) for keep in (keep_coarse, keep_fine))


import math, struct
from .finite_schedule import dyadic_shapes, nd_haar_level_forward, nd_haar_level_inverse

_FGD_HDR = struct.Struct("<4sBBBHd")
_PRI_CAUSAL_HDR = struct.Struct("<4sBBHId")
_PRI_LEGACY_HDR = struct.Struct("<4sBBHIIId")
_FOURCC_FGD1, _FOURCC_PRI1 = int.from_bytes(b"FGD1", "little"), int.from_bytes(b"PRI1", "little")
_FLAG_PROG_BP, _FLAG_EPSILON, _FLAG_CAUSAL, _FLAG_LOCAL_STAGES, _FLAG_MAX_LEVELS = (1 << i for i in range(5))


class FieldGeometry(NamedTuple):
    axis_extents: tuple[int, ...]
    temporal_rank: int
    channels: int
    quant_scale: float = 256.0


class RefinementHierarchy(NamedTuple):
    spatial_shape: tuple[int, ...]
    channels: int
    stages: tuple[torch.Tensor, ...]
    stage_shapes: tuple[tuple[int, ...], ...]
    node_parents: torch.Tensor
    stage_node_offsets: tuple[int, ...]


def _as_f64_cpu(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().to(device=torch.device("cpu") if x.device.type == "mps" else x.device, dtype=torch.float64)
    return torch.as_tensor(x, dtype=torch.float64)


def _pad_or_trim_1d(arr: torch.Tensor, size: int) -> torch.Tensor:
    flat = arr.reshape(-1)
    return torch.nn.functional.pad(flat, (0, size - flat.numel())) if flat.numel() < size else flat[:size]


def pack_field_meta(geom: FieldGeometry, *, progressive_bitplanes: bool = False, epsilon: float = 0.0, causal: bool = True, max_levels: int | None = None) -> bytes:
    flags = (_FLAG_PROG_BP if progressive_bitplanes else 0) | (_FLAG_EPSILON if epsilon > 0.0 else 0) | (_FLAG_CAUSAL if causal else 0) | (_FLAG_MAX_LEVELS if max_levels is not None else 0)
    r, t = len(geom.axis_extents), int(geom.temporal_rank)
    if r == 0 or r > 16 or not 0 <= t <= r:
        raise ValueError(f"invalid temporal_rank {t} for rank {r}")
    emitted = geom.axis_extents[t:] if causal else geom.axis_extents
    tail = (struct.pack("<d", float(epsilon)) if (flags & _FLAG_EPSILON) else b"") + (struct.pack("<I", max_levels) if max_levels is not None else b"")
    return _FGD_HDR.pack(b"FGD1", r, t, flags, geom.channels, float(geom.quant_scale)) + (struct.pack(f"<{len(emitted)}I", *emitted) if emitted else b"") + tail


def unpack_field_meta(meta: bytes) -> tuple[FieldGeometry, bool, float]:
    if len(meta) < _FGD_HDR.size:
        raise ValueError("truncated FGD1 metadata header")
    magic, r, t, flags, c, qscale = _FGD_HDR.unpack_from(meta, 0)
    if magic != b"FGD1" or r == 0 or r > 16 or t > r or c == 0 or not math.isfinite(qscale) or qscale <= 0.0:
        raise ValueError("invalid FGD1 header fields")
    is_causal = bool(flags & _FLAG_CAUSAL); n_ext = (r - t) if is_causal else r; off = _FGD_HDR.size
    if off + 4 * n_ext > len(meta):
        raise ValueError("truncated FGD1 extents")
    extents = struct.unpack_from(f"<{n_ext}I", meta, off) if n_ext else (); off += 4 * n_ext; eps = 0.0
    if flags & _FLAG_EPSILON:
        if off + 8 > len(meta):
            raise ValueError("truncated FGD1 epsilon")
        val = float(struct.unpack_from("<d", meta, off)[0]); eps = val if math.isfinite(val) else 0.0
    full = ((0,) * t + tuple(int(x) for x in extents)) if is_causal else tuple(int(x) for x in extents)
    return FieldGeometry(full, int(t), int(c), float(qscale)), bool(flags & _FLAG_PROG_BP), eps


def dyadic_analyze_hierarchy(slice_field, quant_scale: float = 256.0, max_levels: int | None = None) -> RefinementHierarchy:
    arr = _as_f64_cpu(slice_field); n_spatial, c = arr.ndim - 1, arr.shape[-1]; spatial_shape = tuple(arr.shape[:n_spatial])
    cur, fine_to_coarse = arr, []
    while max(cur.shape[:n_spatial]) > 1 and (max_levels is None or len(fine_to_coarse) < max_levels):
        approx, details, _ = nd_haar_level_forward(cur, n_spatial)
        if details.shape[n_spatial] == 0:
            break
        fine_to_coarse.append(details); cur = approx
    raw_stages = [(cur.unsqueeze(-2), tuple(cur.shape[:n_spatial]))] + [(d, tuple(d.shape[:n_spatial])) for d in reversed(fine_to_coarse)]
    stages_q, stage_shapes, parent_parts, node_offsets = [], [], [], [0]
    for s_idx, (band, grid) in enumerate(raw_stages):
        n_nodes = math.prod(grid)
        stages_q.append(torch.round(band * quant_scale).to(torch.int64).reshape(-1)); stage_shapes.append(tuple(band.shape))
        if s_idx == 0:
            parent_parts.append(torch.full((n_nodes,), -1, dtype=torch.int64))
        else:
            prev_grid, prev_off = raw_stages[s_idx - 1][1], node_offsets[s_idx - 1]
            coords = torch.cartesian_prod(*(torch.arange(d, dtype=torch.int64) for d in grid)).reshape(n_nodes, n_spatial)
            p_flat, stride = torch.zeros(n_nodes, dtype=torch.int64), 1
            for ax in range(n_spatial - 1, -1, -1):
                p_flat += (coords[:, ax] >> int(grid[ax] > prev_grid[ax])).clamp_max(prev_grid[ax] - 1) * stride; stride *= prev_grid[ax]
            parent_parts.append(prev_off + p_flat)
        node_offsets.append(node_offsets[-1] + n_nodes)
    return RefinementHierarchy(spatial_shape, c, tuple(stages_q), tuple(stage_shapes), torch.cat(parent_parts), tuple(node_offsets))


def dyadic_synthesize_hierarchy(stages_q, spatial_shape: tuple[int, ...], channels: int, quant_scale: float = 256.0, max_levels: int | None = None) -> torch.Tensor:
    shapes, coarsest = dyadic_shapes(spatial_shape, max_levels); inv_scale = 1.0 / quant_scale
    s0 = _pad_or_trim_1d(_i64_1d(stages_q[0]), math.prod(coarsest) * channels) if len(stages_q) else torch.zeros(math.prod(coarsest) * channels, dtype=torch.int64)
    approx = s0.reshape(*coarsest, channels).to(torch.float64) * inv_scale
    for idx, orig_sh in enumerate(reversed(shapes), start=1):
        n_sub = (1 << sum(1 for d in orig_sh if d > 1)) - 1; grid_sh = tuple((d + 1) // 2 if d > 1 else 1 for d in orig_sh); det_sz = math.prod(grid_sh) * n_sub * channels
        det = (_pad_or_trim_1d(_i64_1d(stages_q[idx]), det_sz) if idx < len(stages_q) else torch.zeros(det_sz, dtype=torch.int64)).reshape(*grid_sh, n_sub, channels).to(torch.float64) * inv_scale
        approx = nd_haar_level_inverse(approx, det, orig_sh)
    return approx


def _clamp_stages(stages, max_plane: int | None):
    cap = None if (max_plane is None or max_plane >= 63) else ((1 << (max(0, int(max_plane)) + 1)) - 1)
    return [(st.clamp(-cap, cap) if cap is not None else st).detach().cpu().tolist() for st in stages]


def lower_field_to_cca2(field, geom: FieldGeometry, *, progressive_bitplanes: bool = False, min_plane: int = 0, max_plane: int | None = None, epsilon: float = 0.0, max_levels: int | None = None, close_stream: bool = True) -> bytes:
    from .ccctok import stream_writer
    arr = _as_f64_cpu(field)
    if tuple(arr.shape) != (*geom.axis_extents, geom.channels):
        raise ValueError(f"field shape {tuple(arr.shape)} != declared geometry {(*geom.axis_extents, geom.channels)}")
    t_rank = int(geom.temporal_rank)
    if not geom.axis_extents[t_rank:]:
        arr = arr.reshape(*geom.axis_extents[:t_rank], 1, geom.channels)
    out = stream_writer(); out.begin_enclosure(meta=struct.pack("<I", _FOURCC_FGD1) + pack_field_meta(geom, progressive_bitplanes=progressive_bitplanes, epsilon=epsilon, max_levels=max_levels))
    def emit_t(sub, dp):
        if dp < t_rank:
            for ch in sub:
                out.begin_enclosure(has_extent=True); emit_t(ch, dp + 1); out.end_enclosure()
            return
        hier = dyadic_analyze_hierarchy(sub, quant_scale=geom.quant_scale, max_levels=max_levels)
        stgs = apply_epsilon_ztc(hier, epsilon).pruned_stages if epsilon > 0.0 else hier.stages
        out.write_stages(_FOURCC_FGD1, _clamp_stages(stgs, max_plane), progressive_bitplanes=progressive_bitplanes, min_plane=min_plane)
    if not t_rank:
        out.begin_enclosure(has_extent=True); emit_t(arr, 0); out.end_enclosure()
    else:
        emit_t(arr, 0)
    out.end_enclosure()
    if close_stream:
        out.write_close_stream()
    return out.bytes()


def _safe_restore_enc(forest, idx: int, elems: int, prog: bool) -> torch.Tensor:
    try:
        fn = forest.restore_progressive_dense if prog else forest.restore_enclosure_dense
        return torch.tensor(fn(int(idx), limit=elems * 8), dtype=torch.int64)
    except ValueError:
        return torch.empty(0, dtype=torch.int64)


def restore_field_from_cca2(wire: bytes, *, max_levels: int | None = None, expected_temporal_extents: tuple[int, ...] | None = None) -> tuple[torch.Tensor, FieldGeometry, dict]:
    from .ccctok import BIT_META, detokenize
    raw = bytes(wire); forest = detokenize(raw); encs = forest.enclosures
    status = "partial_lifted" if forest.lifted_count else ("pending" if forest.pending else "ok")
    def fb(geom=None, prog=False, eps=0.0, st="lifted_or_empty"):
        return torch.zeros(0, dtype=torch.float64), geom or FieldGeometry((), 0, 0, 1.0), {"releases_total": 0, "releases_decoded": 0, "progressive_bitplanes": prog, "epsilon": eps, "strict_valid": bool(forest.strict_valid), "pending": bool(forest.pending), "lifted_count": int(forest.lifted_count), "wire_bytes": len(raw), "status": st}
    if not encs or encs[0].meta_lo + 4 > encs[0].meta_hi or encs[0].meta_hi > len(raw):
        return fb(st="no_enclosures" if not encs else "lifted_root_meta")
    meta = raw[encs[0].meta_lo + 4 : encs[0].meta_hi]
    try:
        hdr_geom, prog_bp, eps = unpack_field_meta(meta)
    except ValueError:
        return fb(st="invalid_fgd1_meta")
    flags = _FGD_HDR.unpack_from(meta)[3]; is_causal = bool(flags & _FLAG_CAUSAL); t_rank = hdr_geom.temporal_rank
    orig_s = hdr_geom.axis_extents[t_rank:]; s_dims = orig_s or (1,)
    if not all(orig_s if is_causal and orig_s else s_dims) or math.prod(s_dims) * hdr_geom.channels > 64_000_000:
        return fb(st="invalid_fgd1_meta")
    if flags & _FLAG_MAX_LEVELS:
        off = _FGD_HDR.size + 4 * len(hdr_geom.axis_extents[t_rank:] if is_causal else hdr_geom.axis_extents) + (8 if flags & _FLAG_EPSILON else 0)
        if off + 4 > len(meta):
            return fb(st="invalid_fgd1_meta")
        max_levels = struct.unpack_from("<I", meta, off)[0]
    shapes, coarsest = dyadic_shapes(s_dims, max_levels)
    stage_sizes = [math.prod(coarsest) * hdr_geom.channels] + [math.prod((d + 1) // 2 if d > 1 else 1 for d in o) * ((1 << sum(1 for d in o if d > 1)) - 1) * hdr_geom.channels for o in reversed(shapes)]
    cmap: dict[int, list[int]] = {}
    for i, e in enumerate(encs):
        cmap.setdefault(int(e.parent), []).append(i)
    if t_rank == 0:
        arrivals = [((), cmap.get(0, [])[0])] if cmap.get(0) else []
    elif not is_causal or t_rank == 1:
        arrivals = [((i,), c) for i, c in enumerate(cmap.get(0, []))]
    else:
        arrivals = []
        def walk(p, dp, pf):
            for i, c in enumerate(cmap.get(p, [])):
                arrivals.append((pf + (i,), c)) if dp + 1 == t_rank else walk(c, dp + 1, pf + (i,))
        walk(0, 0, ())
    t_dims = () if t_rank == 0 else (tuple(int(x) for x in expected_temporal_extents) if expected_temporal_extents is not None else ((tuple(max(k[ax] for k, _ in arrivals) + 1 for ax in range(t_rank)) if arrivals else (0,) * t_rank) if is_causal else hdr_geom.axis_extents[:t_rank]))
    tot_rel = 1 if t_rank == 0 else (len(arrivals) if (is_causal and expected_temporal_extents is None) else (math.prod(t_dims) if t_dims else 0))
    if max((math.prod(t_dims) if t_dims else 1) * math.prod(s_dims) * hdr_geom.channels, sum(stage_sizes)) > 64_000_000:
        return fb(hdr_geom, prog_bp, eps, "extent_overflow")
    out, decoded = torch.zeros((*t_dims, *s_dims, hdr_geom.channels), dtype=torch.float64), 0
    for key, a_idx in arrivals:
        if t_rank > 0 and any(not 0 <= k < d for k, d in zip(key, t_dims)):
            continue
        kids = cmap.get(a_idx, [])
        if prog_bp and not (kids and (encs[kids[0]].mark & BIT_META)):
            flat = _pad_or_trim_1d(_safe_restore_enc(forest, a_idx, sum(stage_sizes), True), sum(stage_sizes)); st_q = list(flat.split(stage_sizes))
        elif not kids:
            continue
        else:
            st_q = [_pad_or_trim_1d(_safe_restore_enc(forest, kids[i], sz, prog_bp), sz) if i < len(kids) else torch.zeros(sz, dtype=torch.int64) for i, sz in enumerate(stage_sizes)]
        out[key if key else ...] = dyadic_synthesize_hierarchy(st_q, s_dims, hdr_geom.channels, hdr_geom.quant_scale, max_levels=max_levels); decoded += 1
    if not orig_s:
        out = out.reshape(*t_dims, hdr_geom.channels)
    return out, FieldGeometry(t_dims + orig_s, t_rank, hdr_geom.channels, hdr_geom.quant_scale), {"releases_total": int(tot_rel), "releases_decoded": int(decoded), "causal_header": is_causal, "progressive_bitplanes": prog_bp, "epsilon": eps, "strict_valid": bool(forest.strict_valid), "pending": bool(forest.pending), "lifted_count": int(forest.lifted_count), "wire_bytes": len(raw), "status": status}


def lower_product_refinement_to_cca2(index, packed_rows, *, quant_scale: float = 256.0, progressive_bitplanes: bool = False, min_plane: int = 0, max_plane: int | None = None, epsilon: float = 0.0, close_stream: bool = True) -> bytes:
    from .ccctok import stream_writer
    vals = _as_f64_cpu(packed_rows.values); n_rows, max_w = vals.shape
    vc, row_nodes = _i64_1d(packed_rows.layout.valid_counts, torch.device("cpu")), _i64_1d(packed_rows.layout.refinement_node_positions, torch.device("cpu"))
    node_roots, node_stages, parents = _i64_1d(index.node_root_span_positions, torch.device("cpu")), _i64_1d(index.node_stages, torch.device("cpu")), _i64_1d(index.parent_positions, torch.device("cpu"))
    clean_vals = torch.where(torch.arange(max_w, dtype=torch.int64)[None, :] < vc[:, None], vals, torch.zeros((), dtype=torch.float64))
    rs = index.root_spans; tk_vals, tk_offs, docs = _i64_1d(rs.temporal_precedence_key_values).tolist(), _i64_1d(rs.temporal_precedence_key_offsets).tolist(), _i64_1d(rs.document_ids).tolist()
    root_keys = [(docs[r], *tk_vals[tk_offs[r] : tk_offs[r + 1]]) for r in range(len(tk_offs) - 1)]
    key_to_win = {k: i for i, k in enumerate(dict.fromkeys(root_keys))}
    node_windows = torch.tensor([key_to_win[k] for k in root_keys], dtype=torch.int64)[node_roots]; row_window_ids = node_windows[row_nodes]
    if epsilon > 0.0 and n_rows > 0:
        crit, _, _ = compute_critical_epsilon_rows(clean_vals, row_nodes, parents, valid_counts=vc, rms_mode=RMS_MODE_CAUSAL_WINDOW, window_ids=row_window_ids, node_window_ids=node_windows)
        clean_vals = torch.where(((crit >= float(epsilon)) | (node_stages == 0))[row_nodes][:, None], clean_vals, torch.zeros((), dtype=torch.float64))
    q_rows = torch.round(clean_vals * quant_scale).to(torch.int64)
    flags = (_FLAG_PROG_BP if progressive_bitplanes else 0) | (_FLAG_EPSILON if epsilon > 0.0 else 0) | _FLAG_CAUSAL | _FLAG_LOCAL_STAGES
    shared_meta = _PRI_CAUSAL_HDR.pack(b"PRI1", flags, 0, max_w, 0, float(quant_scale)) + (struct.pack("<d", float(epsilon)) if (flags & _FLAG_EPSILON) else b"")
    out = stream_writer(); out.begin_enclosure(meta=struct.pack("<I", _FOURCC_PRI1) + shared_meta)
    ordered = torch.argsort(row_nodes, stable=True); sorted_nodes = row_nodes[ordered]
    starts = torch.cat((torch.zeros(1, dtype=torch.int64), (node_windows[1:] != node_windows[:-1]).nonzero().flatten() + 1, torch.tensor([node_windows.numel()], dtype=torch.int64))) if node_windows.numel() else torch.zeros(1, dtype=torch.int64)
    offsets_t = torch.searchsorted(sorted_nodes, starts); offsets = offsets_t.tolist(); n_win = len(offsets) - 1
    if n_win:
        win_ids = torch.arange(n_win, dtype=torch.int64)
        win_depths = torch.zeros(n_win, dtype=torch.int64).scatter_reduce_(0, torch.repeat_interleave(win_ids, starts.diff()), node_stages, reduce="amax", include_self=True) + 1
        depths_l = win_depths.tolist(); win_stage_base = exclusive_prefix_offsets(win_depths)[:-1]
        all_counts = torch.bincount(win_stage_base[torch.repeat_interleave(win_ids, offsets_t.diff())] + node_stages[sorted_nodes], minlength=sum(depths_l)).tolist()
        q_ord, c_pos = q_rows[ordered], 0
        for k, depth in enumerate(depths_l):
            counts = all_counts[c_pos : c_pos + depth]; c_pos += depth
            out.begin_enclosure(has_extent=True)
            out.write_stages(_FOURCC_PRI1, _clamp_stages([p.reshape(-1) for p in q_ord[offsets[k] : offsets[k + 1]].split(counts)], max_plane), progressive_bitplanes=progressive_bitplanes, min_plane=min_plane)
            out.end_enclosure()
    out.end_enclosure()
    if close_stream:
        out.write_close_stream()
    return out.bytes()


def restore_product_refinement_from_cca2(wire: bytes) -> tuple[torch.Tensor, dict]:
    from .ccctok import BIT_META, detokenize
    raw = bytes(wire); forest = detokenize(raw); encs = forest.enclosures
    status = "partial_lifted" if forest.lifted_count else ("pending" if forest.pending else "ok")
    def fb(mw=0, ns=0, prog=False, eps=0.0, st="lifted_or_empty"):
        return torch.zeros((0, mw), dtype=torch.float64), {"max_width": mw, "num_stages": ns, "num_temporal_keys": 0, "releases_decoded": 0, "stage_row_counts": [], "progressive_bitplanes": prog, "epsilon": eps, "strict_valid": bool(forest.strict_valid), "pending": bool(forest.pending), "lifted_count": int(forest.lifted_count), "wire_bytes": len(raw), "status": st}
    if not encs or encs[0].meta_lo + 4 > encs[0].meta_hi or encs[0].meta_hi > len(raw):
        return fb(st="no_enclosures" if not encs else "lifted_root_meta")
    meta = raw[encs[0].meta_lo + 4 : encs[0].meta_hi]
    if len(meta) < 6 or meta[:4] != b"PRI1":
        return fb(st="invalid_pri1_magic")
    flags = meta[4]; is_causal, prog_bp, local_stages = bool(flags & _FLAG_CAUSAL), bool(flags & _FLAG_PROG_BP), bool(flags & _FLAG_CAUSAL) and bool(flags & _FLAG_LOCAL_STAGES)
    if is_causal:
        if len(meta) < _PRI_CAUSAL_HDR.size:
            return fb(prog=prog_bp, st="truncated_pri1_meta")
        _, _, _, max_w, n_stages, qscale = _PRI_CAUSAL_HDR.unpack_from(meta, 0); hdr_end, dec_keys, dec_rows = _PRI_CAUSAL_HDR.size, None, None
    else:
        if len(meta) < _PRI_LEGACY_HDR.size:
            return fb(prog=prog_bp, st="truncated_pri1_legacy_meta")
        _, _, _, max_w, n_stages, dec_keys, dec_rows, qscale = _PRI_LEGACY_HDR.unpack_from(meta, 0); hdr_end = _PRI_LEGACY_HDR.size
    if max_w == 0 or (not local_stages and n_stages == 0) or n_stages > 4096 or not math.isfinite(qscale) or qscale <= 0.0:
        return fb(max_w, n_stages, prog_bp, st="invalid_pri1_geometry")
    eps = 0.0
    if flags & _FLAG_EPSILON:
        if hdr_end + 8 > len(meta):
            return fb(max_w, n_stages, prog_bp, st="truncated_pri1_epsilon")
        v = float(struct.unpack_from("<d", meta, hdr_end)[0]); eps = v if math.isfinite(v) else 0.0
    cmap: dict[int, list[int]] = {}
    for i, e in enumerate(encs):
        cmap.setdefault(int(e.parent), []).append(i)
    arrivals, chunks, stage_row_counts, tot_dec, max_st, inv_s = cmap.get(0, []), [], [], 0, n_stages, 1.0 / qscale
    for a_idx in arrivals:
        kids = cmap.get(a_idx, []); cur_st = len(kids) if local_stages else n_stages; max_st = max(max_st, cur_st)
        if cur_st > 4096:
            return fb(max_w, max_st, prog_bp, eps, "invalid_pri1_geometry")
        stage_encs = kids if (local_stages or not prog_bp or (kids and (encs[kids[0]].mark & BIT_META))) else [a_idx]
        cnt_a = []
        for st_i in stage_encs[:cur_st]:
            ext = int(encs[st_i].extent); pad_n = ((ext + max_w - 1) // max_w) * max_w
            if tot_dec + pad_n > 64_000_000:
                return fb(max_w, max_st, prog_bp, eps, "extent_overflow")
            flat = _safe_restore_enc(forest, st_i, ext, prog_bp)
            if flat.numel() != ext:
                return fb(max_w, max_st, prog_bp, eps, "invalid_pri1_stage")
            rows_s = _pad_or_trim_1d(flat, pad_n).reshape(-1, max_w).to(torch.float64) * inv_s if ext else torch.empty((0, max_w), dtype=torch.float64)
            cnt_a.append(rows_s.shape[0]); tot_dec += rows_s.numel()
            if rows_s.numel():
                chunks.append(rows_s)
        cnt_a.extend([0] * (cur_st - len(cnt_a))); stage_row_counts.append(tuple(cnt_a))
    out = torch.cat(chunks, dim=0) if chunks else torch.empty((0, max_w), dtype=torch.float64)
    if dec_rows is not None and dec_rows <= 64_000_000 // max(1, max_w):
        out = torch.nn.functional.pad(out, (0, 0, 0, dec_rows - out.shape[0])) if out.shape[0] < dec_rows else out[:dec_rows]
    return out, {"max_width": int(max_w), "num_stages": int(max_st), "num_temporal_keys": int(dec_keys if dec_keys is not None else len(arrivals)), "releases_decoded": len(arrivals), "stage_row_counts": stage_row_counts, "causal_header": is_causal, "progressive_bitplanes": prog_bp, "epsilon": eps, "strict_valid": bool(forest.strict_valid), "pending": bool(forest.pending), "lifted_count": int(forest.lifted_count), "wire_bytes": len(raw), "status": status}


__all__ = [
    "EpsilonZTCResult",
    "FieldGeometry",
    "LogEpsilonRateCurve",
    "PackedRefinementLogEpsilonRateCoordinates",
    "RMS_MODE_CAUSAL_WINDOW",
    "RMS_MODE_DOCUMENT",
    "RefinementHierarchy",
    "apply_epsilon_ztc",
    "causal_window_rms",
    "close_refinement_node_mask",
    "compute_critical_epsilon",
    "compute_critical_epsilon_rows",
    "critical_epsilon_field",
    "document_row_l2_rms",
    "dyadic_analyze_hierarchy",
    "dyadic_synthesize_hierarchy",
    "intrinsic_refinement_field",
    "log_epsilon_rate_curve",
    "lower_field_to_cca2",
    "lower_product_refinement_to_cca2",
    "pack_field_meta",
    "realized_refinement_field",
    "refinement_log_epsilon_rate_coordinates",
    "refinement_topology",
    "restore_field_from_cca2",
    "restore_product_refinement_from_cca2",
    "unpack_field_meta",
    "verify_blackwell_nesting",
    "verify_blackwell_nesting_rows",
]
