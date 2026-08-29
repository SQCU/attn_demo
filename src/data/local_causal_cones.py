"""Exact local-causal reachability cones over packed ragged documents.

SPECIFICATION

The packed relation lists present rows of several documents in one physical
order. Row ``r`` of document ``d`` carries a logical position; a causal
transformer layer lets ``r`` read same-document present rows whose logical
position lies in ``(pos[r] - local_window, pos[r]]``. Because positions are
sorted within a document, that predecessor set is one contiguous physical
interval ``[p1(r), r]``.

Three lemmas make every consumer of reachability O(n) with no search:

1. INTERVAL CLOSURE. Predecessors of a physical interval ``[a, b]`` form the
   interval ``[p1(a), b]``: the predecessor map ``p1`` is monotone
   non-decreasing (positions sorted, window fixed, clamped at the document
   start), so the union of ``[p1(r), r]`` over ``r`` in ``[a, b]`` telescopes.
2. POINTWISE COMPOSITION. Therefore ``layer_count`` stacked layers reach
   exactly ``[p1^L(r), r]`` from row ``r``: the L-layer cone start of every
   row is the L-fold composition of one vectorized gather.
3. PREFIX UNION. For owned physical rows ``r_1 < r_2 < ...`` with cone starts
   ``c_1 <= c_2 <= ...`` (monotone by lemma 2), the union of their cones has
   prefix sizes ``U_k = U_{k-1} + (r_k - max(c_k - 1, r_{k-1}))`` with
   ``r_0 = -1`` — one cumulative sum. Every "largest span under a physical
   capacity" question is then ``searchsorted(U, capacity)``; no bisection and
   no repeated reachability searches are ever required, so none exist here.

All functions are exact, allocation-bounded by the input relation, and free
of data-dependent host control flow.
"""

from __future__ import annotations

from typing import NamedTuple

import torch


class PackedLocalCausalCones(NamedTuple):
    """Per-row L-layer cone starts beside their packed search coordinates."""

    cone_starts: torch.Tensor
    document_ids: torch.Tensor
    logical_positions: torch.Tensor


def local_causal_predecessor_starts(
    document_ids: torch.Tensor,
    logical_positions: torch.Tensor,
    *,
    local_window: int,
) -> torch.Tensor:
    """Physical index of each row's first same-document one-layer predecessor."""

    document_count = int(document_ids.max()) + 1 if document_ids.numel() else 0
    position_extents = (
        logical_positions.new_zeros(document_count)
        .scatter_reduce(
            0,
            document_ids,
            logical_positions,
            reduce="amax",
            include_self=True,
        )
        .add(1)
    )
    position_bases = torch.cat(
        (position_extents.new_zeros(1), position_extents.cumsum(0))
    )
    packed = logical_positions + position_bases.index_select(0, document_ids)
    return torch.searchsorted(
        packed,
        torch.maximum(
            packed - (local_window - 1),
            position_bases.index_select(0, document_ids),
        ),
    )


def local_causal_cone_starts(
    document_ids: torch.Tensor,
    logical_positions: torch.Tensor,
    *,
    layer_count: int,
    local_window: int,
) -> torch.Tensor:
    """L-layer cone start for every physical row: ``p1`` composed L times."""

    starts = local_causal_predecessor_starts(
        document_ids,
        logical_positions,
        local_window=local_window,
    )
    cone = torch.arange(
        starts.shape[0],
        dtype=torch.int64,
        device=starts.device,
    )
    for _layer in range(layer_count):
        cone = starts.index_select(0, cone)
    return cone


def prefix_union_sizes(
    cone_starts: torch.Tensor,
    owned_physical_positions: torch.Tensor,
) -> torch.Tensor:
    """Union cardinality of the first k owned cones, for every prefix k.

    ``owned_physical_positions`` must be strictly increasing; cone starts are
    gathered per owned row and are monotone by construction.
    """

    owned_cone_starts = cone_starts.index_select(0, owned_physical_positions)
    previous_owned = torch.cat(
        (
            owned_physical_positions.new_full((1,), -1),
            owned_physical_positions[:-1],
        )
    )
    contributions = owned_physical_positions - torch.maximum(
        owned_cone_starts - 1,
        previous_owned,
    )
    return contributions.cumsum(0)


def capacity_prefix_cut(
    union_sizes: torch.Tensor,
    physical_row_capacity: int,
) -> int:
    """Largest owned-prefix length whose cone union fits the capacity."""

    return int(
        torch.searchsorted(
            union_sizes,
            union_sizes.new_tensor(physical_row_capacity),
            right=True,
        )
    )


def union_rows(
    cone_starts: torch.Tensor,
    owned_physical_positions: torch.Tensor,
) -> torch.Tensor:
    """Sorted physical rows in the union of the owned rows' cones."""

    match owned_physical_positions.shape[0]:
        case 0:
            return owned_physical_positions
        case _:
            pass
    owned_cone_starts = cone_starts.index_select(0, owned_physical_positions)
    previous_owned = torch.cat(
        (
            owned_physical_positions.new_full((1,), -1),
            owned_physical_positions[:-1],
        )
    )
    run_start_mask = owned_cone_starts.gt(previous_owned + 1)
    run_start_mask[0] = True
    run_ordinals = torch.nonzero(run_start_mask).flatten()
    run_starts = owned_cone_starts.index_select(0, run_ordinals)
    run_stops = torch.cat(
        (
            owned_physical_positions.index_select(0, run_ordinals[1:] - 1),
            owned_physical_positions[-1:],
        )
    )
    run_lengths = run_stops - run_starts + 1
    run_offsets = torch.cat(
        (
            run_lengths.new_zeros(1),
            run_lengths.cumsum(0)[:-1],
        )
    )
    within = torch.arange(
        int(run_lengths.sum()),
        dtype=torch.int64,
        device=cone_starts.device,
    ) - torch.repeat_interleave(run_offsets, run_lengths)
    return torch.repeat_interleave(run_starts, run_lengths) + within


def local_causal_reachable_rows(
    document_ids: torch.Tensor,
    logical_positions: torch.Tensor,
    owned_physical_positions: torch.Tensor,
    *,
    layer_count: int,
    local_window: int,
) -> torch.Tensor:
    """Physical present rows that can reach the owned rows through the stack."""

    return union_rows(
        local_causal_cone_starts(
            document_ids,
            logical_positions,
            layer_count=layer_count,
            local_window=local_window,
        ),
        owned_physical_positions,
    )


def maximal_capacity_partition(
    cone_starts: torch.Tensor,
    owned_physical_positions: torch.Tensor,
    *,
    physical_row_capacity: int,
    charge_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy maximal partition of owned rows under the cone-union capacity.

    Returns (starts, stops) ordinal pairs into ``owned_physical_positions``.
    ``charge_offsets``, when given, adds a per-prefix extra charge (already
    cumulative within the whole owned relation) to the union size — the
    epsilon-ZTC spans charge their candidate rows on top of the deep cone.
    Raises when a single owned row cannot fit, naming its exact cone size.
    """

    starts: list[int] = []
    stops: list[int] = []
    ordinal = 0
    owned_count = owned_physical_positions.shape[0]
    while ordinal < owned_count:
        window = owned_physical_positions[ordinal:]
        union_sizes = prefix_union_sizes(cone_starts, window)
        match charge_offsets:
            case None:
                charged = union_sizes
            case _:
                extra = (
                    charge_offsets[ordinal:]
                    - (
                        charge_offsets[ordinal - 1]
                        if ordinal
                        else charge_offsets.new_zeros(())
                    )
                )
                charged = union_sizes + extra
        admitted = capacity_prefix_cut(charged, physical_row_capacity)
        match admitted:
            case 0:
                raise ValueError(
                    "physical row capacity cannot own a new row after exact "
                    "present-row causal reachability: capacity="
                    f"{physical_row_capacity}, required="
                    f"{int(charged[0])}"
                )
            case _:
                pass
        starts.append(ordinal)
        stops.append(ordinal + admitted)
        ordinal += admitted
    device = owned_physical_positions.device
    return (
        torch.tensor(starts, dtype=torch.int64, device=device),
        torch.tensor(stops, dtype=torch.int64, device=device),
    )


__all__ = [
    "PackedLocalCausalCones",
    "capacity_prefix_cut",
    "local_causal_cone_starts",
    "local_causal_predecessor_starts",
    "local_causal_reachable_rows",
    "maximal_capacity_partition",
    "prefix_union_sizes",
    "union_rows",
]
