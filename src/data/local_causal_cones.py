"""Compiled exact causal covers for packed ragged logical layouts.

Every present row has one monotone L-layer cone start. A sorted request
relation then contributes nonoverlapping intervals, so capacity cuts and the
packed dependency relation follow from prefix sums and searchsorted. No model
state or field value participates in schedule compilation.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .source_sampling import (
    exclusive_prefix_offsets,
    packed_owner_ids,
    packed_owner_local_positions,
)


class CausalLayout(NamedTuple):
    """One immutable packed logical relation and its composed cone starts."""

    document_ids: torch.Tensor
    document_offsets: torch.Tensor
    logical_positions: torch.Tensor
    cone_starts: torch.Tensor


class CausalSchedule(NamedTuple):
    """Capacity covers and their precompiled exact input/output relation."""

    layout: CausalLayout
    input_physical_positions: torch.Tensor
    output_physical_positions: torch.Tensor
    output_input_positions: torch.Tensor
    span_bounds: tuple[tuple[int, int, int, int, int, int], ...]


def prepare_causal_layout(
    document_ids: torch.Tensor,
    document_offsets: torch.Tensor,
    logical_positions: torch.Tensor,
    *,
    layer_count: int,
    local_window: int,
) -> CausalLayout:
    """Compose the local predecessor map once for one logical layout."""

    document_count = document_offsets.shape[0] - 1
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
    position_bases = exclusive_prefix_offsets(position_extents)
    packed_positions = logical_positions + position_bases.index_select(
        0,
        document_ids,
    )
    predecessor_starts = torch.searchsorted(
        packed_positions,
        torch.maximum(
            packed_positions - (local_window - 1),
            position_bases.index_select(0, document_ids),
        ),
    )
    cone_starts = torch.arange(
        predecessor_starts.shape[0],
        dtype=torch.int64,
        device=predecessor_starts.device,
    )
    for _layer in range(layer_count):
        cone_starts = predecessor_starts.index_select(0, cone_starts)
    return CausalLayout(
        document_ids,
        document_offsets,
        logical_positions,
        cone_starts,
    )


def prepare_causal_schedule(
    layout: CausalLayout,
    request_end_positions: torch.Tensor,
    dependency_start_positions: torch.Tensor,
    output_start_positions: torch.Tensor,
    request_group_offsets: torch.Tensor,
    additional_charge_offsets: torch.Tensor,
    *,
    physical_row_capacity: int,
    maximum_requests_per_span: int,
) -> CausalSchedule:
    """Compile maximal covers and exact input/output rows in tensor passes.

    A request owns the physical interval ending at ``request_end_positions``.
    Its dependency interval starts at ``dependency_start_positions`` and the
    output interval starts at ``output_start_positions``. Ordinary execution
    makes both intervals end at one owned row. Epsilon execution requests a
    dense key interval and charges its aligned candidate rows through
    ``additional_charge_offsets``. ``request_group_offsets`` names boundaries
    no physical cover may cross.
    """

    request_count = request_end_positions.shape[0]
    match request_count:
        case 0:
            empty = request_end_positions.new_empty(0)
            return CausalSchedule(
                layout,
                empty,
                empty,
                empty,
                (),
            )
        case _:
            pass
    request_ordinals = torch.arange(
        request_count,
        dtype=torch.int64,
        device=request_end_positions.device,
    )
    previous_request_ends = torch.cat((
        request_end_positions.new_full((1,), -1),
        request_end_positions[:-1],
    ))
    dependency_continuation_starts = torch.maximum(
        dependency_start_positions,
        previous_request_ends + 1,
    )
    dependency_continuation_lengths = (
        request_end_positions - dependency_continuation_starts + 1
    )
    continuation_prefix = dependency_continuation_lengths.cumsum(0)
    first_lengths = request_end_positions - dependency_start_positions + 1
    end_charge = continuation_prefix + additional_charge_offsets[1:]
    stop_thresholds = (
        continuation_prefix
        + additional_charge_offsets[:-1]
        + physical_row_capacity
        - first_lengths
    )
    capacity_stops = torch.searchsorted(
        end_charge,
        stop_thresholds,
        right=True,
    )
    request_group_ids = packed_owner_ids(request_group_offsets)
    group_limits = request_group_offsets.index_select(
        0,
        request_group_ids + 1,
    )
    candidate_stops = torch.minimum(
        torch.minimum(capacity_stops, group_limits),
        request_ordinals + maximum_requests_per_span,
    )
    cannot_fit = candidate_stops <= request_ordinals
    candidate_stops = torch.where(
        cannot_fit,
        request_ordinals + 1,
        candidate_stops,
    )

    group_count = request_group_offsets.shape[0] - 1
    group_sentinels = request_count + request_group_ids
    finished = candidate_stops.ge(group_limits)
    candidate_successors = torch.where(
        finished,
        group_sentinels,
        candidate_stops,
    )
    sentinel_positions = torch.arange(
        request_count,
        request_count + group_count,
        dtype=torch.int64,
        device=request_end_positions.device,
    )
    successors = torch.cat((candidate_successors, sentinel_positions))
    reachable = torch.zeros_like(successors, dtype=torch.bool)
    nonempty_group_starts = request_group_offsets[:-1][
        request_group_offsets.diff() > 0
    ]
    reachable.index_fill_(0, nonempty_group_starts, True)
    jumps = successors
    for _level in range((request_count + 1).bit_length()):
        propagated = torch.zeros_like(successors)
        propagated.index_add_(0, jumps, reachable.to(torch.int64))
        reachable |= propagated > 0
        jumps = jumps.index_select(0, jumps)

    span_starts = torch.nonzero(reachable[:request_count]).flatten()
    span_stops = candidate_stops.index_select(0, span_starts)
    # Every reachable nonterminal start points to its selected stop, and every
    # group stop is the next nonempty group's start. Thus ordered reachable
    # starts are exactly preceding stops and this concatenation is valid CSR.
    span_request_offsets = torch.cat((span_starts, span_stops[-1:]))
    span_ids = packed_owner_ids(span_request_offsets)
    span_first_ordinals = span_request_offsets[:-1].index_select(0, span_ids)

    input_starts = torch.where(
        request_ordinals == span_first_ordinals,
        dependency_start_positions,
        dependency_continuation_starts,
    )
    input_lengths = request_end_positions - input_starts + 1
    request_input_offsets = exclusive_prefix_offsets(input_lengths)
    input_owner_ids = packed_owner_ids(request_input_offsets)
    input_local_positions = packed_owner_local_positions(
        request_input_offsets,
        input_owner_ids,
    )
    input_physical_positions = input_starts.index_select(
        0,
        input_owner_ids,
    ) + input_local_positions
    span_input_offsets = request_input_offsets.index_select(
        0,
        span_request_offsets,
    )

    output_continuation_starts = torch.maximum(
        output_start_positions,
        previous_request_ends + 1,
    )
    output_starts = torch.where(
        request_ordinals == span_first_ordinals,
        output_start_positions,
        output_continuation_starts,
    )
    output_lengths = request_end_positions - output_starts + 1
    request_output_offsets = exclusive_prefix_offsets(output_lengths)
    output_owner_ids = packed_owner_ids(request_output_offsets)
    output_local_positions = packed_owner_local_positions(
        request_output_offsets,
        output_owner_ids,
    )
    output_physical_positions = output_starts.index_select(
        0,
        output_owner_ids,
    ) + output_local_positions
    span_output_offsets = request_output_offsets.index_select(
        0,
        span_request_offsets,
    )
    input_span_ids = packed_owner_ids(span_input_offsets)
    output_span_ids = packed_owner_ids(span_output_offsets)
    relation_stride = layout.logical_positions.shape[0] + 1
    input_keys = input_span_ids * relation_stride + input_physical_positions
    output_keys = output_span_ids * relation_stride + output_physical_positions
    output_input_positions = (
        torch.searchsorted(input_keys, output_keys)
        - span_input_offsets.index_select(0, output_span_ids)
    )
    span_physical_row_counts = (
        span_input_offsets.diff()
        + additional_charge_offsets.index_select(
            0,
            span_request_offsets[1:],
        )
        - additional_charge_offsets.index_select(
            0,
            span_request_offsets[:-1],
        )
    )
    dispatch = torch.stack((
        span_request_offsets[:-1],
        span_request_offsets[1:],
        span_input_offsets[:-1],
        span_input_offsets[1:],
        span_output_offsets[:-1],
        span_output_offsets[1:],
        span_physical_row_counts,
    ), dim=1).detach().to(device="cpu").tolist()
    span_bounds = []
    for (
        request_start,
        request_stop,
        input_start,
        input_stop,
        output_start,
        output_stop,
        physical_row_count,
    ) in dispatch:
        if physical_row_count > physical_row_capacity:
            raise ValueError(
                "one causal request and its exact dependency charge "
                "exceed the configured physical capacity: required="
                f"{physical_row_count}, capacity={physical_row_capacity}"
            )
        span_bounds.append((
            request_start,
            request_stop,
            input_start,
            input_stop,
            output_start,
            output_stop,
        ))
    return CausalSchedule(
        layout,
        input_physical_positions,
        output_physical_positions,
        output_input_positions,
        tuple(span_bounds),
    )


__all__ = [
    "CausalLayout",
    "CausalSchedule",
    "prepare_causal_layout",
    "prepare_causal_schedule",
]
