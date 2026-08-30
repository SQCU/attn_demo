"""THE one (T, R) declared-document analysis/synthesis functional.

A document is a declaration: ``R`` ordered support axes with finite extents,
of which the leading ``T`` are temporal, plus declared operands (per-temporal
window extents, chirp-rate table, per-temporal causal-epoch extents, boundary
law).  Nothing else — no source kind, tensor statistic, or address value —
selects behavior anywhere in this module.

Per-axis basis law (2026-08-28 user directive): temporal axes are
chirp-modulated orthonormal Fourier — each temporal axis is framed into
non-overlapping windows (zero extension on the terminal partial window),
chirp-demodulated per frame by the declared round-robin rate law, and
transformed by the unitary FFT, so the document lattice gains one frame axis
and one frequency axis per temporal axis.  Atemporal axes are full-depth
bounded orthonormal Haar wavelets.  Both are realized by ONE unitary
butterfly pyramid over the declared lattice on the schedule produced by
``dyadic_product_schedule``: the across-frame fold of already-transformed
spectra is the FFT recursion (longer-support chirp-Fourier parents), the
frequency- and spatial-axis folds are the wavelet pyramid.  Refinement stages
are therefore the JOINT enclosure ladder over every declared axis — there is
no dense flat within-block spectrum at stage 0
(docs/production-boundary-diagnosis-2026-08-29.md finding 7).

Roots follow the causal-epoch convention generalized from the audio emission:
one root per epoch tuple over the temporal frame axes, with ragged temporal
precedence keys ``(epoch + 1) * epoch_extent * window_extent`` per temporal
axis (the empty product when ``T = 0``).  Refinement coordinates are the
pyramid's absolute stage-lattice coordinates — the bit-masked stage-lattice
convention generalized from the 2-axis haar source to all declared axes.
Task addresses are (root ordinal, emission slot): the two relations are
declared separately and never inferred from one another.

Everything coefficient-bearing flows through the one shared lowerer
(``lower_declared_chirplet_documents``) with a literal
``refinement_schedule_event_rows`` relation; stages exist only as the
schedule's own ``stage_event_offsets`` groupings.  Synthesis is the exact
dual, replayed entirely from transmitted geometry records.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .basis_refinement_graph import refinement_graph
from .basis_rows import (
    PackedBasisRefinementGraph,
    PackedBasisRows,
    document_coefficient_row_l2_rms,
    live_row_energy,
)
from .chirplet_source_documents import (
    ExplicitChirpletCoefficientDocuments,
    PackedGeometryPayloadRows,
    lower_declared_chirplet_documents,
)
from .product_refinement import (
    PackedCausalRootSpans,
    ProductRefinementIndex,
    dyadic_product_schedule,
    mixed_radix_coordinates,
    refinement_schedule_event_rows,
    source_order_values,
)
from .source_sampling import exclusive_prefix_offsets
from .wavelets import butterfly_fold, butterfly_unfold


DECLARED_DOCUMENT_FUNCTIONAL_RECORD = 7300
DECLARED_TEMPORAL_WINDOW_RECORD = 7301
DECLARED_CHIRP_RATE_RECORD = 7302

ZERO_EXTENSION_BOUNDARY_IDENTIFIER = 1
PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER = 2
BOUNDED_SPATIAL_BOUNDARY_IDENTIFIER = 0

CHIRP_RATE_Q16_DENOMINATOR = 1 << 16
SUPPORT_RMS_LOG2_Q16_DENOMINATOR = 1 << 16

DECLARED_ROOT_ORDINAL_ADDRESS_COLUMN = 0
DECLARED_EMISSION_SLOT_ADDRESS_COLUMN = 1
DECLARED_DOCUMENT_ADDRESS_COLUMN_COUNT = 2

_SOURCE_RECORD_WIDTH = 8


class PackedDeclaredFieldDocuments(NamedTuple):
    """Ragged declared documents: sampled fields plus their declarations.

    ``values`` is ``[total_samples, channel_capacity]`` with row-major sample
    order over each document's declared axis extents; ``channel_counts``
    names the live codomain prefix per document.  ``axis_extent_values`` /
    ``axis_extent_offsets`` are the ragged per-document field extents whose
    leading ``temporal_axis_counts[d]`` axes are temporal.  Window extents
    and causal-epoch (root) extents share ``temporal_operand_offsets`` with
    one entry per temporal axis; ``chirp_rate_q16_values`` is each document's
    declared chirp-rate table in Q16 cycles per window.
    """

    values: torch.Tensor
    document_offsets: torch.Tensor
    channel_counts: torch.Tensor
    axis_extent_values: torch.Tensor
    axis_extent_offsets: torch.Tensor
    temporal_axis_counts: torch.Tensor
    window_extent_values: torch.Tensor
    root_extent_values: torch.Tensor
    temporal_operand_offsets: torch.Tensor
    chirp_rate_q16_values: torch.Tensor
    chirp_rate_offsets: torch.Tensor


class AnalyzedDeclaredDocuments(NamedTuple):
    """Complete serialized rows, geometry, index, and the intrinsic graph."""

    rows: PackedBasisRows
    geometry: PackedIntegerDescriptorRows
    refinement_index: ProductRefinementIndex
    intrinsic_graph: PackedBasisRefinementGraph
    support_rms: torch.Tensor
    coefficient_energy: torch.Tensor
    serialized_input_row_positions: torch.Tensor


class PackedDeclaredFieldSynthesis(NamedTuple):
    """Exact-dual sampled fields recovered from transmitted rows/geometry."""

    values: torch.Tensor
    document_offsets: torch.Tensor
    channel_counts: torch.Tensor
    axis_extent_values: torch.Tensor
    axis_extent_offsets: torch.Tensor


class RecoveredDeclaredDocumentFunctional(NamedTuple):
    """Every synthesis operand decoded from geometry records alone."""

    temporal_axis_counts: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    boundary_identifiers: torch.Tensor
    lattice_extent_values: torch.Tensor
    schedule_extent_values: torch.Tensor
    axis_document_offsets: torch.Tensor
    window_extent_values: torch.Tensor
    temporal_extent_values: torch.Tensor
    epoch_extent_values: torch.Tensor
    temporal_operand_offsets: torch.Tensor
    chirp_rate_q16_values: torch.Tensor
    chirp_rate_offsets: torch.Tensor


def _pyramid_stage_extents(
    root_extents: torch.Tensor,
    declared_widths: list[int],
    axis_offsets: torch.Tensor,
) -> list[list[tuple[int, int]]]:
    """Per-stage prefix-lattice extents for one bounded root lattice.

    Digit widths come from the DECLARED per-axis root extents (the
    schedule's own widths); ``root_extents`` are this root's effective
    occupied extents (a ragged temporal tail root may be smaller). Stage
    ``s`` extent per axis is the declared-schedule prefix lattice of the
    occupied coordinate range: ``floor((E_eff - 1) / 2**(d - s)) + 1`` —
    so pyramid stages and schedule stages are the same coordinate even
    for tail roots whose effective bit-length is below the declared one.
    """

    extents = [int(value) for value in root_extents]
    offsets = [int(value) for value in axis_offsets]
    widths = [int(value) for value in declared_widths]
    stage_count = max(widths) if widths else 0
    lattices: list[list[tuple[int, int]]] = []
    for stage in range(stage_count + 1):
        row: list[tuple[int, int]] = []
        for extent, width, offset in zip(extents, widths, offsets):
            if stage < width:
                shift = width - stage
                first = offset >> shift
                last = (offset + extent - 1) >> shift
                row.append((first, last - first + 1))
            else:
                row.append((offset, extent))
        lattices.append(row)
    return lattices


def _pyramid_branch_orientations(
    child_lattice: list[tuple[int, int]],
    parent_lattice: list[tuple[int, int]],
) -> list[tuple[int, ...]]:
    """Ordered nonzero orientation tuples for one fold, paired axes only."""

    pairable = []
    for (child_first, child_count), (parent_first, parent_count) in zip(
        child_lattice, parent_lattice
    ):
        head = child_first & 1
        pairs = (child_count - head) // 2
        pairable.append(
            1
            if (child_count, child_first) != (parent_count, parent_first)
            and pairs > 0
            else 0
        )
    orientations: list[tuple[int, ...]] = []
    count = 1
    for axis_pairable in pairable:
        count *= 1 + axis_pairable
    for ordinal in range(count):
        digits = []
        remaining = ordinal
        for axis_pairable in reversed(pairable):
            base = 1 + axis_pairable
            digits.append(remaining % base)
            remaining //= base
        orientation = tuple(reversed(digits))
        if any(orientation):
            orientations.append(orientation)
    return orientations


def _axis_fold_split(child_first: int, child_count: int) -> tuple[int, int, int]:
    """(head singleton, pair count, tail singleton) for one axis fold."""

    head = child_first & 1
    pairs = (child_count - head) // 2
    tail = child_count - head - 2 * pairs
    return head, pairs, tail


def _pyramid_forward(
    root_tensor: torch.Tensor,
    root_extents: torch.Tensor,
    declared_widths: list[int],
    axis_offsets: torch.Tensor,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Fold one occupied lattice into the unitary butterfly pyramid.

    The lattice occupies absolute coordinates ``[offset, offset+extent)``
    per axis on the declared prefix schedule; head or tail elements without
    a butterfly partner pass through as smooth singletons, so ragged tails
    fold digit-aligned with zero padding and zero fake atoms.  Returns
    emission-order values, stages, and ABSOLUTE stage-lattice coordinates.
    Unitary; inverse is `_pyramid_inverse`.
    """

    stage_lattices = _pyramid_stage_extents(
        root_extents, declared_widths, axis_offsets
    )
    stage_count = len(stage_lattices) - 1
    rank = root_extents.shape[0]
    trailing = root_tensor.shape[rank:]
    device = root_tensor.device
    current = root_tensor
    emitted: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    for stage in range(stage_count, 0, -1):
        child_lattice = stage_lattices[stage]
        parent_lattice = stage_lattices[stage - 1]
        branches: dict[tuple[int, ...], torch.Tensor] = {(): current}
        for axis in range(rank):
            child_first, child_count = child_lattice[axis]
            parent_first, parent_count = parent_lattice[axis]
            active = (child_count, child_first) != (parent_count, parent_first)
            folded: dict[tuple[int, ...], torch.Tensor] = {}
            for orientation, tensor in branches.items():
                if not active:
                    folded[orientation + (0,)] = tensor
                    continue
                head, pairs, tail = _axis_fold_split(child_first, child_count)
                head_part = tensor.narrow(axis, 0, head)
                even = tensor.narrow(axis, head, 2 * pairs)[
                    (slice(None),) * axis + (slice(0, None, 2),)
                ]
                odd = tensor.narrow(axis, head, 2 * pairs)[
                    (slice(None),) * axis + (slice(1, None, 2),)
                ]
                tail_part = tensor.narrow(axis, head + 2 * pairs, tail)
                smooth_pairs, detail = butterfly_fold(even, odd)
                folded[orientation + (0,)] = torch.cat(
                    (head_part, smooth_pairs, tail_part), dim=axis
                )
                if pairs:
                    folded[orientation + (1,)] = detail
            branches = folded
        current = branches[(0,) * rank]
        for orientation in _pyramid_branch_orientations(
            child_lattice, parent_lattice
        ):
            tensor = branches.get(orientation)
            if tensor is None:
                continue
            axis_coordinates = []
            for axis in range(rank):
                child_first, child_count = child_lattice[axis]
                parent_first, parent_count = parent_lattice[axis]
                active = (child_count, child_first) != (
                    parent_count,
                    parent_first,
                )
                if not active:
                    axis_coordinates.append(
                        child_first
                        + torch.arange(
                            child_count, dtype=torch.int64, device=device
                        )
                    )
                    continue
                head, pairs, tail = _axis_fold_split(child_first, child_count)
                if orientation[axis]:
                    axis_coordinates.append(
                        child_first
                        + head
                        + 1
                        + 2
                        * torch.arange(
                            pairs, dtype=torch.int64, device=device
                        )
                    )
                else:
                    coordinate_parts = []
                    if head:
                        coordinate_parts.append(
                            torch.tensor(
                                [child_first],
                                dtype=torch.int64,
                                device=device,
                            )
                        )
                    coordinate_parts.append(
                        child_first
                        + head
                        + 2
                        * torch.arange(
                            pairs, dtype=torch.int64, device=device
                        )
                    )
                    if tail:
                        coordinate_parts.append(
                            torch.tensor(
                                [child_first + child_count - 1],
                                dtype=torch.int64,
                                device=device,
                            )
                        )
                    axis_coordinates.append(torch.cat(coordinate_parts))
            grids = torch.meshgrid(*axis_coordinates, indexing="ij")
            coordinates = torch.stack(
                tuple(grid.reshape(-1) for grid in grids), dim=1
            )
            emitted.append(
                (stage, tensor.reshape(-1, *trailing), coordinates)
            )
    root_count = 1
    for _, count in stage_lattices[0]:
        root_count *= count
    root_coordinate_axes = [
        first
        + torch.arange(count, dtype=torch.int64, device=device)
        for first, count in stage_lattices[0]
    ]
    root_grids = torch.meshgrid(*root_coordinate_axes, indexing="ij")
    values = [current.reshape(-1, *trailing)]
    stages = [
        torch.zeros(root_count, dtype=torch.int64, device=device)
    ]
    coordinates_list = [
        torch.stack(tuple(grid.reshape(-1) for grid in root_grids), dim=1)
    ]
    for stage, tensor, coordinates in sorted(
        emitted, key=lambda item: item[0]
    ):
        values.append(tensor)
        stages.append(
            torch.full(
                (tensor.shape[0],),
                stage,
                dtype=torch.int64,
                device=device,
            )
        )
        coordinates_list.append(coordinates)
    return values, stages, coordinates_list


def _pyramid_inverse(
    slot_values: torch.Tensor,
    root_extents: torch.Tensor,
    declared_widths: list[int],
    axis_offsets: torch.Tensor,
) -> torch.Tensor:
    """Invert `_pyramid_forward` from emission-order slot values."""

    stage_lattices = _pyramid_stage_extents(
        root_extents, declared_widths, axis_offsets
    )
    stage_count = len(stage_lattices) - 1
    rank = root_extents.shape[0]
    trailing = slot_values.shape[1:]
    root_count = 1
    for _, count in stage_lattices[0]:
        root_count *= count
    current = slot_values[0:root_count].reshape(
        *[count for _, count in stage_lattices[0]], *trailing
    )
    per_stage: dict[int, list[tuple[tuple[int, ...], tuple[int, ...]]]] = {}
    for stage in range(stage_count, 0, -1):
        child_lattice = stage_lattices[stage]
        parent_lattice = stage_lattices[stage - 1]
        per_stage[stage] = []
        for orientation in _pyramid_branch_orientations(
            child_lattice, parent_lattice
        ):
            shape = []
            for axis in range(rank):
                child_first, child_count = child_lattice[axis]
                parent_first, parent_count = parent_lattice[axis]
                active = (child_count, child_first) != (
                    parent_count,
                    parent_first,
                )
                if orientation[axis]:
                    _, pairs, _ = _axis_fold_split(child_first, child_count)
                    shape.append(pairs)
                elif active:
                    shape.append(parent_count)
                else:
                    shape.append(child_count)
            count = 1
            for value in shape:
                count *= value
            if count:
                per_stage[stage].append((orientation, tuple(shape)))
    cursor = root_count
    slices: dict[tuple[int, tuple[int, ...]], torch.Tensor] = {}
    for stage in range(1, stage_count + 1):
        for orientation, shape in per_stage[stage]:
            count = 1
            for value in shape:
                count *= value
            slices[(stage, orientation)] = slot_values[
                cursor : cursor + count
            ].reshape(*shape, *trailing)
            cursor += count
    for stage in range(1, stage_count + 1):
        child_lattice = stage_lattices[stage]
        parent_lattice = stage_lattices[stage - 1]
        branches: dict[tuple[int, ...], torch.Tensor] = {
            (0,) * rank: current
        }
        for orientation, shape in per_stage[stage]:
            branches[orientation] = slices[(stage, orientation)]
        for axis in range(rank - 1, -1, -1):
            child_first, child_count = child_lattice[axis]
            parent_first, parent_count = parent_lattice[axis]
            active = (child_count, child_first) != (parent_count, parent_first)
            unfolded: dict[tuple[int, ...], list] = {}
            for orientation, tensor in branches.items():
                key = orientation[:axis]
                digit = orientation[axis]
                pair = unfolded.setdefault(key, [None, None])
                pair[digit] = tensor
            merged: dict[tuple[int, ...], torch.Tensor] = {}
            for key, (smooth, detail) in unfolded.items():
                if not active:
                    merged[key] = smooth
                    continue
                head, pairs, tail = _axis_fold_split(child_first, child_count)
                head_part = smooth.narrow(axis, 0, head)
                smooth_pairs = smooth.narrow(axis, head, pairs)
                tail_part = smooth.narrow(axis, head + pairs, tail)
                if detail is None:
                    detail = torch.zeros_like(smooth_pairs)
                even, odd = butterfly_unfold(smooth_pairs, detail)
                child_shape = list(even.shape)
                child_shape[axis] = pairs * 2
                interleaved = torch.stack(
                    (even, odd), dim=axis + 1
                ).reshape(child_shape)
                merged[key] = torch.cat(
                    (head_part, interleaved, tail_part), dim=axis
                )
            branches = merged
        current = branches[()]
    return current


def _frame_chirp_modulation(
    frame_count: int,
    window_extent: int,
    chirp_rates_q16: torch.Tensor,
    phase_sign: float,
    device: torch.device,
) -> torch.Tensor:
    """Per-frame unit-modulus chirp phase under the round-robin rate law.

    Frame ``f`` carries the declared rate at ordinal ``f mod rate_count``
    (an empty table means zero rate everywhere); the local coordinate is
    ``u = (n + 1/2)/window - 1/2`` and the phase is ``rate * u**2`` cycles.
    """

    positions = (
        torch.arange(window_extent, dtype=torch.float32, device=device) + 0.5
    ) / float(window_extent) - 0.5
    match int(chirp_rates_q16.shape[0]):
        case 0:
            rates = torch.zeros(
                frame_count,
                dtype=torch.float32,
                device=device,
            )
        case rate_count:
            ordinals = torch.remainder(
                torch.arange(frame_count, dtype=torch.int64, device=device),
                rate_count,
            )
            rates = chirp_rates_q16.to(device=device).index_select(
                0,
                ordinals,
            ).to(torch.float32) / float(CHIRP_RATE_Q16_DENOMINATOR)
    phase = rates[:, None] * positions.square()[None, :]
    return torch.polar(
        torch.ones_like(phase),
        phase_sign * 2.0 * math.pi * phase,
    )


def _analyzed_document_grid(
    field: torch.Tensor,
    temporal_axis_count: int,
    window_extents: list[int],
    chirp_rates_q16: torch.Tensor,
) -> torch.Tensor:
    """Frame every temporal axis into chirp-Fourier windows.

    Input is ``[*extents, channel_capacity]``; output is the declared
    document lattice ``[frames.., frequencies.., atemporal.., channels]``
    (complex when ``T > 0``, the untouched real field when ``T = 0``).
    """

    match temporal_axis_count:
        case 0:
            return field
        case _:
            pass
    work = field.to(torch.complex64)
    for axis, window_extent in enumerate(window_extents):
        extent = int(work.shape[axis])
        frame_count = (extent + window_extent - 1) // window_extent
        padded_extent = frame_count * window_extent
        if padded_extent != extent:
            tail = torch.zeros(
                work.shape[:axis]
                + (padded_extent - extent,)
                + work.shape[axis + 1 :],
                dtype=work.dtype,
                device=work.device,
            )
            work = torch.cat((work, tail), dim=axis)
        work = work.reshape(
            work.shape[:axis]
            + (frame_count, window_extent)
            + work.shape[axis + 1 :]
        )
        modulation = _frame_chirp_modulation(
            frame_count,
            window_extent,
            chirp_rates_q16,
            -1.0,
            work.device,
        )
        broadcast_shape = [1] * work.dim()
        broadcast_shape[axis] = frame_count
        broadcast_shape[axis + 1] = window_extent
        work = work * modulation.reshape(broadcast_shape)
        work = torch.fft.fftshift(
            torch.fft.fft(work, dim=axis + 1, norm="ortho"),
            dim=axis + 1,
        )
        work = work.movedim(axis + 1, work.dim() - 2)
    field_rank = field.dim() - 1
    order = (
        tuple(range(temporal_axis_count))
        + tuple(range(field_rank, field_rank + temporal_axis_count))
        + tuple(range(temporal_axis_count, field_rank))
        + (field_rank + temporal_axis_count,)
    )
    return work.permute(order)


def _synthesized_document_field(
    grid: torch.Tensor,
    temporal_axis_count: int,
    window_extents: list[int],
    temporal_extents: list[int],
    chirp_rates_q16: torch.Tensor,
) -> torch.Tensor:
    """Exact dual of `_analyzed_document_grid` (crop replays zero extension)."""

    match temporal_axis_count:
        case 0:
            return grid
        case _:
            pass
    axis_count = grid.dim() - 1
    order = (
        tuple(range(temporal_axis_count))
        + tuple(range(2 * temporal_axis_count, axis_count))
        + tuple(range(temporal_axis_count, 2 * temporal_axis_count))
        + (axis_count,)
    )
    work = grid.permute(order)
    for axis in reversed(range(temporal_axis_count)):
        window_extent = window_extents[axis]
        work = work.movedim(work.dim() - 2, axis + 1)
        work = torch.fft.ifft(
            torch.fft.ifftshift(work, dim=axis + 1),
            dim=axis + 1,
            norm="ortho",
        )
        frame_count = int(work.shape[axis])
        modulation = _frame_chirp_modulation(
            frame_count,
            window_extent,
            chirp_rates_q16,
            1.0,
            work.device,
        )
        broadcast_shape = [1] * work.dim()
        broadcast_shape[axis] = frame_count
        broadcast_shape[axis + 1] = window_extent
        work = work * modulation.reshape(broadcast_shape)
        work = work.reshape(
            work.shape[:axis]
            + (frame_count * window_extent,)
            + work.shape[axis + 2 :]
        )
        work = work.narrow(axis, 0, temporal_extents[axis])
    return work.real


def _epoch_coordinates(
    root_count: int,
    epoch_grid: list[int],
    device: torch.device,
) -> torch.Tensor:
    match len(epoch_grid):
        case 0:
            return torch.zeros(1, 0, dtype=torch.int64, device=device)
        case _:
            return mixed_radix_coordinates(
                torch.arange(root_count, dtype=torch.int64, device=device),
                torch.tensor(epoch_grid, dtype=torch.int64, device=device),
            )


def _root_occupied_extents(
    epoch: torch.Tensor,
    epoch_extents: list[int],
    frame_extents: list[int],
    trailing_extents: list[int],
) -> list[int]:
    return [
        min(
            epoch_extents[axis],
            frame_extents[axis] - int(epoch[axis]) * epoch_extents[axis],
        )
        for axis in range(len(epoch_extents))
    ] + trailing_extents


def analyze_declared_documents(
    fields: PackedDeclaredFieldDocuments,
    *,
    boundary_law: str = "zero_extension_v1",
    support_rms_law: str = "document_coefficient_row_l2_rms_v1",
    descriptor_width: int = geometry_schema.BASIS_GEOMETRY_MINIMUM_DESCRIPTOR_WIDTH,
) -> AnalyzedDeclaredDocuments:
    """Apply the one declared-document functional and lower every document.

    Selection of the per-axis basis family is ONLY the declared temporal
    axis count; the same functional serves every ``(T, R)``.  No coefficient
    is removed during analysis.
    """

    match boundary_law:
        case "zero_extension_v1":
            pass
        case unsupported:
            raise TypeError(
                f"unsupported declared-document boundary law {unsupported!r}"
            )
    match support_rms_law:
        case "document_coefficient_row_l2_rms_v1":
            pass
        case unsupported:
            raise TypeError(
                f"unsupported declared-document support law {unsupported!r}"
            )

    device = fields.values.device
    channel_capacity = int(fields.values.shape[1])
    value_lane_width = channel_capacity * 2
    document_count = fields.document_offsets.shape[0] - 1

    value_parts: list[torch.Tensor] = []
    address_parts: list[torch.Tensor] = []
    coordinate_parts: list[torch.Tensor] = []
    coordinate_count_parts: list[torch.Tensor] = []
    stage_parts: list[torch.Tensor] = []
    root_position_parts: list[torch.Tensor] = []
    row_counts: list[int] = []
    runtime_scalar_count_list: list[int] = []
    stage_count_list: list[int] = []
    support_rms_parts: list[torch.Tensor] = []
    energy_parts: list[torch.Tensor] = []
    axis_row_parts: list[torch.Tensor] = []
    axis_count_list: list[int] = []
    event_row_parts: list[torch.Tensor] = []
    event_count_list: list[int] = []
    source_row_parts: list[torch.Tensor] = []
    source_count_list: list[int] = []
    key_value_parts: list[torch.Tensor] = []
    key_count_parts: list[torch.Tensor] = []
    root_ordinal_parts: list[torch.Tensor] = []
    root_document_parts: list[torch.Tensor] = []
    root_count_list: list[int] = []
    root_base = 0

    for document in range(document_count):
        sample_begin = int(fields.document_offsets[document])
        sample_end = int(fields.document_offsets[document + 1])
        axis_begin = int(fields.axis_extent_offsets[document])
        axis_end = int(fields.axis_extent_offsets[document + 1])
        extents = [
            int(value)
            for value in fields.axis_extent_values[axis_begin:axis_end]
        ]
        temporal_axis_count = int(fields.temporal_axis_counts[document])
        operand_begin = int(fields.temporal_operand_offsets[document])
        operand_end = int(fields.temporal_operand_offsets[document + 1])
        window_extents = [
            int(value)
            for value in fields.window_extent_values[operand_begin:operand_end]
        ]
        epoch_extents = [
            int(value)
            for value in fields.root_extent_values[operand_begin:operand_end]
        ]
        rate_begin = int(fields.chirp_rate_offsets[document])
        rate_end = int(fields.chirp_rate_offsets[document + 1])
        chirp_rates_q16 = fields.chirp_rate_q16_values[rate_begin:rate_end]
        channel_count = int(fields.channel_counts[document])

        field_tensor = fields.values[sample_begin:sample_end].reshape(
            *extents,
            channel_capacity,
        )
        grid = _analyzed_document_grid(
            field_tensor,
            temporal_axis_count,
            window_extents,
            chirp_rates_q16,
        )
        lattice_extents = [int(value) for value in grid.shape[:-1]]
        frame_extents = lattice_extents[:temporal_axis_count]
        trailing_extents = lattice_extents[temporal_axis_count:]
        schedule_extents = epoch_extents + trailing_extents
        axis_count = len(schedule_extents)
        schedule = dyadic_product_schedule(
            torch.tensor(schedule_extents, dtype=torch.int64, device=device),
            temporal_axis_count,
        )
        declared_widths = [
            max(extent - 1, 0).bit_length() for extent in schedule_extents
        ]
        stage_count = int(schedule.stage_event_offsets.shape[0]) - 1
        axis_digit_counts = torch.bincount(
            schedule.stage_event_axis_ids,
            minlength=axis_count,
        )
        event_rows = refinement_schedule_event_rows(schedule)

        epoch_grid = [
            (frame_extents[axis] + epoch_extents[axis] - 1)
            // epoch_extents[axis]
            for axis in range(temporal_axis_count)
        ]
        root_count = 1
        for value in epoch_grid:
            root_count *= value
        epochs = _epoch_coordinates(root_count, epoch_grid, device)

        document_row_count = 0
        document_part_begin = len(value_parts)
        for root in range(root_count):
            epoch = epochs[root]
            occupied_extents = _root_occupied_extents(
                epoch,
                epoch_extents,
                frame_extents,
                trailing_extents,
            )
            block_slices = tuple(
                slice(
                    int(epoch[axis]) * epoch_extents[axis],
                    int(epoch[axis]) * epoch_extents[axis]
                    + occupied_extents[axis],
                )
                for axis in range(temporal_axis_count)
            )
            block = grid[block_slices]
            folded_values, folded_stages, folded_coordinates = (
                _pyramid_forward(
                    block,
                    torch.tensor(
                        occupied_extents,
                        dtype=torch.int64,
                        device=device,
                    ),
                    declared_widths,
                    torch.zeros(
                        axis_count,
                        dtype=torch.int64,
                        device=device,
                    ),
                )
            )
            root_values = torch.cat(folded_values)
            root_stages = torch.cat(folded_stages)
            root_coordinates = torch.cat(folded_coordinates)
            slot_count = root_values.shape[0]
            match temporal_axis_count:
                case 0:
                    lane_values = root_values.to(torch.float32)
                case _:
                    lane_values = torch.view_as_real(root_values).reshape(
                        slot_count,
                        channel_capacity * 2,
                    )
            if lane_values.shape[1] < value_lane_width:
                lane_values = torch.cat(
                    (
                        lane_values,
                        lane_values.new_zeros(
                            slot_count,
                            value_lane_width - lane_values.shape[1],
                        ),
                    ),
                    dim=1,
                )
            value_parts.append(lane_values)
            address_parts.append(
                torch.stack(
                    (
                        torch.full(
                            (slot_count,),
                            root,
                            dtype=torch.int64,
                            device=device,
                        ),
                        torch.arange(
                            slot_count,
                            dtype=torch.int64,
                            device=device,
                        ),
                    ),
                    dim=1,
                )
            )
            coordinate_parts.append(root_coordinates.reshape(-1))
            coordinate_count_parts.append(
                torch.full(
                    (slot_count,),
                    axis_count,
                    dtype=torch.int64,
                    device=device,
                )
            )
            stage_parts.append(root_stages)
            root_position_parts.append(
                torch.full(
                    (slot_count,),
                    root_base + root,
                    dtype=torch.int64,
                    device=device,
                )
            )
            document_row_count += slot_count

        match temporal_axis_count:
            case 0:
                runtime_scalar_count = channel_count
                key_values = torch.zeros(
                    0,
                    dtype=torch.int64,
                    device=device,
                )
            case _:
                runtime_scalar_count = channel_count * 2
                epoch_spans = torch.tensor(
                    [
                        epoch_extents[axis] * window_extents[axis]
                        for axis in range(temporal_axis_count)
                    ],
                    dtype=torch.int64,
                    device=device,
                )
                key_values = ((epochs + 1) * epoch_spans[None, :]).reshape(-1)

        document_values = torch.cat(value_parts[document_part_begin:])
        row_energy = live_row_energy(
            document_values,
            torch.full(
                (document_row_count,),
                runtime_scalar_count,
                dtype=torch.int64,
                device=device,
            ),
        )
        support_rms_parts.append(
            document_coefficient_row_l2_rms(
                row_energy,
                torch.zeros(
                    document_row_count,
                    dtype=torch.int64,
                    device=device,
                ),
                1,
                torch.tensor((document_row_count,), device=device),
            )[0]
        )
        energy_parts.append(row_energy.sum())
        row_counts.append(document_row_count)
        runtime_scalar_count_list.append(runtime_scalar_count)
        stage_count_list.append(stage_count)

        key_value_parts.append(key_values)
        key_count_parts.append(
            torch.full(
                (root_count,),
                temporal_axis_count,
                dtype=torch.int64,
                device=device,
            )
        )
        root_ordinal_parts.append(
            torch.arange(root_count, dtype=torch.int64, device=device)
        )
        root_document_parts.append(
            torch.full(
                (root_count,),
                document,
                dtype=torch.int64,
                device=device,
            )
        )
        root_count_list.append(root_count)
        root_base += root_count

        spatial_axis_count = axis_count - 2 * temporal_axis_count
        window_column = torch.tensor(
            window_extents,
            dtype=torch.int64,
            device=device,
        )
        temporal_ones = torch.ones(
            temporal_axis_count,
            dtype=torch.int64,
            device=device,
        )
        spatial_ones = torch.ones(
            spatial_axis_count,
            dtype=torch.int64,
            device=device,
        )
        axis_row_parts.append(
            geometry_schema.stacked_axis_records(
                (
                    torch.arange(axis_count, dtype=torch.int64, device=device),
                    torch.tensor(
                        lattice_extents,
                        dtype=torch.int64,
                        device=device,
                    ),
                    torch.tensor(
                        schedule_extents,
                        dtype=torch.int64,
                        device=device,
                    ),
                    torch.cat(
                        (
                            torch.zeros_like(temporal_ones),
                            -temporal_ones,
                            torch.zeros_like(spatial_ones),
                        )
                    ),
                    torch.cat(
                        (temporal_ones, temporal_ones * 2, spatial_ones)
                    ),
                    torch.cat((window_column, temporal_ones, spatial_ones)),
                    torch.cat((temporal_ones, window_column, spatial_ones)),
                    torch.cat(
                        (
                            torch.full_like(
                                temporal_ones,
                                ZERO_EXTENSION_BOUNDARY_IDENTIFIER,
                            ),
                            torch.full_like(
                                temporal_ones,
                                PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER,
                            ),
                            torch.full_like(
                                spatial_ones,
                                BOUNDED_SPATIAL_BOUNDARY_IDENTIFIER,
                            ),
                        )
                    ),
                    axis_digit_counts,
                )
            )
        )
        axis_count_list.append(axis_count)
        event_row_parts.append(event_rows)
        event_count_list.append(int(event_rows.shape[0]))

        rate_count = rate_end - rate_begin
        source_rows = torch.zeros(
            1 + temporal_axis_count + rate_count,
            _SOURCE_RECORD_WIDTH,
            dtype=torch.int64,
            device=device,
        )
        source_rows[0, 0] = DECLARED_DOCUMENT_FUNCTIONAL_RECORD
        source_rows[0, 1] = ZERO_EXTENSION_BOUNDARY_IDENTIFIER
        source_rows[0, 2] = rate_count
        for axis in range(temporal_axis_count):
            source_rows[1 + axis, 0] = DECLARED_TEMPORAL_WINDOW_RECORD
            source_rows[1 + axis, 1] = axis
            source_rows[1 + axis, 2] = window_extents[axis]
            source_rows[1 + axis, 3] = extents[axis]
            source_rows[1 + axis, 4] = epoch_extents[axis]
        for rate in range(rate_count):
            row = 1 + temporal_axis_count + rate
            source_rows[row, 0] = DECLARED_CHIRP_RATE_RECORD
            source_rows[row, 1] = rate
            source_rows[row, 2] = int(chirp_rates_q16[rate])
        source_row_parts.append(source_rows)
        source_count_list.append(int(source_rows.shape[0]))

    support_rms = torch.stack(support_rms_parts)
    explicit = ExplicitChirpletCoefficientDocuments(
        values=torch.cat(value_parts),
        addresses=torch.cat(address_parts),
        refinement_coordinate_values=torch.cat(coordinate_parts),
        refinement_coordinate_offsets=exclusive_prefix_offsets(
            torch.cat(coordinate_count_parts)
        ),
        root_span_positions=torch.cat(root_position_parts),
        refinement_stages=torch.cat(stage_parts),
        document_offsets=exclusive_prefix_offsets(
            torch.tensor(row_counts, dtype=torch.int64, device=device)
        ),
        runtime_scalar_counts=torch.tensor(
            runtime_scalar_count_list,
            dtype=torch.int64,
            device=device,
        ),
        address_column_counts=torch.full(
            (document_count,),
            DECLARED_DOCUMENT_ADDRESS_COLUMN_COUNT,
            dtype=torch.int64,
            device=device,
        ),
        support_rms_log2_q16=torch.round(
            torch.log2(support_rms) * SUPPORT_RMS_LOG2_Q16_DENOMINATOR
        ).to(torch.int64),
    )
    root_spans = PackedCausalRootSpans(
        temporal_precedence_key_values=torch.cat(key_value_parts),
        temporal_precedence_key_offsets=exclusive_prefix_offsets(
            torch.cat(key_count_parts)
        ),
        source_root_ordinals=torch.cat(root_ordinal_parts),
        document_ids=torch.cat(root_document_parts),
        document_offsets=exclusive_prefix_offsets(
            torch.tensor(root_count_list, dtype=torch.int64, device=device)
        ),
    )
    prepared = lower_declared_chirplet_documents(
        explicit,
        root_spans,
        fields.temporal_axis_counts.to(dtype=torch.int64, device=device),
        PackedGeometryPayloadRows(
            values=torch.cat(axis_row_parts),
            document_offsets=exclusive_prefix_offsets(
                torch.tensor(
                    axis_count_list,
                    dtype=torch.int64,
                    device=device,
                )
            ),
        ),
        torch.tensor(stage_count_list, dtype=torch.int64, device=device),
        PackedGeometryPayloadRows(
            values=torch.cat(event_row_parts),
            document_offsets=exclusive_prefix_offsets(
                torch.tensor(
                    event_count_list,
                    dtype=torch.int64,
                    device=device,
                )
            ),
        ),
        PackedGeometryPayloadRows(
            values=torch.cat(source_row_parts),
            document_offsets=exclusive_prefix_offsets(
                torch.tensor(
                    source_count_list,
                    dtype=torch.int64,
                    device=device,
                )
            ),
        ),
        descriptor_width=descriptor_width,
    )

    serialized_row_energy = live_row_energy(
        prepared.rows.values,
        prepared.rows.valid_counts,
    )
    serialized_log_epsilon = torch.log(
        (
            serialized_row_energy.sqrt()
            / support_rms.index_select(0, prepared.rows.document_ids)
        ).clamp_min(torch.finfo(torch.float32).tiny)
    )
    source_log_epsilon = source_order_values(
        serialized_log_epsilon,
        prepared.refinement_index.coefficient_row_positions,
    )
    intrinsic_graph = refinement_graph(
        index=prepared.refinement_index,
        coefficient_mandatory=torch.zeros(
            source_log_epsilon.shape[0],
            dtype=torch.bool,
            device=device,
        ),
        coefficient_own_log_epsilon=source_log_epsilon,
        coefficient_child_log_priority=source_log_epsilon,
    )
    return AnalyzedDeclaredDocuments(
        rows=prepared.rows,
        geometry=prepared.geometry,
        refinement_index=prepared.refinement_index,
        intrinsic_graph=intrinsic_graph,
        support_rms=support_rms,
        coefficient_energy=torch.stack(energy_parts),
        serialized_input_row_positions=prepared.serialized_input_row_positions,
    )


def recovered_declared_document_functional(
    geometry: PackedIntegerDescriptorRows,
) -> RecoveredDeclaredDocumentFunctional:
    """Recover every synthesis operand without reopening source config."""

    device = geometry.values.device
    document_count = geometry.document_row_offsets.shape[0] - 1
    summaries = geometry_schema.summary_rows(geometry)
    axes = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_AXIS_RECORD,
    )
    sources = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_SOURCE_RECORD,
    )
    source_documents = torch.repeat_interleave(
        torch.arange(document_count, dtype=torch.int64, device=device),
        sources.document_row_offsets.diff(),
    )
    local_tags = sources.values[
        :,
        geometry_schema.SOURCE_RECORD_LOCAL_TAG_COLUMN,
    ]
    header_positions = torch.nonzero(
        local_tags.eq(DECLARED_DOCUMENT_FUNCTIONAL_RECORD)
    ).flatten()
    window_positions = torch.nonzero(
        local_tags.eq(DECLARED_TEMPORAL_WINDOW_RECORD)
    ).flatten()
    rate_positions = torch.nonzero(
        local_tags.eq(DECLARED_CHIRP_RATE_RECORD)
    ).flatten()
    header_rows = sources.values.index_select(0, header_positions)
    window_rows = sources.values.index_select(0, window_positions)
    rate_rows = sources.values.index_select(0, rate_positions)
    payload = geometry_schema.SOURCE_RECORD_PAYLOAD_BEGIN_COLUMN
    return RecoveredDeclaredDocumentFunctional(
        temporal_axis_counts=summaries[
            :,
            geometry_schema.SUMMARY_TEMPORAL_AXIS_COUNT_COLUMN,
        ],
        runtime_scalar_counts=summaries[
            :,
            geometry_schema.SUMMARY_RUNTIME_SCALAR_COUNT_COLUMN,
        ],
        boundary_identifiers=header_rows[:, payload],
        lattice_extent_values=axes.values[
            :,
            geometry_schema.AXIS_EXTENT_COLUMN,
        ],
        schedule_extent_values=axes.values[
            :,
            geometry_schema.AXIS_ROOT_EXTENT_COLUMN,
        ],
        axis_document_offsets=axes.document_row_offsets,
        window_extent_values=window_rows[:, payload + 1],
        temporal_extent_values=window_rows[:, payload + 2],
        epoch_extent_values=window_rows[:, payload + 3],
        temporal_operand_offsets=exclusive_prefix_offsets(
            torch.bincount(
                source_documents.index_select(0, window_positions),
                minlength=document_count,
            )
        ),
        chirp_rate_q16_values=rate_rows[:, payload + 1],
        chirp_rate_offsets=exclusive_prefix_offsets(
            torch.bincount(
                source_documents.index_select(0, rate_positions),
                minlength=document_count,
            )
        ),
    )


def synthesize_declared_documents(
    rows: PackedBasisRows,
    geometry: PackedIntegerDescriptorRows,
) -> PackedDeclaredFieldSynthesis:
    """Apply the exact dual of `analyze_declared_documents`.

    Every operand comes from the transmitted geometry relation.  Rows absent
    from ``rows`` (a budgeted selection) synthesize as zero coefficients, so
    sparsity is graceful by construction.
    """

    functional = recovered_declared_document_functional(geometry)
    device = rows.values.device
    document_count = rows.document_offsets.shape[0] - 1
    channel_count_list: list[int] = []
    for document in range(document_count):
        temporal_axis_count = int(functional.temporal_axis_counts[document])
        runtime_scalar_count = int(functional.runtime_scalar_counts[document])
        match temporal_axis_count:
            case 0:
                channel_count_list.append(runtime_scalar_count)
            case _:
                channel_count_list.append(runtime_scalar_count // 2)
    output_channel_capacity = max(channel_count_list) if channel_count_list else 0

    output_parts: list[torch.Tensor] = []
    sample_counts: list[int] = []
    extent_parts: list[torch.Tensor] = []
    extent_counts: list[int] = []
    for document in range(document_count):
        temporal_axis_count = int(functional.temporal_axis_counts[document])
        channel_count = channel_count_list[document]
        match int(functional.boundary_identifiers[document]):
            case 1:
                pass
            case unsupported:
                raise TypeError(
                    f"unsupported recovered boundary identifier {unsupported!r}"
                )
        axis_begin = int(functional.axis_document_offsets[document])
        axis_end = int(functional.axis_document_offsets[document + 1])
        lattice_extents = [
            int(value)
            for value in functional.lattice_extent_values[axis_begin:axis_end]
        ]
        schedule_extents = [
            int(value)
            for value in functional.schedule_extent_values[axis_begin:axis_end]
        ]
        operand_begin = int(functional.temporal_operand_offsets[document])
        operand_end = int(functional.temporal_operand_offsets[document + 1])
        window_extents = [
            int(value)
            for value in functional.window_extent_values[
                operand_begin:operand_end
            ]
        ]
        temporal_extents = [
            int(value)
            for value in functional.temporal_extent_values[
                operand_begin:operand_end
            ]
        ]
        epoch_extents = [
            int(value)
            for value in functional.epoch_extent_values[
                operand_begin:operand_end
            ]
        ]
        rate_begin = int(functional.chirp_rate_offsets[document])
        rate_end = int(functional.chirp_rate_offsets[document + 1])
        chirp_rates_q16 = functional.chirp_rate_q16_values[rate_begin:rate_end]
        axis_count = len(lattice_extents)
        frame_extents = lattice_extents[:temporal_axis_count]
        trailing_extents = lattice_extents[temporal_axis_count:]
        declared_widths = [
            max(extent - 1, 0).bit_length() for extent in schedule_extents
        ]
        epoch_grid = [
            (frame_extents[axis] + epoch_extents[axis] - 1)
            // epoch_extents[axis]
            for axis in range(temporal_axis_count)
        ]
        root_count = 1
        for value in epoch_grid:
            root_count *= value
        epochs = _epoch_coordinates(root_count, epoch_grid, device)
        occupied_by_root = [
            _root_occupied_extents(
                epochs[root],
                epoch_extents,
                frame_extents,
                trailing_extents,
            )
            for root in range(root_count)
        ]
        slot_counts = []
        for occupied_extents in occupied_by_root:
            count = 1
            for value in occupied_extents:
                count *= value
            slot_counts.append(count)
        slot_bases = [0]
        for count in slot_counts:
            slot_bases.append(slot_bases[-1] + count)
        total_slots = slot_bases[-1]

        row_begin = int(rows.document_offsets[document])
        row_end = int(rows.document_offsets[document + 1])
        local_values = rows.values[row_begin:row_end]
        local_addresses = rows.addresses[row_begin:row_end]
        root_ordinals = local_addresses[
            :,
            DECLARED_ROOT_ORDINAL_ADDRESS_COLUMN,
        ]
        slot_ordinals = local_addresses[
            :,
            DECLARED_EMISSION_SLOT_ADDRESS_COLUMN,
        ]
        destinations = (
            torch.tensor(
                slot_bases[:-1],
                dtype=torch.int64,
                device=device,
            ).index_select(0, root_ordinals)
            + slot_ordinals
        )
        match temporal_axis_count:
            case 0:
                lane_capacity = int(rows.values.shape[1])
                dense = torch.zeros(
                    total_slots,
                    lane_capacity,
                    dtype=torch.float32,
                    device=device,
                )
                dense.index_add_(
                    0,
                    destinations,
                    local_values.to(torch.float32),
                )
                grid_dtype = torch.float32
                grid_capacity = lane_capacity
            case _:
                grid_capacity = int(rows.values.shape[1]) // 2
                dense = torch.zeros(
                    total_slots,
                    grid_capacity,
                    dtype=torch.complex64,
                    device=device,
                )
                dense.index_add_(
                    0,
                    destinations,
                    torch.view_as_complex(
                        local_values.to(torch.float32)
                        .reshape(local_values.shape[0], grid_capacity, 2)
                        .contiguous()
                    ),
                )
                grid_dtype = torch.complex64
        grid = torch.zeros(
            *lattice_extents,
            grid_capacity,
            dtype=grid_dtype,
            device=device,
        )
        for root in range(root_count):
            occupied_extents = occupied_by_root[root]
            block = _pyramid_inverse(
                dense[slot_bases[root] : slot_bases[root + 1]],
                torch.tensor(
                    occupied_extents,
                    dtype=torch.int64,
                    device=device,
                ),
                declared_widths,
                torch.zeros(axis_count, dtype=torch.int64, device=device),
            )
            destination = tuple(
                slice(
                    int(epochs[root][axis]) * epoch_extents[axis],
                    int(epochs[root][axis]) * epoch_extents[axis]
                    + occupied_extents[axis],
                )
                for axis in range(temporal_axis_count)
            ) + tuple(
                slice(0, extent)
                for extent in occupied_extents[temporal_axis_count:]
            )
            grid[destination] = block
        field = _synthesized_document_field(
            grid,
            temporal_axis_count,
            window_extents,
            temporal_extents,
            chirp_rates_q16,
        )
        field_extents = temporal_extents + trailing_extents[temporal_axis_count:]
        samples = field.reshape(-1, grid_capacity)[:, :channel_count]
        padded = torch.zeros(
            samples.shape[0],
            output_channel_capacity,
            dtype=torch.float32,
            device=device,
        )
        padded[:, :channel_count] = samples
        output_parts.append(padded)
        sample_counts.append(samples.shape[0])
        extent_parts.append(
            torch.tensor(field_extents, dtype=torch.int64, device=device)
        )
        extent_counts.append(len(field_extents))
    return PackedDeclaredFieldSynthesis(
        values=torch.cat(output_parts),
        document_offsets=exclusive_prefix_offsets(
            torch.tensor(sample_counts, dtype=torch.int64, device=device)
        ),
        channel_counts=torch.tensor(
            channel_count_list,
            dtype=torch.int64,
            device=device,
        ),
        axis_extent_values=torch.cat(extent_parts),
        axis_extent_offsets=exclusive_prefix_offsets(
            torch.tensor(extent_counts, dtype=torch.int64, device=device)
        ),
    )


__all__ = [
    "AnalyzedDeclaredDocuments",
    "BOUNDED_SPATIAL_BOUNDARY_IDENTIFIER",
    "CHIRP_RATE_Q16_DENOMINATOR",
    "DECLARED_CHIRP_RATE_RECORD",
    "DECLARED_DOCUMENT_ADDRESS_COLUMN_COUNT",
    "DECLARED_DOCUMENT_FUNCTIONAL_RECORD",
    "DECLARED_EMISSION_SLOT_ADDRESS_COLUMN",
    "DECLARED_ROOT_ORDINAL_ADDRESS_COLUMN",
    "DECLARED_TEMPORAL_WINDOW_RECORD",
    "PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER",
    "PackedDeclaredFieldDocuments",
    "PackedDeclaredFieldSynthesis",
    "RecoveredDeclaredDocumentFunctional",
    "SUPPORT_RMS_LOG2_Q16_DENOMINATOR",
    "ZERO_EXTENSION_BOUNDARY_IDENTIFIER",
    "analyze_declared_documents",
    "recovered_declared_document_functional",
    "synthesize_declared_documents",
]
