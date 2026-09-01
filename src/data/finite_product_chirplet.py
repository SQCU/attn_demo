"""Exact finite-product chirplet analysis over finite sampled fields.

For one rectangular source block with domain coordinate ``n`` and declared
chirp-rate vector ``r``, analysis is the unitary finite Fourier transform

``C[k] = FFT_ortho(x[n] * exp(-2 pi i sum_j r[j] u[j]^2))[k]``

where ``u[j] = (n[j] + 1/2) / block_extent[j] - 1/2``.  The exact dual is
the orthonormal inverse transform followed by the conjugate modulation.  The
finite transform is periodic inside a block.  A terminal partial block is
zero-extended before analysis and synthesis is cropped back to the declared
source extent.  Blocks do not overlap, so no unstated window or overlap-add
law participates in reconstruction.

The implementation is one tensor functional for every finite domain rank.
Channels are its codomain: a field over ``R`` support axes with runtime width
``C`` emits coefficient rows with ``2C`` interleaved real/imaginary scalar
lanes. Complex quadrature therefore never doubles attention length and never
becomes a refinement axis.

PER-AXIS BASIS LAW (2026-08-28, user directive; supersedes the former
"time and support roles do not branch this numerical functional" sentence,
which was agent-written doctrine generalized past its source): the declared
axis ROLE selects the declared per-axis basis family inside this one
functional. Temporal axes are chirp-modulated orthonormal Fourier — change
is chirp-encoded at every scale, because the across-block spectral fold is
the FFT recursion and its parents are longer-support Fourier atoms.
Spatial axes are full-depth bounded orthonormal Haar wavelets —
containment and locality without a fictitious ordering of change; their
across-block fold is the ordinary wavelet pyramid. The role comes only
from the declared temporal-axis count in geometry; no source kind, tensor
statistic, or address value participates, so this is still one functional
for every rank and every (R, T).

Frequency, chirp, causal-root, and refinement coordinates remain explicit
relations. The real/imaginary lane convention is part of the declared
analysis/synthesis functional. The source supplies address columns and
geometry; this module never infers a source kind from rank, values, or
metadata. No coefficient is removed during analysis.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from .source_sampling import exclusive_prefix_offsets, packed_owner_ids
from .haar import butterfly_fold, butterfly_unfold
from .product_refinement import (
    ProductRefinementSchedule,
    mixed_radix_coordinates,
    mixed_radix_ordinals,
)
from . import sampled_fields
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .basis_rows import (
    PackedBasisRows,
    document_coefficient_row_l2_rms,
    live_row_energy,
)
from .document_lowering import ExplicitCoefficientDocumentLayout


FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD = 7200
PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY = 7201
FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD = 7202
CHIRP_RATE_Q16_DENOMINATOR = 1 << 16
SUPPORT_RMS_LOG2_Q16_DENOMINATOR = 1 << 16
FINITE_PRODUCT_BLOCK_ORDINAL_ADDRESS_COLUMN = 0


class PackedFiniteProductBlockCoordinates(NamedTuple):
    """Source-declared coordinates in dense block-major analysis order.

    ``root_span_positions`` indexes the explicit source-owned causal-root
    relation. ``refinement_coordinates`` are local block coordinates inside
    those roots. ``chirp_rates_q16`` has one column per analyzed domain axis and
    stores cycles per block.  None of these operands is inferred from
    coefficient values.
    """

    root_span_positions: torch.Tensor
    refinement_coordinates: torch.Tensor
    chirp_rates_q16: torch.Tensor
    document_offsets: torch.Tensor


class FiniteProductPyramidEmission(NamedTuple):
    """One value-free pyramid emission in coarse-to-fine generator order."""

    stage: int
    orientation: tuple[int, ...]
    extents: tuple[int, ...]
    coordinates: torch.Tensor


class FiniteProductPyramidStructure(NamedTuple):
    """Immutable butterfly topology and its ordered output slots."""

    root_extents: torch.Tensor
    stage_lattices: tuple[tuple[tuple[int, int], ...], ...]
    emissions: tuple[FiniteProductPyramidEmission, ...]


class FiniteProductPyramidRequestedValueRelation(NamedTuple):
    """Request-local exact-dual support compiled from immutable topology."""

    required_root_positions: torch.Tensor
    relation_request_positions: torch.Tensor
    relation_root_positions: torch.Tensor
    relation_frequencies: torch.Tensor
    relation_weights: torch.Tensor
    request_count: int


class FiniteProductChirpletValueGenerator(NamedTuple):
    """One root's block-spectrum positions and compiled butterfly topology."""

    block_spectrum_positions: torch.Tensor
    pyramid: FiniteProductPyramidStructure


class FiniteProductChirpletAnalysisPlan(NamedTuple):
    """Transform-owned value plan paired with the one generic row layout."""

    layout: ExplicitCoefficientDocumentLayout
    blocks: PackedFiniteProductBlockCoordinates
    padded_domain_extents: torch.Tensor
    block_extents: torch.Tensor
    frequency_count: int
    temporal_axis_count: int
    document_generators: tuple[tuple[FiniteProductChirpletValueGenerator, ...], ...]
    document_generator_row_offsets: tuple[torch.Tensor, ...]
    document_chirp_rates_q16: tuple[torch.Tensor, ...]


class FiniteProductChirpletDocumentAnalysis(NamedTuple):
    """Per-document analyzed values and their source-owned support statistic.

    ``support_rms`` is the exact
    ``document_coefficient_row_l2_rms_v1`` tensor over the live interleaved
    complex lanes. It supplies only epsilon/ZTC support significance and its
    geometry Q16 summary; it is not neural input/output preconditioning.
    """

    document_values: tuple[torch.Tensor, ...]
    support_rms: torch.Tensor


class FiniteProductChirpletDocumentValueSelection(NamedTuple):
    """Stable requested rows and their source-local generator coordinates.

    All three tensors have one entry per requested value row. Complete-row
    positions are document-local identities retained by the caller;
    generator positions are document-local and generator-row positions use
    that generator's emission-major, frequency-minor order. Repetitions and
    request order are semantic and are preserved.
    """

    complete_row_positions: torch.Tensor
    generator_positions: torch.Tensor
    generator_row_positions: torch.Tensor


class FiniteProductChirpletRequestedValuePlan(NamedTuple):
    """Per-document request alignment and bounded generator relations."""

    document_block_positions: tuple[torch.Tensor, ...]
    document_generator_request_positions: tuple[tuple[torch.Tensor, ...], ...]
    document_generator_relations: tuple[
        tuple[FiniteProductPyramidRequestedValueRelation, ...], ...
    ]
    document_request_counts: tuple[int, ...]


class FiniteProductRequestedSourceBlockRelation(NamedTuple):
    """One rank-generic lowering from requested blocks to source positions.

    Requested block ordinals are document-local C-order identities.  The
    relation deduplicates blocks and live domain coordinates, records the
    terminal-zero positions, and retains both inverse maps needed to restore
    the caller's exact request order and repetitions after source acquisition.
    """

    unique_domain_coordinates: torch.Tensor
    unique_domain_ordinals: torch.Tensor
    live_relation_positions: torch.Tensor
    live_to_unique_domain_positions: torch.Tensor
    request_to_unique_block_positions: torch.Tensor
    unique_block_count: int
    block_extents: tuple[int, ...]


class RecoveredFiniteProductChirpletFunctional(NamedTuple):
    """Exact-dual operands decoded from the transmitted metadata header."""

    domain_extent_values: torch.Tensor
    block_extent_values: torch.Tensor
    axis_document_offsets: torch.Tensor
    temporal_axis_counts: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    boundary_identifiers: torch.Tensor


def recovered_finite_product_chirplet_functional(
    geometry: PackedIntegerDescriptorRows,
) -> RecoveredFiniteProductChirpletFunctional:
    """Recover the finite-product functional without reopening source config."""

    axes = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_AXIS_RECORD,
    )
    sources = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_SOURCE_RECORD,
    )
    source_documents = packed_owner_ids(sources.document_row_offsets)
    local_tags = sources.values[
        :,
        geometry_schema.SOURCE_RECORD_LOCAL_TAG_COLUMN,
    ]
    header_positions = torch.nonzero(
        local_tags.eq(FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD)
    ).flatten()
    axis_positions = torch.nonzero(
        local_tags.eq(FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD)
    ).flatten()
    axis_documents = source_documents.index_select(0, axis_positions)
    document_count = geometry.document_row_offsets.shape[0] - 1
    axis_document_offsets = exclusive_prefix_offsets(
        torch.bincount(axis_documents, minlength=document_count)
    )
    summaries = geometry_schema.summary_rows(geometry)
    header_rows = sources.values.index_select(0, header_positions)
    axis_rows = sources.values.index_select(0, axis_positions)
    return RecoveredFiniteProductChirpletFunctional(
        domain_extent_values=axes.values[
            :, geometry_schema.AXIS_EXTENT_COLUMN
        ],
        block_extent_values=axis_rows[:, 3],
        axis_document_offsets=axis_document_offsets,
        temporal_axis_counts=header_rows[:, 4],
        runtime_scalar_counts=torch.div(
            summaries[:, geometry_schema.SUMMARY_RUNTIME_SCALAR_COUNT_COLUMN],
            2,
            rounding_mode="floor",
        ),
        boundary_identifiers=header_rows[:, 2],
    )
def _padded_extents(
    domain_extents: torch.Tensor,
    block_extents: torch.Tensor,
) -> torch.Tensor:
    return torch.div(
        domain_extents + block_extents[None, :] - 1,
        block_extents[None, :],
        rounding_mode="floor",
    ) * block_extents[None, :]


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
        pairable.append(1 if (child_count, child_first) != (parent_count, parent_first) and pairs > 0 else 0)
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


def _pyramid_emission_coordinates(
    child_lattice: tuple[tuple[int, int], ...],
    parent_lattice: tuple[tuple[int, int], ...],
    orientation: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    axis_coordinates: list[torch.Tensor] = []
    for axis, (
        (child_first, child_count),
        (parent_first, parent_count),
    ) in enumerate(zip(child_lattice, parent_lattice)):
        active = (child_count, child_first) != (
            parent_count,
            parent_first,
        )
        if not active:
            axis_coordinates.append(
                child_first
                + torch.arange(
                    child_count,
                    dtype=torch.int64,
                    device=device,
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
                    pairs,
                    dtype=torch.int64,
                    device=device,
                )
            )
            continue
        coordinate_parts: list[torch.Tensor] = []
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
                pairs,
                dtype=torch.int64,
                device=device,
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
    return torch.stack(tuple(grid.reshape(-1) for grid in grids), dim=1)


def compile_finite_product_pyramid_structure(
    root_extents: torch.Tensor,
    declared_widths: list[int],
    axis_offsets: torch.Tensor,
) -> FiniteProductPyramidStructure:
    """Compile butterfly topology and ordered slots without coefficient values."""

    stage_lattices = tuple(
        tuple(stage)
        for stage in _pyramid_stage_extents(
            root_extents,
            declared_widths,
            axis_offsets,
        )
    )
    rank = root_extents.shape[0]
    device = root_extents.device
    root_coordinate_axes = [
        first + torch.arange(count, dtype=torch.int64, device=device)
        for first, count in stage_lattices[0]
    ]
    root_grids = torch.meshgrid(*root_coordinate_axes, indexing="ij")
    emissions: list[FiniteProductPyramidEmission] = [
        FiniteProductPyramidEmission(
            stage=0,
            orientation=(0,) * rank,
            extents=tuple(count for _, count in stage_lattices[0]),
            coordinates=torch.stack(
                tuple(grid.reshape(-1) for grid in root_grids),
                dim=1,
            ),
        )
    ]
    for stage in range(1, len(stage_lattices)):
        child_lattice = stage_lattices[stage]
        parent_lattice = stage_lattices[stage - 1]
        for orientation in _pyramid_branch_orientations(
            list(child_lattice),
            list(parent_lattice),
        ):
            extents = []
            for axis in range(rank):
                child_first, child_count = child_lattice[axis]
                parent_first, parent_count = parent_lattice[axis]
                active = (child_count, child_first) != (
                    parent_count,
                    parent_first,
                )
                if orientation[axis]:
                    _, pairs, _ = _axis_fold_split(
                        child_first,
                        child_count,
                    )
                    extents.append(pairs)
                elif active:
                    extents.append(parent_count)
                else:
                    extents.append(child_count)
            emissions.append(
                FiniteProductPyramidEmission(
                    stage=stage,
                    orientation=orientation,
                    extents=tuple(extents),
                    coordinates=_pyramid_emission_coordinates(
                        child_lattice,
                        parent_lattice,
                        orientation,
                        device,
                    ),
                )
            )
    return FiniteProductPyramidStructure(
        root_extents=root_extents,
        stage_lattices=stage_lattices,
        emissions=tuple(emissions),
    )


def apply_finite_product_pyramid_values(
    root_tensor: torch.Tensor,
    structure: FiniteProductPyramidStructure,
) -> tuple[torch.Tensor, ...]:
    """Attach one root tensor to an already compiled butterfly topology."""

    rank = structure.root_extents.shape[0]
    trailing = root_tensor.shape[rank:]
    current = root_tensor
    detail_values: dict[tuple[int, tuple[int, ...]], torch.Tensor] = {}
    for stage in range(len(structure.stage_lattices) - 1, 0, -1):
        child_lattice = structure.stage_lattices[stage]
        parent_lattice = structure.stage_lattices[stage - 1]
        branches: dict[tuple[int, ...], torch.Tensor] = {(): current}
        for axis in range(rank):
            child_first, child_count = child_lattice[axis]
            parent_first, parent_count = parent_lattice[axis]
            active = (child_count, child_first) != (
                parent_count,
                parent_first,
            )
            folded: dict[tuple[int, ...], torch.Tensor] = {}
            for orientation, tensor in branches.items():
                if not active:
                    folded[orientation + (0,)] = tensor
                    continue
                head, pairs, tail = _axis_fold_split(
                    child_first,
                    child_count,
                )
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
                    (head_part, smooth_pairs, tail_part),
                    dim=axis,
                )
                if pairs:
                    folded[orientation + (1,)] = detail
            branches = folded
        current = branches[(0,) * rank]
        for orientation in _pyramid_branch_orientations(
            list(child_lattice),
            list(parent_lattice),
        ):
            detail_values[(stage, orientation)] = branches[
                orientation
            ].reshape(-1, *trailing)

    values: list[torch.Tensor] = []
    for emission in structure.emissions:
        match emission.stage:
            case 0:
                values.append(current.reshape(-1, *trailing))
            case stage:
                values.append(
                    detail_values[(stage, emission.orientation)]
                )
    return tuple(values)


def _requested_emission_root_relation(
    structure: FiniteProductPyramidStructure,
    emission: FiniteProductPyramidEmission,
    emission_slot_begin: int,
    slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse-expand only requests belonging to one immutable emission."""

    emission_slot_count = math.prod(emission.extents)
    request_positions = torch.nonzero(
        slots.ge(emission_slot_begin)
        & slots.lt(emission_slot_begin + emission_slot_count)
    ).flatten()
    local_slots = slots.index_select(0, request_positions) - emission_slot_begin
    coordinates = mixed_radix_coordinates(
        local_slots,
        torch.tensor(
            emission.extents,
            dtype=torch.int64,
            device=slots.device,
        ),
    )
    relation_request_positions = request_positions
    weights = torch.ones(
        request_positions.shape[0],
        dtype=torch.float32,
        device=slots.device,
    )
    rank = structure.root_extents.shape[0]
    inverse_sqrt_two = 1.0 / math.sqrt(2.0)
    for stage in range(
        max(emission.stage, 1),
        len(structure.stage_lattices),
    ):
        child_lattice = structure.stage_lattices[stage]
        parent_lattice = structure.stage_lattices[stage - 1]
        orientation = (
            emission.orientation
            if stage == emission.stage
            else (0,) * rank
        )
        for axis in range(rank - 1, -1, -1):
            child_first, child_count = child_lattice[axis]
            parent_first, parent_count = parent_lattice[axis]
            if (child_count, child_first) == (
                parent_count,
                parent_first,
            ):
                continue
            head, pairs, _tail = _axis_fold_split(
                child_first,
                child_count,
            )
            source = coordinates[:, axis]
            match orientation[axis]:
                case 1:
                    even = coordinates.clone()
                    odd = coordinates.clone()
                    even[:, axis] = head + 2 * source
                    odd[:, axis] = head + 2 * source + 1
                    coordinates = torch.cat((even, odd))
                    relation_request_positions = torch.cat(
                        (
                            relation_request_positions,
                            relation_request_positions,
                        )
                    )
                    weights = torch.cat(
                        (
                            weights * inverse_sqrt_two,
                            weights * -inverse_sqrt_two,
                        )
                    )
                case 0:
                    head_positions = torch.nonzero(source.lt(head)).flatten()
                    pair_positions = torch.nonzero(
                        source.ge(head) & source.lt(head + pairs)
                    ).flatten()
                    tail_positions = torch.nonzero(
                        source.ge(head + pairs)
                    ).flatten()
                    head_coordinates = coordinates.index_select(
                        0, head_positions
                    )
                    pair_coordinates = coordinates.index_select(
                        0, pair_positions
                    )
                    pair_source = pair_coordinates[:, axis] - head
                    even = pair_coordinates.clone()
                    odd = pair_coordinates.clone()
                    even[:, axis] = head + 2 * pair_source
                    odd[:, axis] = head + 2 * pair_source + 1
                    tail_coordinates = coordinates.index_select(
                        0, tail_positions
                    )
                    tail_coordinates[:, axis] = (
                        tail_coordinates[:, axis] + pairs
                    )
                    coordinates = torch.cat(
                        (head_coordinates, even, odd, tail_coordinates)
                    )
                    head_requests = relation_request_positions.index_select(
                        0, head_positions
                    )
                    pair_requests = relation_request_positions.index_select(
                        0, pair_positions
                    )
                    tail_requests = relation_request_positions.index_select(
                        0, tail_positions
                    )
                    relation_request_positions = torch.cat(
                        (
                            head_requests,
                            pair_requests,
                            pair_requests,
                            tail_requests,
                        )
                    )
                    head_weights = weights.index_select(0, head_positions)
                    pair_weights = weights.index_select(0, pair_positions)
                    tail_weights = weights.index_select(0, tail_positions)
                    weights = torch.cat(
                        (
                            head_weights,
                            pair_weights * inverse_sqrt_two,
                            pair_weights * inverse_sqrt_two,
                            tail_weights,
                        )
                    )
    return (
        relation_request_positions,
        mixed_radix_ordinals(coordinates, structure.root_extents),
        weights,
    )


def compile_finite_product_pyramid_requested_values(
    structure: FiniteProductPyramidStructure,
    generator_row_positions: torch.Tensor,
    frequency_count: int,
) -> FiniteProductPyramidRequestedValueRelation:
    """Compile one bounded request relation without a complete support matrix."""

    slots = torch.div(
        generator_row_positions,
        frequency_count,
        rounding_mode="floor",
    )
    relation_request_parts: list[torch.Tensor] = []
    relation_root_parts: list[torch.Tensor] = []
    relation_weight_parts: list[torch.Tensor] = []
    slot_begin = 0
    for emission in structure.emissions:
        request_positions, root_positions, weights = (
            _requested_emission_root_relation(
                structure,
                emission,
                slot_begin,
                slots,
            )
        )
        relation_request_parts.append(request_positions)
        relation_root_parts.append(root_positions)
        relation_weight_parts.append(weights)
        slot_begin += math.prod(emission.extents)
    relation_request_positions = torch.cat(relation_request_parts)
    relation_root_values = torch.cat(relation_root_parts)
    required_root_positions, relation_root_positions = torch.unique(
        relation_root_values,
        sorted=True,
        return_inverse=True,
    )
    return FiniteProductPyramidRequestedValueRelation(
        required_root_positions=required_root_positions,
        relation_request_positions=relation_request_positions,
        relation_root_positions=relation_root_positions,
        relation_frequencies=torch.remainder(
            generator_row_positions,
            frequency_count,
        ).index_select(0, relation_request_positions),
        relation_weights=torch.cat(relation_weight_parts),
        request_count=generator_row_positions.shape[0],
    )


def apply_finite_product_pyramid_requested_values(
    root_values: torch.Tensor,
    relation: FiniteProductPyramidRequestedValueRelation,
) -> torch.Tensor:
    """Reduce one compiled request relation against its required root values."""

    weighted = root_values[
        relation.relation_root_positions,
        relation.relation_frequencies,
    ] * relation.relation_weights[:, None]
    values = root_values.new_zeros(
        relation.request_count,
        root_values.shape[-1],
    ).index_add(0, relation.relation_request_positions, weighted)
    return torch.view_as_real(values).reshape(
        values.shape[0],
        values.shape[1] * 2,
    )


def apply_finite_product_pyramid_inverse_values(
    slot_values: torch.Tensor,
    structure: FiniteProductPyramidStructure,
) -> torch.Tensor:
    """Invert values through one already compiled pyramid structure."""

    stage_lattices = structure.stage_lattices
    stage_count = len(stage_lattices) - 1
    rank = structure.root_extents.shape[0]
    trailing = slot_values.shape[1:]
    root_count = 1
    for _, count in stage_lattices[0]:
        root_count *= count
    current = slot_values[0:root_count].reshape(
        *[count for _, count in stage_lattices[0]], *trailing
    )
    cursor = root_count
    slices: dict[tuple[int, tuple[int, ...]], torch.Tensor] = {}
    for emission in structure.emissions[1:]:
        count = 1
        for value in emission.extents:
            count *= value
        slices[(emission.stage, emission.orientation)] = slot_values[
            cursor : cursor + count
        ].reshape(*emission.extents, *trailing)
        cursor += count
    for stage in range(1, stage_count + 1):
        child_lattice = stage_lattices[stage]
        parent_lattice = stage_lattices[stage - 1]
        branches: dict[tuple[int, ...], torch.Tensor] = {
            (0,) * rank: current
        }
        for emission in structure.emissions:
            match emission.stage == stage:
                case True:
                    branches[emission.orientation] = slices[
                        (stage, emission.orientation)
                    ]
                case False:
                    pass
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


def finite_product_block_coordinates(
    block_ordinals: torch.Tensor,
    document_ids: torch.Tensor,
    domain_extents: torch.Tensor,
    block_extents: torch.Tensor,
) -> torch.Tensor:
    """Recover global block coordinates from the explicit task ordinal."""

    grid_extents = torch.div(
        domain_extents + block_extents[None] - 1,
        block_extents[None],
        rounding_mode="floor",
    )
    coordinates = torch.empty(
        block_ordinals.shape[0],
        domain_extents.shape[1],
        dtype=torch.int64,
        device=block_ordinals.device,
    )
    for document in range(domain_extents.shape[0]):
        positions = torch.nonzero(document_ids.eq(document)).flatten()
        coordinates.index_copy_(
            0,
            positions,
            mixed_radix_coordinates(
                block_ordinals.index_select(0, positions),
                grid_extents[document],
            ),
        )
    return coordinates


def finite_product_requested_source_block_relation(
    requested_block_ordinals: torch.Tensor,
    domain_extents: torch.Tensor,
    block_extents: torch.Tensor,
) -> FiniteProductRequestedSourceBlockRelation:
    """Lower C-order block requests to one bounded source-coordinate read."""

    requests = requested_block_ordinals.to(
        dtype=torch.int64,
        device=block_extents.device,
    )
    extents = block_extents.to(dtype=torch.int64)
    domain = domain_extents.to(dtype=torch.int64, device=extents.device)
    unique_blocks, request_inverse = torch.unique(
        requests,
        sorted=True,
        return_inverse=True,
    )
    grid_extents = torch.div(
        domain + extents - 1,
        extents,
        rounding_mode="floor",
    )
    block_coordinates = mixed_radix_coordinates(
        unique_blocks,
        grid_extents,
    )
    block_value_count = int(torch.prod(extents))
    local_coordinates = mixed_radix_coordinates(
        torch.arange(
            block_value_count,
            dtype=torch.int64,
            device=extents.device,
        ),
        extents,
    )
    domain_coordinates = (
        block_coordinates[:, None, :] * extents[None, None, :]
        + local_coordinates[None]
    )
    live = domain_coordinates.lt(domain[None, None]).all(2).reshape(-1)
    live_relation_positions = torch.nonzero(live).flatten()
    live_coordinates = domain_coordinates.reshape(
        -1,
        domain.shape[0],
    ).index_select(0, live_relation_positions)
    unique_coordinates, live_inverse = torch.unique(
        live_coordinates,
        sorted=True,
        return_inverse=True,
        dim=0,
    )
    return FiniteProductRequestedSourceBlockRelation(
        unique_domain_coordinates=unique_coordinates,
        unique_domain_ordinals=mixed_radix_ordinals(
            unique_coordinates,
            domain,
        ),
        live_relation_positions=live_relation_positions,
        live_to_unique_domain_positions=live_inverse,
        request_to_unique_block_positions=request_inverse,
        unique_block_count=unique_blocks.shape[0],
        block_extents=tuple(int(value) for value in extents),
    )


def restore_finite_product_requested_source_blocks(
    relation: FiniteProductRequestedSourceBlockRelation,
    unique_domain_values: torch.Tensor,
) -> torch.Tensor:
    """Zero terminal positions and restore requested block order/repetitions."""

    live_values = unique_domain_values.index_select(
        0,
        relation.live_to_unique_domain_positions,
    )
    block_value_count = math.prod(relation.block_extents)
    unique_blocks = live_values.new_zeros(
        relation.unique_block_count * block_value_count,
        live_values.shape[1],
    ).index_copy(
        0,
        relation.live_relation_positions,
        live_values,
    ).reshape(
        relation.unique_block_count,
        *relation.block_extents,
        live_values.shape[1],
    )
    return unique_blocks.index_select(
        0,
        relation.request_to_unique_block_positions,
    )


def _block_tensor(
    field: torch.Tensor,
    domain_extents: torch.Tensor,
    padded_extents: torch.Tensor,
    block_extents: torch.Tensor,
) -> torch.Tensor:
    domain_rank = block_extents.shape[0]
    channel_capacity = field.shape[1]
    padded = field.new_zeros(
        tuple(int(value) for value in padded_extents)
        + (channel_capacity,)
    )
    destination = tuple(slice(0, int(value)) for value in domain_extents)
    padded[destination] = field.reshape(
        tuple(int(value) for value in domain_extents)
        + (channel_capacity,)
    )
    grid_extents = torch.div(
        padded_extents,
        block_extents,
        rounding_mode="floor",
    )
    alternating_shape = tuple(
        value
        for axis in range(domain_rank)
        for value in (
            int(grid_extents[axis]),
            int(block_extents[axis]),
        )
    ) + (channel_capacity,)
    grid_axes = tuple(range(0, 2 * domain_rank, 2))
    local_axes = tuple(range(1, 2 * domain_rank, 2))
    return padded.reshape(alternating_shape).permute(
        grid_axes + local_axes + (2 * domain_rank,)
    ).reshape(
        int(torch.prod(grid_extents)),
        *(int(value) for value in block_extents),
        channel_capacity,
    )


def _chirp_phase(
    block_count: int,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    domain_rank = block_extents.shape[0]
    phase = torch.zeros(
        (block_count,) + tuple(int(value) for value in block_extents),
        dtype=dtype,
        device=device,
    )
    rates = chirp_rates_q16.to(dtype) / float(CHIRP_RATE_Q16_DENOMINATOR)
    for axis in range(domain_rank):
        extent = int(block_extents[axis])
        local = (
            torch.arange(extent, dtype=dtype, device=device) + 0.5
        ) / float(extent) - 0.5
        local_shape = [1] * (domain_rank + 1)
        local_shape[axis + 1] = extent
        rate_shape = [block_count] + [1] * domain_rank
        phase = phase + rates[:, axis].reshape(rate_shape) * local.square().reshape(
            local_shape
        )
    return phase


def _axis_haar_forward(tensor: torch.Tensor, axis: int) -> torch.Tensor:
    """Full-depth bounded orthonormal Haar along one axis, Mallat-packed.

    Detail bands of each fold level are appended after the smooth prefix,
    finest level last; an odd leftover passes through unchanged. Exactly
    invertible by `_axis_haar_inverse`.
    """

    length = tensor.shape[axis]
    parts: list[torch.Tensor] = []
    current = tensor
    while current.shape[axis] > 1:
        even = current[(slice(None),) * axis + (slice(0, None, 2),)]
        odd = current[(slice(None),) * axis + (slice(1, None, 2),)]
        pairs = odd.shape[axis]
        smooth_pairs, detail = butterfly_fold(
            even.narrow(axis, 0, pairs), odd
        )
        smooth = torch.cat(
            (
                smooth_pairs,
                even.narrow(axis, pairs, even.shape[axis] - pairs),
            ),
            dim=axis,
        )
        parts.append(detail)
        current = smooth
    return torch.cat([current] + list(reversed(parts)), dim=axis)


def _axis_haar_inverse(tensor: torch.Tensor, axis: int) -> torch.Tensor:
    length = tensor.shape[axis]
    fold_pairs: list[int] = []
    current_length = length
    while current_length > 1:
        fold_pairs.append(current_length // 2)
        current_length = current_length - current_length // 2
    current = tensor.narrow(axis, 0, current_length)
    cursor = current_length
    # Details were packed smooth-first then coarsest fold to finest fold;
    # reconstruction consumes them in that same order.
    for pairs in reversed(fold_pairs):
        detail = tensor.narrow(axis, cursor, pairs)
        cursor += pairs
        smooth_pairs = current.narrow(axis, 0, pairs)
        tail = current.narrow(axis, pairs, current.shape[axis] - pairs)
        even, odd = butterfly_unfold(smooth_pairs, detail)
        child_shape = list(even.shape)
        child_shape[axis] = pairs * 2
        interleaved = torch.stack((even, odd), dim=axis + 1).reshape(
            child_shape
        )
        current = torch.cat((interleaved, tail), dim=axis)
    return current


def _analyze_document(
    field: torch.Tensor,
    domain_extents: torch.Tensor,
    padded_extents: torch.Tensor,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor,
    temporal_axis_count: int,
) -> torch.Tensor:
    """Per-axis basis law: temporal axes are chirp-modulated orthonormal
    Fourier (change is chirp-encoded at every scale through the spectral
    across-block fold — the FFT recursion); spatial axes are full-depth
    orthonormal Haar wavelets (containment without a fictitious ordering of
    change). The role comes from the declared temporal-axis count, never
    from a source kind."""

    blocks = _block_tensor(
        field,
        domain_extents,
        padded_extents,
        block_extents,
    )
    return _analyze_blocks(
        blocks,
        block_extents,
        chirp_rates_q16,
        temporal_axis_count,
    )


def _analyze_blocks(
    blocks: torch.Tensor,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor,
    temporal_axis_count: int,
) -> torch.Tensor:
    """Apply the declared within-block basis to already selected blocks."""

    phase = _chirp_phase(
        blocks.shape[0],
        block_extents,
        chirp_rates_q16,
        blocks.dtype,
        blocks.device,
    )
    modulation = torch.polar(torch.ones_like(phase), -2.0 * math.pi * phase)
    temporal_axes = tuple(range(1, temporal_axis_count + 1))
    coefficients = blocks.to(modulation.dtype) * modulation[..., None]
    if temporal_axes:
        coefficients = torch.fft.fftshift(
            torch.fft.fftn(
                coefficients,
                dim=temporal_axes,
                norm="ortho",
            ),
            dim=temporal_axes,
        )
    for axis in range(temporal_axis_count + 1, block_extents.shape[0] + 1):
        coefficients = _axis_haar_forward(coefficients, axis)
    return coefficients


def _document_support_rms(
    coefficient_values: torch.Tensor,
    runtime_field_scalar_count: torch.Tensor,
) -> torch.Tensor:
    """Reduce complete rows to the document's epsilon/ZTC support statistic."""

    live_scalar_count = runtime_field_scalar_count.to(torch.int64) * 2
    row_energy = live_row_energy(
        coefficient_values,
        live_scalar_count.expand(coefficient_values.shape[0]),
    )
    return document_coefficient_row_l2_rms(
        row_energy,
        torch.zeros(
            coefficient_values.shape[0],
            dtype=torch.int64,
            device=coefficient_values.device,
        ),
        1,
        torch.tensor(
            (coefficient_values.shape[0],),
            device=coefficient_values.device,
        ),
    )[0]


def compile_finite_product_chirplet_structure(
    geometry: sampled_fields.PackedSampledFieldGeometry,
    blocks: PackedFiniteProductBlockCoordinates,
    block_extents: torch.Tensor,
    schedules: tuple[ProductRefinementSchedule, ...],
    temporal_axis_count: int,
) -> FiniteProductChirpletAnalysisPlan:
    """Compile the complete row schedule without reading sampled values."""

    extents = block_extents.to(
        dtype=torch.int64,
        device=geometry.domain_extents.device,
    )
    padded_extents = _padded_extents(geometry.domain_extents, extents)
    frequency_count = int(torch.prod(extents))
    frequency_coordinates = mixed_radix_coordinates(
        torch.arange(
            frequency_count,
            dtype=torch.int64,
            device=geometry.domain_extents.device,
        ),
        extents,
    )
    refinement_parts: list[torch.Tensor] = []
    stage_parts: list[torch.Tensor] = []
    frequency_parts: list[torch.Tensor] = []
    chirp_parts: list[torch.Tensor] = []
    block_ordinal_parts: list[torch.Tensor] = []
    root_span_parts: list[torch.Tensor] = []
    row_counts: list[int] = []
    document_generators: list[tuple[FiniteProductChirpletValueGenerator, ...]] = []
    document_generator_row_offsets: list[torch.Tensor] = []
    document_chirp_rates_q16: list[torch.Tensor] = []
    document_count = geometry.document_offsets.shape[0] - 1
    for document in range(document_count):
        local_generators: list[FiniteProductChirpletValueGenerator] = []
        local_generator_row_counts: list[int] = []
        block_begin = int(blocks.document_offsets[document])
        block_end = int(blocks.document_offsets[document + 1])
        local_blocks = block_end - block_begin
        local_root_positions = blocks.root_span_positions[
            block_begin:block_end
        ]
        local_coordinates = blocks.refinement_coordinates[
            block_begin:block_end
        ]
        document_roots = torch.unique(local_root_positions, sorted=True)
        axis_digit_counts = torch.bincount(
            schedules[document].stage_event_axis_ids,
            minlength=geometry.domain_extents.shape[1],
        )
        slot_base = 0
        document_row_count = 0
        for root in document_roots.tolist():
            member_positions = torch.nonzero(
                local_root_positions.eq(root)
            ).flatten()
            member_coordinates = local_coordinates.index_select(
                0,
                member_positions,
            )
            effective_extents = member_coordinates.max(0).values + 1
            pyramid = compile_finite_product_pyramid_structure(
                effective_extents,
                [int(value) for value in axis_digit_counts],
                torch.zeros_like(effective_extents),
            )
            local_generators.append(
                FiniteProductChirpletValueGenerator(
                    block_spectrum_positions=member_positions,
                    pyramid=pyramid,
                )
            )
            generator_row_count = 0
            for emission in pyramid.emissions:
                node_count = emission.coordinates.shape[0]
                refinement_parts.append(
                    emission.coordinates.repeat_interleave(
                        frequency_count,
                        dim=0,
                    )
                )
                stage_parts.append(
                    emission.coordinates.new_full(
                        (node_count * frequency_count,),
                        emission.stage,
                    )
                )
                frequency_parts.append(
                    frequency_coordinates.repeat(node_count, 1)
                )
                chirp_parts.append(
                    blocks.chirp_rates_q16[block_begin][None].expand(
                        node_count * frequency_count,
                        -1,
                    )
                )
                block_ordinal_parts.append(
                    (
                        slot_base
                        + torch.arange(
                            node_count,
                            dtype=torch.int64,
                            device=geometry.domain_extents.device,
                        )
                    ).repeat_interleave(frequency_count)
                )
                root_span_parts.append(
                    torch.full(
                        (node_count * frequency_count,),
                        root,
                        dtype=torch.int64,
                        device=geometry.domain_extents.device,
                    )
                )
                slot_base += node_count
                document_row_count += node_count * frequency_count
                generator_row_count += node_count * frequency_count
            local_generator_row_counts.append(generator_row_count)
        row_counts.append(document_row_count)
        document_generators.append(tuple(local_generators))
        document_generator_row_offsets.append(
            exclusive_prefix_offsets(
                torch.tensor(
                    local_generator_row_counts,
                    dtype=torch.int64,
                    device=geometry.domain_extents.device,
                )
            )
        )
        document_chirp_rates_q16.append(
            blocks.chirp_rates_q16[block_begin:block_end]
        )
    refinement_coordinates = torch.cat(refinement_parts)
    refinement_stages = torch.cat(stage_parts)
    frequency_coordinates = torch.cat(frequency_parts)
    chirp_rates_q16 = torch.cat(chirp_parts)
    block_ordinals = torch.cat(block_ordinal_parts)
    root_span_positions = torch.cat(root_span_parts)
    document_offsets = exclusive_prefix_offsets(
        torch.tensor(
            row_counts,
            dtype=torch.int64,
            device=geometry.domain_extents.device,
        )
    )
    rank = refinement_coordinates.shape[1]
    return FiniteProductChirpletAnalysisPlan(
        layout=ExplicitCoefficientDocumentLayout(
            addresses=torch.cat(
                (
                    block_ordinals[:, None],
                    frequency_coordinates,
                    chirp_rates_q16,
                ),
                dim=1,
            ),
            refinement_coordinate_values=refinement_coordinates.reshape(-1),
            refinement_coordinate_offsets=torch.arange(
                0,
                refinement_coordinates.numel() + 1,
                rank,
                dtype=torch.int64,
                device=refinement_coordinates.device,
            ),
            root_span_positions=root_span_positions,
            refinement_stages=refinement_stages,
            document_offsets=document_offsets,
            runtime_scalar_counts=geometry.runtime_scalar_counts * 2,
            address_column_counts=torch.full(
                (document_count,),
                1 + 2 * rank,
                dtype=torch.int64,
                device=geometry.domain_extents.device,
            ),
        ),
        blocks=blocks,
        padded_domain_extents=padded_extents,
        block_extents=extents,
        frequency_count=frequency_count,
        temporal_axis_count=temporal_axis_count,
        document_generators=tuple(document_generators),
        document_generator_row_offsets=tuple(
            document_generator_row_offsets
        ),
        document_chirp_rates_q16=tuple(document_chirp_rates_q16),
    )


def analyze_finite_product_chirplets(
    fields: sampled_fields.PackedSampledFields,
    plan: FiniteProductChirpletAnalysisPlan,
) -> FiniteProductChirpletDocumentAnalysis:
    """Attach FFT and pyramid values to one precompiled complete relation."""

    frequency_count = plan.frequency_count
    document_values: list[torch.Tensor] = []
    support_rms_parts: list[torch.Tensor] = []
    document_count = fields.geometry.document_offsets.shape[0] - 1
    for document in range(document_count):
        field_begin = int(fields.geometry.document_offsets[document])
        field_end = int(fields.geometry.document_offsets[document + 1])
        block_begin = int(plan.blocks.document_offsets[document])
        block_end = int(plan.blocks.document_offsets[document + 1])
        local_blocks = block_end - block_begin
        value_parts: list[torch.Tensor] = []
        block_spectra = _analyze_document(
            fields.values[field_begin:field_end],
            fields.geometry.domain_extents[document],
            plan.padded_domain_extents[document],
            plan.block_extents,
            plan.blocks.chirp_rates_q16[block_begin:block_end],
            plan.temporal_axis_count,
        ).reshape(local_blocks, frequency_count, fields.values.shape[1])
        for generator in plan.document_generators[document]:
            root_tensor = block_spectra.index_select(
                0,
                generator.block_spectrum_positions,
            ).reshape(
                *(int(value) for value in generator.pyramid.root_extents),
                frequency_count,
                fields.values.shape[1],
            )
            for values_part in apply_finite_product_pyramid_values(
                root_tensor,
                generator.pyramid,
            ):
                rows_part = values_part.reshape(
                    values_part.shape[0] * frequency_count,
                    fields.values.shape[1],
                )
                value_parts.append(
                    torch.view_as_real(rows_part).reshape(
                        rows_part.shape[0],
                        fields.values.shape[1] * 2,
                    )
                )
        values = torch.cat(value_parts)
        document_values.append(values)
        support_rms_parts.append(
            _document_support_rms(
                values,
                fields.geometry.runtime_scalar_counts[document],
            )
        )
    return FiniteProductChirpletDocumentAnalysis(
        document_values=tuple(document_values),
        support_rms=torch.stack(support_rms_parts),
    )


def compile_finite_product_chirplet_requested_values(
    plan: FiniteProductChirpletAnalysisPlan,
    selections: tuple[FiniteProductChirpletDocumentValueSelection, ...],
) -> FiniteProductChirpletRequestedValuePlan:
    """Compile source blocks and generator reductions once per request."""

    required: list[torch.Tensor] = []
    document_generator_request_positions: list[tuple[torch.Tensor, ...]] = []
    document_generator_relations: list[
        tuple[FiniteProductPyramidRequestedValueRelation, ...]
    ] = []
    document_request_counts: list[int] = []
    for document, selection in enumerate(selections):
        match selection:
            case FiniteProductChirpletDocumentValueSelection(
                _complete_row_positions,
                generator_positions,
                generator_row_positions,
            ):
                pass
        block_parts: list[torch.Tensor] = []
        generator_request_parts: list[torch.Tensor] = []
        generator_relations: list[
            FiniteProductPyramidRequestedValueRelation
        ] = []
        for local_generator, generator in enumerate(
            plan.document_generators[document]
        ):
            request_positions = torch.nonzero(
                generator_positions.eq(local_generator)
            ).flatten()
            requested_rows = generator_row_positions.index_select(
                0, request_positions
            )
            relation = compile_finite_product_pyramid_requested_values(
                generator.pyramid,
                requested_rows,
                plan.frequency_count,
            )
            generator_request_parts.append(request_positions)
            generator_relations.append(relation)
            block_parts.append(
                generator.block_spectrum_positions.index_select(
                    0,
                    relation.required_root_positions,
                )
            )
        match block_parts:
            case []:
                required.append(generator_positions.new_empty((0,)))
            case _:
                required.append(
                    torch.unique(torch.cat(block_parts), sorted=True)
                )
        document_generator_request_positions.append(
            tuple(generator_request_parts)
        )
        document_generator_relations.append(tuple(generator_relations))
        document_request_counts.append(generator_positions.shape[0])
    return FiniteProductChirpletRequestedValuePlan(
        document_block_positions=tuple(required),
        document_generator_request_positions=tuple(
            document_generator_request_positions
        ),
        document_generator_relations=tuple(document_generator_relations),
        document_request_counts=tuple(document_request_counts),
    )


def analyze_selected_finite_product_chirplets(
    document_block_values: tuple[torch.Tensor, ...],
    plan: FiniteProductChirpletAnalysisPlan,
    request_plan: FiniteProductChirpletRequestedValuePlan,
) -> tuple[torch.Tensor, ...]:
    """Evaluate requested generators/emissions without complete analysis.

    Source blocks are already restricted by ``request_plan``. Values are returned
    in each request's exact order, including duplicate complete-row requests.
    This operation intentionally has no support-RMS result: that scalar is a
    complete-document source operand and cannot be inferred from requested
    coefficients.
    """

    frequency_count = plan.frequency_count
    document_values: list[torch.Tensor] = []
    for document, request_count in enumerate(
        request_plan.document_request_counts
    ):
        sorted_block_positions = request_plan.document_block_positions[document]
        sorted_block_values = document_block_values[document]
        block_spectra = _analyze_blocks(
            sorted_block_values,
            plan.block_extents,
            plan.document_chirp_rates_q16[document].index_select(
                0, sorted_block_positions
            ),
            plan.temporal_axis_count,
        ).reshape(
            sorted_block_positions.shape[0],
            frequency_count,
            sorted_block_values.shape[-1],
        )
        values = sorted_block_values.new_empty(
            request_count,
            sorted_block_values.shape[-1] * 2,
        )
        for generator, request_positions, relation in zip(
            plan.document_generators[document],
            request_plan.document_generator_request_positions[document],
            request_plan.document_generator_relations[document],
            strict=True,
        ):
            spectrum_positions = torch.searchsorted(
                sorted_block_positions,
                generator.block_spectrum_positions.index_select(
                    0,
                    relation.required_root_positions,
                ),
            )
            root_values = block_spectra.index_select(
                0,
                spectrum_positions,
            )
            requested_values = apply_finite_product_pyramid_requested_values(
                root_values,
                relation,
            )
            values.index_copy_(0, request_positions, requested_values)
        document_values.append(values)
    return tuple(document_values)


def _unblock_tensor(
    blocks: torch.Tensor,
    padded_extents: torch.Tensor,
    block_extents: torch.Tensor,
) -> torch.Tensor:
    domain_rank = block_extents.shape[0]
    grid_extents = torch.div(
        padded_extents,
        block_extents,
        rounding_mode="floor",
    )
    separated = blocks.reshape(
        *(int(value) for value in grid_extents),
        *(int(value) for value in block_extents),
        blocks.shape[-1],
    )
    alternating_axes = tuple(
        value
        for axis in range(domain_rank)
        for value in (axis, domain_rank + axis)
    )
    return separated.permute(
        alternating_axes + (2 * domain_rank,)
    ).reshape(
        *(int(value) for value in padded_extents),
        blocks.shape[-1],
    )


def _synthesize_document(
    coefficients: torch.Tensor,
    padded_extents: torch.Tensor,
    domain_extents: torch.Tensor,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor,
    temporal_axis_count: int,
) -> torch.Tensor:
    for axis in range(
        block_extents.shape[0], temporal_axis_count, -1
    ):
        coefficients = _axis_haar_inverse(coefficients, axis)
    temporal_axes = tuple(range(1, temporal_axis_count + 1))
    blocks = coefficients
    if temporal_axes:
        blocks = torch.fft.ifftn(
            torch.fft.ifftshift(coefficients, dim=temporal_axes),
            dim=temporal_axes,
            norm="ortho",
        )
    phase = _chirp_phase(
        blocks.shape[0],
        block_extents,
        chirp_rates_q16,
        blocks.real.dtype,
        blocks.device,
    )
    modulation = torch.polar(torch.ones_like(phase), 2.0 * math.pi * phase)
    padded = _unblock_tensor(
        (blocks * modulation[..., None]).real,
        padded_extents,
        block_extents,
    )
    source = padded[
        tuple(slice(0, int(value)) for value in domain_extents)
    ]
    return source.reshape(-1, coefficients.shape[-1])


def synthesize_finite_product_chirplets(
    geometry: PackedIntegerDescriptorRows,
    rows: PackedBasisRows,
) -> sampled_fields.PackedSampledFields:
    """Apply the exact dual of the canonical finite-product task address.

    The sampled domain, block shape, boundary, and runtime width are recovered
    from the decoded header relation. Block, frequency, and chirp coordinates
    remain explicit task-address operands. Interleaved real and
    imaginary values remain coefficient scalar lanes, so synthesis neither
    identifies temporal axes nor infers a source kind from rank or width.
    """

    functional = recovered_finite_product_chirplet_functional(geometry)
    axis_records = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_AXIS_RECORD,
    )
    output_parts: list[torch.Tensor] = []
    domain_parts: list[torch.Tensor] = []
    output_counts: list[torch.Tensor] = []
    document_count = rows.layout.document_offsets.shape[0] - 1
    for document in range(document_count):
        axis_begin = int(functional.axis_document_offsets[document])
        axis_end = int(functional.axis_document_offsets[document + 1])
        domain_extents = functional.domain_extent_values[axis_begin:axis_end]
        block_extents = functional.block_extent_values[axis_begin:axis_end]
        match int(functional.boundary_identifiers[document]):
            case 7201:
                pass
            case unsupported:
                raise TypeError(
                    f"unsupported recovered finite-product boundary {unsupported!r}"
                )
        rank = block_extents.shape[0]
        frequency_count = int(torch.prod(block_extents))
        frequency_columns = torch.arange(
            1,
            rank + 1,
            dtype=torch.int64,
            device=rows.layout.addresses.device,
        )
        chirp_columns = torch.arange(
            rank + 1,
            2 * rank + 1,
            dtype=torch.int64,
            device=rows.layout.addresses.device,
        )
        grid_extents = torch.div(
            domain_extents + block_extents - 1,
            block_extents,
            rounding_mode="floor",
        )
        padded_domain_extents = grid_extents * block_extents
        block_count = int(torch.prod(grid_extents))
        row_begin = int(rows.layout.document_offsets[document])
        row_end = int(rows.layout.document_offsets[document + 1])
        local_rows = rows.values[row_begin:row_end]
        addresses = rows.layout.addresses[row_begin:row_end]
        frequencies = addresses.index_select(1, frequency_columns)
        block_ordinals = addresses[
            :,
            FINITE_PRODUCT_BLOCK_ORDINAL_ADDRESS_COLUMN,
        ]
        destinations = (
            block_ordinals * frequency_count
            + mixed_radix_ordinals(frequencies, block_extents)
        )
        scalar_capacity = rows.values.shape[1] // 2
        coefficient_count = block_count * frequency_count
        dense = torch.zeros(
            coefficient_count,
            scalar_capacity,
            dtype=torch.complex64,
            device=local_rows.device,
        )
        dense.index_add_(
            0,
            destinations,
            torch.view_as_complex(
                local_rows.to(torch.float32).reshape(
                    local_rows.shape[0],
                    scalar_capacity,
                    2,
                ).contiguous()
            ),
        )
        # Invert the per-root butterfly pyramid: transmitted rows are the
        # coarse-to-fine unitary coefficients in per-root emission order;
        # the replayed fold layout is derived from the transmitted root
        # extents alone, then the recovered block spectra proceed through
        # the unchanged exact dual below.
        temporal_count = int(functional.temporal_axis_counts[document])
        record_begin = int(axis_records.document_row_offsets[document])
        record_end = int(axis_records.document_row_offsets[document + 1])
        declared_root_extents = axis_records.values[
            record_begin:record_end,
            geometry_schema.AXIS_ROOT_EXTENT_COLUMN,
        ]
        slot_spectra = dense.reshape(block_count, frequency_count, -1)
        grid_spectra = torch.zeros(
            *(int(value) for value in grid_extents),
            frequency_count,
            slot_spectra.shape[-1],
            dtype=slot_spectra.dtype,
            device=slot_spectra.device,
        )
        buffered = torch.minimum(
            declared_root_extents[:temporal_count],
            grid_extents[:temporal_count],
        )
        root_grid = torch.div(
            grid_extents[:temporal_count] + buffered - 1,
            buffered.clamp_min(1),
            rounding_mode="floor",
        )
        root_total = int(torch.prod(root_grid)) if temporal_count else 1
        epochs = (
            mixed_radix_coordinates(
                torch.arange(
                    root_total,
                    dtype=torch.int64,
                    device=dense.device,
                ),
                root_grid,
            )
            if temporal_count
            else torch.zeros(1, 0, dtype=torch.int64, device=dense.device)
        )
        slot_cursor = 0
        for root in range(root_total):
            epoch = epochs[root]
            effective = torch.cat(
                (
                    torch.minimum(
                        buffered,
                        grid_extents[:temporal_count] - epoch * buffered,
                    ),
                    grid_extents[temporal_count:],
                )
            )
            root_block_count = int(torch.prod(effective))
            pyramid = compile_finite_product_pyramid_structure(
                effective,
                [
                    max(int(value) - 1, 0).bit_length()
                    for value in declared_root_extents
                ],
                torch.zeros_like(effective),
            )
            root_tensor = apply_finite_product_pyramid_inverse_values(
                slot_spectra[slot_cursor : slot_cursor + root_block_count],
                pyramid,
            )
            destination = tuple(
                slice(
                    int(epoch[axis] * buffered[axis]),
                    int(epoch[axis] * buffered[axis] + effective[axis]),
                )
                for axis in range(temporal_count)
            ) + tuple(
                slice(0, int(value))
                for value in grid_extents[temporal_count:]
            )
            grid_spectra[destination] = root_tensor
            slot_cursor += root_block_count
        coefficients = grid_spectra.reshape(
            block_count,
            frequency_count,
            -1,
        ).reshape(
            block_count,
            *(int(value) for value in block_extents),
            scalar_capacity,
        )
        match addresses.shape[0]:
            case 0:
                block_chirp_rates_q16 = torch.zeros(
                    block_count,
                    rank,
                    dtype=torch.int64,
                    device=addresses.device,
                )
            case row_count:
                row_ordinals = torch.arange(
                    row_count,
                    dtype=torch.int64,
                    device=addresses.device,
                )
                first_rows = torch.full(
                    (block_count,),
                    row_count,
                    dtype=torch.int64,
                    device=addresses.device,
                ).scatter_reduce(
                    0,
                    block_ordinals,
                    row_ordinals,
                    reduce="amin",
                    include_self=True,
                )
                live_blocks = first_rows < row_count
                addressed_chirp_rates = addresses.index_select(
                    0,
                    first_rows.clamp_max(row_count - 1),
                ).index_select(1, chirp_columns)
                block_chirp_rates_q16 = torch.where(
                    live_blocks[:, None],
                    addressed_chirp_rates,
                    torch.zeros_like(addressed_chirp_rates),
                )
        output_parts.append(
            _synthesize_document(
                coefficients,
                padded_domain_extents,
                domain_extents,
                block_extents,
                block_chirp_rates_q16,
                temporal_count,
            )
        )
        domain_parts.append(domain_extents)
        output_counts.append(torch.prod(domain_extents))
    recovered_domain_extents = torch.stack(domain_parts)
    return sampled_fields.PackedSampledFields(
        values=torch.cat(output_parts),
        geometry=sampled_fields.PackedSampledFieldGeometry(
            document_offsets=exclusive_prefix_offsets(
                torch.stack(output_counts)
            ),
            domain_extents=recovered_domain_extents,
            runtime_scalar_counts=functional.runtime_scalar_counts,
        ),
    )


__all__ = [
    "CHIRP_RATE_Q16_DENOMINATOR",
    "FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD",
    "FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD",
    "FINITE_PRODUCT_BLOCK_ORDINAL_ADDRESS_COLUMN",
    "PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY",
    "FiniteProductChirpletAnalysisPlan",
    "FiniteProductChirpletDocumentValueSelection",
    "FiniteProductChirpletRequestedValuePlan",
    "FiniteProductRequestedSourceBlockRelation",
    "FiniteProductChirpletValueGenerator",
    "FiniteProductPyramidEmission",
    "FiniteProductPyramidRequestedValueRelation",
    "FiniteProductPyramidStructure",
    "PackedFiniteProductBlockCoordinates",
    "FiniteProductChirpletDocumentAnalysis",
    "RecoveredFiniteProductChirpletFunctional",
    "analyze_selected_finite_product_chirplets",
    "analyze_finite_product_chirplets",
    "apply_finite_product_pyramid_inverse_values",
    "apply_finite_product_pyramid_requested_values",
    "apply_finite_product_pyramid_values",
    "compile_finite_product_chirplet_structure",
    "compile_finite_product_chirplet_requested_values",
    "compile_finite_product_pyramid_structure",
    "compile_finite_product_pyramid_requested_values",
    "finite_product_block_coordinates",
    "finite_product_requested_source_block_relation",
    "recovered_finite_product_chirplet_functional",
    "restore_finite_product_requested_source_blocks",
    "synthesize_finite_product_chirplets",
]
