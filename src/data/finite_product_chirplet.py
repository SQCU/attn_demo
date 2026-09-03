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
import triton
import triton.language as tl

from .source_sampling import exclusive_prefix_offsets, packed_owner_ids
from .haar import butterfly_fold, butterfly_unfold
from .product_refinement import (
    PackedCausalRootSpans,
    ProductRefinementSchedule,
    mixed_radix_coordinates,
    mixed_radix_ordinals,
)
from . import sampled_fields
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .basis_rows import PackedBasisLayout
from .document_lowering import ExplicitCoefficientDocumentLayout


FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD = 7200
PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY = 7201
FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD = 7202
CHIRP_RATE_Q16_DENOMINATOR = 1 << 16
FINITE_PRODUCT_BLOCK_ORDINAL_ADDRESS_COLUMN = 0


@triton.jit(
    do_not_specialize=[
        "block_count",
        "block_value_count",
        "document_count",
    ],
    do_not_specialize_on_alignment=["block_count", "block_value_count"],
)
def _lower_finite_product_source_blocks_kernel(
    requested_block_ordinals,
    requested_block_offsets,
    domain_extents,
    block_extents,
    source_domain_ordinals,
    boundary_mask,
    block_count,
    block_value_count,
    document_count,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = block_count * block_value_count
    live = position < total
    block = position // block_value_count
    local = position - block * block_value_count
    low = tl.zeros(position.shape, tl.int64)
    high = document_count + tl.zeros(position.shape, tl.int64)
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        stop = tl.load(
            requested_block_offsets + middle + 1,
            mask=searching,
            other=0,
        )
        before_stop = block < stop
        low = tl.where(searching & ~before_stop, middle + 1, low)
        high = tl.where(searching & before_stop, middle, high)
        searching = live & (low < high)
    document = low
    remaining_block = tl.load(
        requested_block_ordinals + block,
        mask=live,
        other=0,
    ).to(tl.int64)
    remaining_local = local.to(tl.int64)
    source_ordinal = tl.zeros(position.shape, tl.int64)
    source_stride = tl.full(position.shape, 1, tl.int64)
    inside = live
    for axis_from_end in range(RANK):
        axis = RANK - axis_from_end - 1
        domain_extent = tl.load(
            domain_extents + document * RANK + axis,
            mask=live,
            other=1,
        ).to(tl.int64)
        block_extent = tl.load(block_extents + axis).to(tl.int64)
        grid_extent = (domain_extent + block_extent - 1) // block_extent
        coordinate = (
            remaining_block % grid_extent * block_extent
            + remaining_local % block_extent
        )
        inside &= coordinate < domain_extent
        source_ordinal += coordinate * source_stride
        source_stride *= domain_extent
        remaining_block = remaining_block // grid_extent
        remaining_local = remaining_local // block_extent
    tl.store(
        source_domain_ordinals + position,
        tl.where(inside, source_ordinal, 0),
        mask=live,
    )
    tl.store(boundary_mask + position, inside, mask=live)


class FiniteProductRootPlacement(NamedTuple):
    """Implicit document grids and the placement of each causal root."""

    root_temporal_coordinates: torch.Tensor
    document_block_grid_extents: torch.Tensor
    document_root_block_extents: torch.Tensor
    document_chirp_rates_q16: torch.Tensor


class PackedFiniteProductRootGeometry(NamedTuple):
    """Source-authored causal spans and their intact placement product.

    This is the complete value-free planning relation. Its storage is one row
    per document plus one row per causal root; complete block coordinates and
    their Cartesian coefficient products are never retained. A selected
    root-local leaf is mapped to its document-local block ordinal directly
    from these extents.
    """

    root_spans: PackedCausalRootSpans
    placement: FiniteProductRootPlacement


class FiniteProductPyramidEmission(NamedTuple):
    """One value-free pyramid emission in coarse-to-fine generator order."""

    stage: int
    orientation: tuple[int, ...]
    coordinate_axes: tuple[torch.Tensor, ...]


class FiniteProductPyramidStructure(NamedTuple):
    """Immutable butterfly topology and its ordered output slots."""

    root_extents: torch.Tensor
    stage_lattices: tuple[tuple[tuple[int, int], ...], ...]
    emissions: tuple[FiniteProductPyramidEmission, ...]


class FiniteProductPyramidInverseBlock(NamedTuple):
    """One compiled pyramid and its positions in a packed leaf relation."""

    leaf_positions: torch.Tensor
    pyramid: FiniteProductPyramidStructure


class FiniteProductPyramidInversePlan(NamedTuple):
    """One source-neutral row-slot to packed-leaf inverse plan."""

    blocks: tuple[FiniteProductPyramidInverseBlock, ...]
    coefficient_slot_count: int
    leaf_count: int
    within_leaf_extents: tuple[int, ...]


class PackedFiniteProductWindowSupport(NamedTuple):
    """Packed variable-length windows and their source-read operands.

    Explicit support, hop, and window law preserve overlapping window
    geometry; fixed blocks are not an equivalent representation.
    """

    window_family: int
    length: int
    hop: int
    first_window_start: int
    window_law_identifier: int
    window_offsets: torch.Tensor
    window_documents: torch.Tensor
    window_ordinals: torch.Tensor
    local_samples: torch.Tensor
    source_positions: torch.Tensor
    source_live: torch.Tensor
    root_epochs: torch.Tensor
    time_coordinates: torch.Tensor
    assigned_rate_indices: torch.Tensor


class FiniteProductWindowPyramidGenerator(NamedTuple):
    """One document/root window support and its finite-product pyramid."""

    root_epoch: int
    coefficient_positions: torch.Tensor
    local_times: torch.Tensor
    time_offset: int
    pyramid: FiniteProductPyramidStructure


class FiniteProductWindowGeneratorReference(NamedTuple):
    """Stable document-local reference into packed window structures."""

    document_position: int
    window_structure_position: int
    window_generator_position: int


class PackedFiniteProductWindowPyramidStructure(NamedTuple):
    """Packed window support with every document/root pyramid."""

    support: PackedFiniteProductWindowSupport
    declared_time_width: int
    engaged_time_width: int
    engaged_frequency_width: int
    generators: tuple[FiniteProductWindowPyramidGenerator, ...]
    generator_document_offsets: torch.Tensor


class FiniteProductPyramidRequestedValueRelation(NamedTuple):
    """Request-local exact-dual support compiled from immutable topology."""

    required_root_positions: torch.Tensor
    relation_request_positions: torch.Tensor
    relation_root_positions: torch.Tensor
    relation_frequencies: torch.Tensor
    relation_weights: torch.Tensor
    request_count: int


class GeneratorGroup(NamedTuple):
    """One pyramid template shared by a consecutive run of causal roots.

    Complete rows remain root-major.  A row in this group is addressed by
    ``complete_row_origin + root_local * row_count_per_root + row_in_root``;
    node addresses use the corresponding ``node_address_origin`` relation.
    Thus neither the pyramid nor any of its emission products is copied once
    per root.
    """

    document_position: int
    generator_origin: int
    root_span_origin: int
    root_count: int
    complete_row_origin: int
    row_count_per_root: int
    node_address_origin: int
    node_count_per_root: int
    emission_begin: int
    emission_limit: int
    pyramid: FiniteProductPyramidStructure


class FiniteProductChirpletAnalysisPlan(NamedTuple):
    """Compact retained operands for arbitrary selected-row requests."""

    block_extents: torch.Tensor
    temporal_axis_count: int
    root_placement: FiniteProductRootPlacement


class CompactFiniteProductCoefficientEmission(NamedTuple):
    """One implicit Cartesian coefficient span in a shared root template.

    ``node_address`` contains the address columns fixed across the emission.
    The selected node ordinal and any explicitly mapped coordinate columns are
    written only when that node is unranked from ``coordinate_axes``.
    The optional mixed-radix ``within_node_address_extents`` fill the address
    columns beginning at ``within_node_address_column`` only when a selected
    node is materialized.  Consequently a block Fourier frequency product is
    retained once as extents and neither it nor the node coordinate product is
    repeated over every pyramid node.
    """

    generator_row_origin: int
    node_address_origin: int
    stage: int
    axis_digit_counts: torch.Tensor
    coordinate_axes: tuple[torch.Tensor, ...]
    node_address: torch.Tensor
    node_ordinal_address_column: int
    coordinate_address_columns: tuple[int, ...]
    within_node_address_column: int
    within_node_address_extents: torch.Tensor
    within_node_row_count: int


class CompactFiniteProductChirpletStructure(NamedTuple):
    """Analysis authority plus emission spans, without complete row lowering."""

    analysis_plan: object
    root_spans: PackedCausalRootSpans
    document_groups: tuple[tuple[GeneratorGroup, ...], ...]
    emissions: tuple[CompactFiniteProductCoefficientEmission, ...]


def unrank_compact_finite_product_emission_coordinates(
    emission: CompactFiniteProductCoefficientEmission,
    local_node_ordinals: torch.Tensor,
) -> torch.Tensor:
    """Unrank only requested coordinates from one Cartesian emission."""

    coordinate_extents = local_node_ordinals.new_tensor(
        tuple(axis.shape[0] for axis in emission.coordinate_axes)
    )
    coordinate_positions = mixed_radix_coordinates(
        local_node_ordinals,
        coordinate_extents,
    )
    return torch.stack(
        tuple(
            axis.index_select(0, coordinate_positions[:, axis_position])
            for axis_position, axis in enumerate(emission.coordinate_axes)
        ),
        dim=1,
    )


def lower_compact_finite_product_emission_nodes(
    emission: CompactFiniteProductCoefficientEmission,
    local_node_ordinals: torch.Tensor,
    node_address_origins: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unrank requested node coordinates and their explicit address projection."""

    coordinates = unrank_compact_finite_product_emission_coordinates(
        emission,
        local_node_ordinals,
    )
    addresses = emission.node_address[None].expand(
        local_node_ordinals.shape[0], -1
    ).clone()
    addresses[:, emission.node_ordinal_address_column] += (
        node_address_origins + local_node_ordinals
    )
    for axis_position, address_column in enumerate(
        emission.coordinate_address_columns
    ):
        if address_column >= 0:
            addresses[:, address_column] = coordinates[:, axis_position]
    return addresses, coordinates


class FiniteProductChirpletDocumentValueSelection(NamedTuple):
    """Requested rows in source-local generator coordinates.

    Both tensors have one entry per requested value row. Generator positions
    are document-local and generator-row positions use that generator's
    emission-major, frequency-minor order. Stable complete-row identity stays
    on the selected layout; repetitions and request order remain semantic.
    """

    generator_positions: torch.Tensor
    generator_row_positions: torch.Tensor


class FiniteProductChirpletRequestedValuePlan(NamedTuple):
    """Active-document request alignment and bounded generator relations."""

    document_positions: torch.Tensor
    block_positions: torch.Tensor
    block_offsets: torch.Tensor
    document_generator_positions: tuple[torch.Tensor, ...]
    document_generator_request_positions: tuple[tuple[torch.Tensor, ...], ...]
    document_generator_relations: tuple[
        tuple[FiniteProductPyramidRequestedValueRelation, ...], ...
    ]
    document_request_offsets: torch.Tensor


class PackedFiniteProductRequestedSourceBlockPlan(NamedTuple):
    """Packed rank-generic source positions and terminal boundary mask.

    Requested fixed blocks are already unique, sorted, and disjoint within each
    document. Source acquisition consumes one scalar C-order position per
    block-local cell in that same block-major order. Terminal cells carry a
    safe source position plus an explicit false boundary mask; no rank-wide
    coordinate candidate or inverse restoration relation exists.
    """

    document_positions: torch.Tensor
    geometry: sampled_fields.PackedSampledFieldGeometry
    source_domain_ordinals: torch.Tensor
    boundary_mask: torch.Tensor
    request_block_offsets: torch.Tensor
    block_extents: tuple[int, ...]


class RecoveredFiniteProductChirpletFunctional(NamedTuple):
    """Exact-dual operands decoded from the transmitted metadata header."""

    domain_extent_values: torch.Tensor
    block_extent_values: torch.Tensor
    axis_document_offsets: torch.Tensor
    temporal_axis_counts: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    boundary_identifiers: torch.Tensor


class FiniteProductChirpletSynthesisAccumulator(NamedTuple):
    """Mergeable exact-dual state for a disjoint decoder-row sweep.

    The reconstructed sampled field is the only population-sized retained
    value.  Chirp rates are one ragged value per declared support axis, not a
    coefficient-row copy.  Every decoder span is inverted independently and
    added to this field by linearity of the finite-product canonical dual:
    for disjoint row projections ``P_i``, ``S(sum_i P_i c)`` equals
    ``sum_i S(P_i c)`` because the pyramid inverse, inverse FFT, fixed chirp
    modulation, spatial Haar inverse, unblock, and crop are all linear maps.
    """

    functional: RecoveredFiniteProductChirpletFunctional
    axis_root_extents: torch.Tensor
    chirp_rate_values_q16: torch.Tensor
    reconstructed: sampled_fields.PackedSampledFields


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


def _pyramid_emission_coordinate_axes(
    child_lattice: tuple[tuple[int, int], ...],
    parent_lattice: tuple[tuple[int, int], ...],
    orientation: tuple[int, ...],
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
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
    return tuple(axis_coordinates)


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
    root_coordinate_axes = tuple(
        first + torch.arange(count, dtype=torch.int64, device=device)
        for first, count in stage_lattices[0]
    )
    emissions: list[FiniteProductPyramidEmission] = [
        FiniteProductPyramidEmission(
            stage=0,
            orientation=(0,) * rank,
            coordinate_axes=root_coordinate_axes,
        )
    ]
    for stage in range(1, len(stage_lattices)):
        child_lattice = stage_lattices[stage]
        parent_lattice = stage_lattices[stage - 1]
        for orientation in _pyramid_branch_orientations(
            list(child_lattice),
            list(parent_lattice),
        ):
            emissions.append(
                FiniteProductPyramidEmission(
                    stage=stage,
                    orientation=orientation,
                    coordinate_axes=_pyramid_emission_coordinate_axes(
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

    emission_extents = tuple(axis.shape[0] for axis in emission.coordinate_axes)
    emission_slot_count = math.prod(emission_extents)
    request_positions = torch.nonzero(
        slots.ge(emission_slot_begin)
        & slots.lt(emission_slot_begin + emission_slot_count)
    ).flatten()
    local_slots = slots.index_select(0, request_positions) - emission_slot_begin
    coordinates = mixed_radix_coordinates(
        local_slots,
        torch.tensor(
            emission_extents,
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
        slot_begin += math.prod(
            axis.shape[0] for axis in emission.coordinate_axes
        )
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
        emission_extents = tuple(
            axis.shape[0] for axis in emission.coordinate_axes
        )
        for value in emission_extents:
            count *= value
        slices[(emission.stage, emission.orientation)] = slot_values[
            cursor : cursor + count
        ].reshape(*emission_extents, *trailing)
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


def apply_finite_product_pyramid_inverse_plan(
    coefficient_slots: torch.Tensor,
    plan: FiniteProductPyramidInversePlan,
) -> torch.Tensor:
    """Apply one packed finite-product inverse to accumulated slot values."""

    within_leaf_count = math.prod(plan.within_leaf_extents)
    trailing = coefficient_slots.shape[1:]
    leaves = coefficient_slots.new_zeros(
        (
            plan.leaf_count,
            *plan.within_leaf_extents,
            *trailing,
        )
    )
    slot_cursor = 0
    for block in plan.blocks:
        root_count = block.leaf_positions.shape[0]
        slot_count = root_count * within_leaf_count
        restored = apply_finite_product_pyramid_inverse_values(
            coefficient_slots[slot_cursor : slot_cursor + slot_count].reshape(
                root_count,
                *plan.within_leaf_extents,
                *trailing,
            ),
            block.pyramid,
        )
        leaves.index_copy_(
            0,
            block.leaf_positions,
            restored.reshape(
                root_count,
                *plan.within_leaf_extents,
                *trailing,
            ),
        )
        slot_cursor += slot_count
    return leaves


def finite_product_requested_source_block_plan(
    requested_block_ordinals: torch.Tensor,
    requested_block_offsets: torch.Tensor,
    document_positions: torch.Tensor,
    source_geometry: sampled_fields.PackedSampledFieldGeometry,
    block_extents: torch.Tensor,
) -> PackedFiniteProductRequestedSourceBlockPlan:
    """Lower requested blocks directly to packed ordinals and boundary masks."""

    extents = block_extents.to(dtype=torch.int64)
    block_value_count = int(torch.prod(extents))
    projected_document_positions = document_positions.to(
        dtype=torch.int64,
        device=extents.device,
    )
    domains = source_geometry.domain_extents.index_select(
        0,
        projected_document_positions,
    ).to(dtype=torch.int64, device=extents.device)
    offsets = requested_block_offsets.to(
        dtype=torch.int64,
        device=extents.device,
    )
    blocks = requested_block_ordinals.to(
        dtype=torch.int64,
        device=extents.device,
    )
    position_count = blocks.shape[0] * block_value_count
    source_domain_ordinals = torch.empty(
        position_count,
        dtype=torch.int64,
        device=extents.device,
    )
    boundary_mask = torch.empty(
        position_count,
        dtype=torch.bool,
        device=extents.device,
    )
    block = 256
    _lower_finite_product_source_blocks_kernel[
        (triton.cdiv(position_count, block),)
    ](
        blocks,
        offsets,
        domains,
        extents,
        source_domain_ordinals,
        boundary_mask,
        blocks.shape[0],
        block_value_count,
        domains.shape[0],
        RANK=extents.shape[0],
        BLOCK=block,
        num_warps=8,
    )
    document_value_counts = offsets.diff() * block_value_count
    return PackedFiniteProductRequestedSourceBlockPlan(
        document_positions=projected_document_positions,
        geometry=source_geometry._replace(
            document_offsets=exclusive_prefix_offsets(document_value_counts),
            domain_extents=domains,
            runtime_scalar_counts=(
                source_geometry.runtime_scalar_counts.index_select(
                    0,
                    projected_document_positions,
                )
            ),
        ),
        source_domain_ordinals=source_domain_ordinals,
        boundary_mask=boundary_mask,
        request_block_offsets=offsets,
        block_extents=tuple(int(value) for value in extents),
    )


def apply_finite_product_source_block_boundary(
    plan: PackedFiniteProductRequestedSourceBlockPlan,
    source_values: sampled_fields.PackedSampledFields,
) -> torch.Tensor:
    """Mask terminal cells and shape all requested blocks in one operation."""

    values = torch.where(
        plan.boundary_mask[:, None],
        source_values.values,
        source_values.values.new_zeros(()),
    )
    return values.reshape(
        -1,
        *plan.block_extents,
        values.shape[1],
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


def compile_compact_finite_product_chirplet_structure(
    geometry: sampled_fields.PackedSampledFieldGeometry,
    roots: PackedFiniteProductRootGeometry,
    block_extents: torch.Tensor,
    schedules: tuple[ProductRefinementSchedule, ...],
    temporal_axis_count: int,
) -> CompactFiniteProductChirpletStructure:
    """Compile one pyramid template per consecutive equal-layout root run."""

    extents = block_extents.to(
        dtype=torch.int64,
        device=geometry.domain_extents.device,
    )
    frequency_count = int(torch.prod(extents))
    emissions: list[CompactFiniteProductCoefficientEmission] = []
    document_groups: list[tuple[GeneratorGroup, ...]] = []
    document_count = geometry.document_offsets.shape[0] - 1
    root_document_offsets = roots.root_spans.document_offsets.to(
        device="cpu"
    ).tolist()
    for document in range(document_count):
        local_groups: list[GeneratorGroup] = []
        root_begin = root_document_offsets[document]
        root_end = root_document_offsets[document + 1]
        document_grid_extents = roots.placement.document_block_grid_extents[
            document
        ]
        declared_root_extents = roots.placement.document_root_block_extents[
            document
        ]
        root_coordinates = roots.placement.root_temporal_coordinates[
            root_begin:root_end
        ]
        block_grid_origins = document_grid_extents.new_zeros(
            (root_end - root_begin, document_grid_extents.shape[0])
        )
        block_grid_origins[:, :temporal_axis_count] = (
            root_coordinates
            * declared_root_extents[None, :temporal_axis_count]
        )
        effective_extent_values = torch.minimum(
            declared_root_extents[None],
            document_grid_extents[None] - block_grid_origins,
        ).to(device="cpu").tolist()
        axis_digit_counts = torch.bincount(
            schedules[document].stage_event_axis_ids,
            minlength=geometry.domain_extents.shape[1],
        )
        slot_base = 0
        document_row_count = 0
        local_root = 0
        while local_root < root_end - root_begin:
            effective_extent_tuple = tuple(
                effective_extent_values[local_root]
            )
            group_limit = local_root + 1
            while (
                group_limit < root_end - root_begin
                and tuple(effective_extent_values[group_limit])
                == effective_extent_tuple
            ):
                group_limit += 1
            repeat_count = group_limit - local_root
            effective_extents = extents.new_tensor(effective_extent_tuple)
            pyramid = compile_finite_product_pyramid_structure(
                effective_extents,
                [int(value) for value in axis_digit_counts],
                torch.zeros_like(effective_extents),
            )
            emission_begin = len(emissions)
            generator_row_count = 0
            generator_node_count = 0
            for emission in pyramid.emissions:
                node_count = math.prod(
                    axis.shape[0] for axis in emission.coordinate_axes
                )
                emissions.append(
                    CompactFiniteProductCoefficientEmission(
                        generator_row_origin=generator_row_count,
                        node_address_origin=generator_node_count,
                        stage=emission.stage,
                        axis_digit_counts=axis_digit_counts,
                        coordinate_axes=emission.coordinate_axes,
                        node_address=torch.cat(
                            (
                                extents.new_zeros(1),
                                extents.new_zeros(extents.shape[0]),
                                roots.placement.document_chirp_rates_q16[
                                    document
                                ],
                            ),
                            dim=0,
                        ),
                        node_ordinal_address_column=0,
                        coordinate_address_columns=(-1,) * extents.shape[0],
                        within_node_address_column=1,
                        within_node_address_extents=extents,
                        within_node_row_count=frequency_count,
                    )
                )
                generator_node_count += node_count
                generator_row_count += node_count * frequency_count
            local_groups.append(
                GeneratorGroup(
                    document_position=document,
                    generator_origin=local_root,
                    root_span_origin=root_begin + local_root,
                    root_count=repeat_count,
                    complete_row_origin=document_row_count,
                    row_count_per_root=generator_row_count,
                    node_address_origin=slot_base,
                    node_count_per_root=generator_node_count,
                    emission_begin=emission_begin,
                    emission_limit=len(emissions),
                    pyramid=pyramid,
                )
            )
            slot_base += repeat_count * generator_node_count
            document_row_count += repeat_count * generator_row_count
            local_root = group_limit
        document_groups.append(tuple(local_groups))
    return CompactFiniteProductChirpletStructure(
        analysis_plan=FiniteProductChirpletAnalysisPlan(
            block_extents=extents,
            temporal_axis_count=temporal_axis_count,
            root_placement=roots.placement,
        ),
        root_spans=roots.root_spans,
        document_groups=tuple(document_groups),
        emissions=tuple(emissions),
    )


def materialize_compact_finite_product_complete_rows(
    geometry: sampled_fields.PackedSampledFieldGeometry,
    compact: CompactFiniteProductChirpletStructure,
) -> ExplicitCoefficientDocumentLayout:
    """Expand one compact structure only for an explicit full frontier."""

    address_parts: list[torch.Tensor] = []
    coordinate_parts: list[torch.Tensor] = []
    root_parts: list[torch.Tensor] = []
    stage_parts: list[torch.Tensor] = []
    document_counts = [0] * (geometry.document_offsets.shape[0] - 1)
    for local_groups in compact.document_groups:
        for group in local_groups:
            for root_local in range(group.root_count):
                root_span_position = group.root_span_origin + root_local
                root_node_origin = (
                    group.node_address_origin
                    + root_local * group.node_count_per_root
                )
                for emission in compact.emissions[
                    group.emission_begin:group.emission_limit
                ]:
                    frequency_count = emission.within_node_row_count
                    node_count = math.prod(
                        axis.shape[0] for axis in emission.coordinate_axes
                    )
                    node_ordinals = torch.arange(
                        node_count,
                        dtype=torch.int64,
                        device=emission.node_address.device,
                    )
                    node_addresses, node_coordinates = (
                        lower_compact_finite_product_emission_nodes(
                            emission,
                            node_ordinals,
                            node_ordinals.new_full(
                                (node_count,),
                                root_node_origin + emission.node_address_origin,
                            ),
                        )
                    )
                    local = torch.arange(
                        frequency_count,
                        dtype=torch.int64,
                        device=emission.node_address.device,
                    )
                    addresses = node_addresses.repeat_interleave(
                        frequency_count,
                        dim=0,
                    )
                    addresses[
                        :,
                        emission.within_node_address_column:
                        emission.within_node_address_column
                        + emission.within_node_address_extents.shape[0],
                    ] = mixed_radix_coordinates(
                        local,
                        emission.within_node_address_extents,
                    ).repeat(node_count, 1)
                    row_count = node_count * frequency_count
                    address_parts.append(addresses)
                    coordinate_parts.append(
                        node_coordinates.repeat_interleave(
                            frequency_count, dim=0
                        )
                    )
                    root_parts.append(
                        addresses.new_full((row_count,), root_span_position)
                    )
                    stage_parts.append(
                        addresses.new_full((row_count,), emission.stage)
                    )
                    document_counts[group.document_position] += row_count
    refinement_coordinates = torch.cat(coordinate_parts)
    device = geometry.domain_extents.device
    rank = geometry.domain_extents.shape[1]
    addresses = torch.cat(address_parts)
    return ExplicitCoefficientDocumentLayout(
        addresses=addresses,
        refinement_coordinate_values=refinement_coordinates.reshape(-1),
        refinement_coordinate_offsets=torch.arange(
            0,
            refinement_coordinates.numel() + 1,
            rank,
            dtype=torch.int64,
            device=device,
        ),
        root_span_positions=torch.cat(root_parts),
        refinement_stages=torch.cat(stage_parts),
        document_offsets=exclusive_prefix_offsets(
            torch.tensor(document_counts, dtype=torch.int64, device=device)
        ),
        runtime_scalar_counts=geometry.runtime_scalar_counts * 2,
        address_column_counts=torch.full(
            (len(document_counts),),
            addresses.shape[1],
            dtype=torch.int64,
            device=device,
        ),
    )


def _generator_group(
    compact: CompactFiniteProductChirpletStructure,
    document: int,
    generator_position: int,
) -> GeneratorGroup:
    """Resolve one document-local root through compact consecutive groups."""

    for group in compact.document_groups[document]:
        if (
            group.generator_origin
            <= generator_position
            < group.generator_origin + group.root_count
        ):
            return group
    raise IndexError(
        f"generator {generator_position} is outside document {document}"
    )


def unrank_generator_rows(
    compact: CompactFiniteProductChirpletStructure,
    document: int,
    document_local_rows: torch.Tensor,
) -> FiniteProductChirpletDocumentValueSelection:
    """Unrank canonical root-major rows without a complete inverse table."""

    generator_positions = torch.empty_like(document_local_rows)
    generator_rows = torch.empty_like(document_local_rows)
    for group in compact.document_groups[document]:
        group_row_limit = (
            group.complete_row_origin
            + group.root_count * group.row_count_per_root
        )
        positions = torch.nonzero(
            document_local_rows.ge(group.complete_row_origin)
            & document_local_rows.lt(group_row_limit)
        ).flatten()
        group_rows = (
            document_local_rows.index_select(0, positions)
            - group.complete_row_origin
        )
        generator_positions.index_copy_(
            0,
            positions,
            torch.div(
                group_rows,
                group.row_count_per_root,
                rounding_mode="floor",
            ) + group.generator_origin,
        )
        generator_rows.index_copy_(
            0,
            positions,
            torch.remainder(group_rows, group.row_count_per_root),
        )
    return FiniteProductChirpletDocumentValueSelection(
        generator_positions,
        generator_rows,
    )


def _finite_product_generator_block_positions(
    plan: FiniteProductChirpletAnalysisPlan,
    group: GeneratorGroup,
    generator_position: int,
    root_local_positions: torch.Tensor,
) -> torch.Tensor:
    """Map bounded root-local leaves to document-local block ordinals."""

    root_local_coordinates = mixed_radix_coordinates(
        root_local_positions,
        group.pyramid.root_extents,
    )
    global_root = (
        group.root_span_origin
        + generator_position
        - group.generator_origin
    )
    block_grid_origin = plan.root_placement.document_block_grid_extents.new_zeros(
        plan.root_placement.document_block_grid_extents.shape[1]
    )
    block_grid_origin[:plan.temporal_axis_count] = (
        plan.root_placement.root_temporal_coordinates[global_root]
        * plan.root_placement.document_root_block_extents[
            group.document_position, :plan.temporal_axis_count
        ]
    )
    return mixed_radix_ordinals(
        root_local_coordinates + block_grid_origin[None],
        plan.root_placement.document_block_grid_extents[
            group.document_position
        ],
    )


def compile_finite_product_chirplet_requested_values(
    compact: CompactFiniteProductChirpletStructure,
    document_positions: torch.Tensor,
    selections: tuple[FiniteProductChirpletDocumentValueSelection, ...],
) -> FiniteProductChirpletRequestedValuePlan:
    """Compile active source blocks and generator reductions once per request."""

    match compact.analysis_plan:
        case FiniteProductChirpletAnalysisPlan() as plan:
            pass
        case unsupported:
            raise TypeError(
                f"unsupported finite-product analysis {unsupported!r}"
            )

    required: list[torch.Tensor] = []
    document_generator_positions: list[torch.Tensor] = []
    document_generator_request_positions: list[tuple[torch.Tensor, ...]] = []
    document_generator_relations: list[
        tuple[FiniteProductPyramidRequestedValueRelation, ...]
    ] = []
    document_request_counts: list[int] = []
    frequency_count = int(torch.prod(plan.block_extents))
    for document, selection in zip(
        document_positions.to(device="cpu").tolist(),
        selections,
        strict=True,
    ):
        block_parts: list[torch.Tensor] = []
        generator_request_parts: list[torch.Tensor] = []
        generator_relations: list[
            FiniteProductPyramidRequestedValueRelation
        ] = []
        active_generator_positions, request_generator_positions = torch.unique(
            selection.generator_positions,
            sorted=True,
            return_inverse=True,
        )
        generator_request_offsets = exclusive_prefix_offsets(
            torch.bincount(
                request_generator_positions,
                minlength=active_generator_positions.shape[0],
            )
        )
        grouped_request_positions = torch.argsort(
            request_generator_positions,
            stable=True,
        )
        for active_generator, local_generator in enumerate(
            active_generator_positions.to(device="cpu").tolist()
        ):
            group = _generator_group(
                compact, document, local_generator
            )
            request_positions = grouped_request_positions[
                generator_request_offsets[active_generator]:
                generator_request_offsets[active_generator + 1]
            ]
            requested_rows = selection.generator_row_positions.index_select(
                0, request_positions
            )
            relation = compile_finite_product_pyramid_requested_values(
                group.pyramid,
                requested_rows,
                frequency_count,
            )
            generator_request_parts.append(request_positions)
            generator_relations.append(relation)
            block_parts.append(
                _finite_product_generator_block_positions(
                    plan,
                    group,
                    local_generator,
                    relation.required_root_positions,
                )
            )
        required.append(torch.unique(torch.cat(block_parts), sorted=True))
        document_generator_request_positions.append(
            tuple(generator_request_parts)
        )
        document_generator_relations.append(tuple(generator_relations))
        document_generator_positions.append(active_generator_positions)
        document_request_counts.append(selection.generator_positions.shape[0])
    request_count_tensor = (
        plan.root_placement.document_chirp_rates_q16.new_tensor(
            document_request_counts
        )
    )
    block_count_tensor = (
        plan.root_placement.document_chirp_rates_q16.new_tensor(
            tuple(part.shape[0] for part in required)
        )
    )
    return FiniteProductChirpletRequestedValuePlan(
        document_positions=document_positions,
        block_positions=torch.cat(required),
        block_offsets=exclusive_prefix_offsets(block_count_tensor),
        document_generator_positions=tuple(document_generator_positions),
        document_generator_request_positions=tuple(
            document_generator_request_positions
        ),
        document_generator_relations=tuple(document_generator_relations),
        document_request_offsets=exclusive_prefix_offsets(
            request_count_tensor
        ),
    )


def analyze_selected_finite_product_chirplets(
    block_values: torch.Tensor,
    block_offsets: torch.Tensor,
    compact: CompactFiniteProductChirpletStructure,
    request_plan: FiniteProductChirpletRequestedValuePlan,
    request_count: int,
) -> torch.Tensor:
    """Evaluate requested generators/emissions without complete analysis.

    Source blocks are already restricted by ``request_plan``. Values are returned
    in each request's exact order, including duplicate complete-row requests.
    This operation intentionally has no support-RMS result: that scalar is a
    complete-document source operand and cannot be inferred from requested
    coefficients.
    """

    match compact.analysis_plan:
        case FiniteProductChirpletAnalysisPlan() as plan:
            pass
        case unsupported:
            raise TypeError(
                f"unsupported finite-product analysis {unsupported!r}"
            )

    frequency_count = int(torch.prod(plan.block_extents))
    runtime_scalar_count = block_values.shape[-1]
    values = block_values.new_empty(
        (request_count, runtime_scalar_count * 2)
    )
    for active_document, document in enumerate(
        request_plan.document_positions.to(device="cpu").tolist()
    ):
        request_start = request_plan.document_request_offsets[active_document]
        request_stop = request_plan.document_request_offsets[
            active_document + 1
        ]
        document_request_count = sum(
            part.shape[0]
            for part in request_plan.document_generator_request_positions[
                active_document
            ]
        )
        sorted_block_positions = request_plan.block_positions[
            request_plan.block_offsets[active_document]:
            request_plan.block_offsets[active_document + 1]
        ]
        sorted_block_values = block_values[
            block_offsets[active_document]:block_offsets[active_document + 1]
        ]
        block_spectra = _analyze_blocks(
            sorted_block_values,
            plan.block_extents,
            plan.root_placement.document_chirp_rates_q16[document][None].expand(
                sorted_block_positions.shape[0],
                -1,
            ),
            plan.temporal_axis_count,
        ).reshape(
            sorted_block_positions.shape[0],
            frequency_count,
            sorted_block_values.shape[-1],
        )
        document_values = sorted_block_values.new_empty(
            (
                document_request_count,
                sorted_block_values.shape[-1] * 2,
            )
        )
        for generator_position, request_positions, relation in zip(
            request_plan.document_generator_positions[
                active_document
            ].to(device="cpu").tolist(),
            request_plan.document_generator_request_positions[
                active_document
            ],
            request_plan.document_generator_relations[active_document],
            strict=True,
        ):
            group = _generator_group(
                compact, document, generator_position
            )
            spectrum_positions = torch.searchsorted(
                sorted_block_positions,
                _finite_product_generator_block_positions(
                    plan,
                    group,
                    generator_position,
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
            document_values.index_copy_(
                0,
                request_positions,
                requested_values,
            )
        values[request_start:request_stop] = document_values
    return values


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


def allocate_finite_product_chirplet_synthesis_accumulator(
    geometry: PackedIntegerDescriptorRows,
    complete_layout: PackedBasisLayout,
) -> FiniteProductChirpletSynthesisAccumulator:
    """Allocate one rank-generic sampled-field destination before decoding."""

    functional = recovered_finite_product_chirplet_functional(geometry)
    axis_records = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_AXIS_RECORD,
    )
    chirp_parts = []
    domain_parts = []
    document_count = complete_layout.rows.document_offsets.shape[0] - 1
    for document in range(document_count):
        axis_begin = int(functional.axis_document_offsets[document])
        axis_end = int(functional.axis_document_offsets[document + 1])
        rank = axis_end - axis_begin
        row_begin = int(complete_layout.rows.document_offsets[document])
        chirp_parts.append(
            complete_layout.rows.addresses[
                row_begin,
                rank + 1 : 2 * rank + 1,
            ]
        )
        domain_parts.append(
            functional.domain_extent_values[axis_begin:axis_end]
        )
    domain_extents = torch.stack(domain_parts)
    field_geometry = sampled_fields.packed_sampled_field_geometry(
        domain_extents,
        functional.runtime_scalar_counts,
    )
    return FiniteProductChirpletSynthesisAccumulator(
        functional=functional,
        axis_root_extents=axis_records.values[
            :, geometry_schema.AXIS_ROOT_EXTENT_COLUMN
        ],
        chirp_rate_values_q16=torch.cat(chirp_parts),
        reconstructed=sampled_fields.PackedSampledFields(
            values=torch.zeros(
                int(field_geometry.document_offsets[-1]),
                int(functional.runtime_scalar_counts.max()),
                dtype=torch.float32,
                device=geometry.values.device,
            ),
            geometry=field_geometry,
        ),
    )


def _accumulate_finite_product_chirplet_document_span_(
    destination: torch.Tensor,
    values: torch.Tensor,
    addresses: torch.Tensor,
    domain_extents: torch.Tensor,
    block_extents: torch.Tensor,
    declared_root_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor,
    temporal_axis_count: int,
) -> None:
    """Invert one document's bounded coefficient contribution in place."""

    rank = block_extents.shape[0]
    frequency_count = int(torch.prod(block_extents))
    grid_extents = torch.div(
        domain_extents + block_extents - 1,
        block_extents,
        rounding_mode="floor",
    )
    block_ordinals = addresses[
        :, FINITE_PRODUCT_BLOCK_ORDINAL_ADDRESS_COLUMN
    ]
    frequencies = addresses[:, 1 : rank + 1]
    scalar_capacity = destination.shape[1]
    complex_values = torch.view_as_complex(
        values[:, : 2 * scalar_capacity]
        .to(torch.float32)
        .reshape(values.shape[0], scalar_capacity, 2)
        .contiguous()
    )
    frequency_ordinals = mixed_radix_ordinals(frequencies, block_extents)
    buffered = torch.minimum(
        declared_root_extents[:temporal_axis_count],
        grid_extents[:temporal_axis_count],
    )
    root_grid = torch.div(
        grid_extents[:temporal_axis_count] + buffered - 1,
        buffered.clamp_min(1),
        rounding_mode="floor",
    )
    root_total = int(torch.prod(root_grid)) if temporal_axis_count else 1
    epochs = (
        mixed_radix_coordinates(
            torch.arange(
                root_total,
                dtype=torch.int64,
                device=destination.device,
            ),
            root_grid,
        )
        if temporal_axis_count
        else torch.zeros(
            1,
            0,
            dtype=torch.int64,
            device=destination.device,
        )
    )
    destination_field = destination.reshape(
        *(int(value) for value in domain_extents),
        scalar_capacity,
    )
    slot_cursor = 0
    for root in range(root_total):
        epoch = epochs[root]
        effective = torch.cat(
            (
                torch.minimum(
                    buffered,
                    grid_extents[:temporal_axis_count] - epoch * buffered,
                ),
                grid_extents[temporal_axis_count:],
            )
        )
        root_block_count = int(torch.prod(effective))
        root_positions = torch.nonzero(
            block_ordinals.ge(slot_cursor)
            & block_ordinals.lt(slot_cursor + root_block_count)
        ).flatten()
        match root_positions.shape[0]:
            case 0:
                slot_cursor += root_block_count
                continue
            case _:
                pass
        pyramid = compile_finite_product_pyramid_structure(
            effective,
            tuple(
                max(int(value) - 1, 0).bit_length()
                for value in declared_root_extents
            ),
            torch.zeros_like(effective),
        )
        inverse_plan = FiniteProductPyramidInversePlan(
            blocks=(
                FiniteProductPyramidInverseBlock(
                    leaf_positions=torch.arange(
                        root_block_count,
                        dtype=torch.int64,
                        device=destination.device,
                    ),
                    pyramid=pyramid,
                ),
            ),
            coefficient_slot_count=root_block_count,
            leaf_count=root_block_count,
            within_leaf_extents=(frequency_count,),
        )
        coefficient_slots = complex_values.new_zeros(
            (root_block_count * frequency_count, scalar_capacity)
        ).index_add_(
            0,
            (
                block_ordinals.index_select(0, root_positions) - slot_cursor
            )
            * frequency_count
            + frequency_ordinals.index_select(0, root_positions),
            complex_values.index_select(0, root_positions),
        )
        root_tensor = apply_finite_product_pyramid_inverse_plan(
            coefficient_slots,
            inverse_plan,
        )
        block_start = torch.cat(
            (
                epoch * buffered,
                torch.zeros_like(grid_extents[temporal_axis_count:]),
            )
        )
        sample_start = block_start * block_extents
        local_padded_extents = effective * block_extents
        sample_end = torch.minimum(
            sample_start + local_padded_extents,
            domain_extents,
        )
        local_domain_extents = sample_end - sample_start
        destination_slices = tuple(
            slice(int(start), int(end))
            for start, end in zip(sample_start, sample_end, strict=True)
        )
        coefficients = root_tensor.reshape(
            root_block_count,
            *(int(value) for value in block_extents),
            scalar_capacity,
        )
        destination_field[destination_slices].add_(
            _synthesize_document(
                coefficients,
                local_padded_extents,
                local_domain_extents,
                block_extents,
                chirp_rates_q16[None].expand(root_block_count, -1),
                temporal_axis_count,
            ).reshape(
                *(int(value) for value in local_domain_extents),
                scalar_capacity,
            )
        )
        slot_cursor += root_block_count


def accumulate_finite_product_chirplet_synthesis_span_(
    accumulator: FiniteProductChirpletSynthesisAccumulator,
    values: torch.Tensor,
    layout: PackedBasisLayout,
) -> None:
    """Fold one bounded decoder span into the sampled-field destination."""

    rows = layout.rows
    functional = accumulator.functional
    document_count = functional.axis_document_offsets.shape[0] - 1
    for document in range(document_count):
        positions = torch.nonzero(rows.document_ids.eq(document)).flatten()
        match positions.shape[0]:
            case 0:
                continue
            case _:
                pass
        axis_begin = int(functional.axis_document_offsets[document])
        axis_end = int(functional.axis_document_offsets[document + 1])
        match int(functional.boundary_identifiers[document]):
            case boundary if (
                boundary == PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY
            ):
                pass
            case unsupported:
                raise TypeError(
                    "unsupported recovered finite-product boundary "
                    f"{unsupported!r}"
                )
        output_begin = int(
            accumulator.reconstructed.geometry.document_offsets[document]
        )
        output_end = int(
            accumulator.reconstructed.geometry.document_offsets[document + 1]
        )
        _accumulate_finite_product_chirplet_document_span_(
            accumulator.reconstructed.values[output_begin:output_end],
            values.index_select(0, positions),
            rows.addresses.index_select(0, positions),
            functional.domain_extent_values[axis_begin:axis_end],
            functional.block_extent_values[axis_begin:axis_end],
            accumulator.axis_root_extents[axis_begin:axis_end],
            accumulator.chirp_rate_values_q16[axis_begin:axis_end],
            int(functional.temporal_axis_counts[document]),
        )


__all__ = [
    "CompactFiniteProductChirpletStructure",
    "CompactFiniteProductCoefficientEmission",
    "CHIRP_RATE_Q16_DENOMINATOR",
    "FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD",
    "FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD",
    "FINITE_PRODUCT_BLOCK_ORDINAL_ADDRESS_COLUMN",
    "PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY",
    "FiniteProductChirpletAnalysisPlan",
    "GeneratorGroup",
    "FiniteProductChirpletSynthesisAccumulator",
    "FiniteProductChirpletDocumentValueSelection",
    "FiniteProductChirpletRequestedValuePlan",
    "PackedFiniteProductRequestedSourceBlockPlan",
    "FiniteProductPyramidEmission",
    "FiniteProductPyramidInverseBlock",
    "FiniteProductPyramidInversePlan",
    "FiniteProductPyramidRequestedValueRelation",
    "FiniteProductPyramidStructure",
    "FiniteProductRootPlacement",
    "PackedFiniteProductRootGeometry",
    "PackedFiniteProductWindowSupport",
    "PackedFiniteProductWindowPyramidStructure",
    "FiniteProductWindowPyramidGenerator",
    "FiniteProductWindowGeneratorReference",
    "RecoveredFiniteProductChirpletFunctional",
    "analyze_selected_finite_product_chirplets",
    "accumulate_finite_product_chirplet_synthesis_span_",
    "allocate_finite_product_chirplet_synthesis_accumulator",
    "apply_finite_product_source_block_boundary",
    "apply_finite_product_pyramid_inverse_values",
    "apply_finite_product_pyramid_requested_values",
    "apply_finite_product_pyramid_values",
    "compile_compact_finite_product_chirplet_structure",
    "compile_finite_product_chirplet_requested_values",
    "compile_finite_product_pyramid_structure",
    "compile_finite_product_pyramid_requested_values",
    "finite_product_requested_source_block_plan",
    "lower_compact_finite_product_emission_nodes",
    "materialize_compact_finite_product_complete_rows",
    "recovered_finite_product_chirplet_functional",
    "apply_finite_product_pyramid_inverse_plan",
    "unrank_compact_finite_product_emission_coordinates",
    "unrank_generator_rows",
]
