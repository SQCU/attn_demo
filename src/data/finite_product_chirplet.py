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

Channels are the codomain: a field over ``R`` support axes with runtime width
``C`` emits coefficient rows with ``2C`` interleaved real/imaginary scalar
lanes.  Temporal axes are chirp-modulated orthonormal Fourier; spatial axes
are full-depth bounded orthonormal Haar wavelets.  The role comes only from
the declared temporal-axis count in geometry; no source kind, tensor
statistic, or address value participates.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from . import sampled_fields
from .basis_rows import PackedBasisLayout
from .finite_schedule import (
    CHIRP_RATE_Q16_DENOMINATOR,
    analyze_blocks,
    butterfly_fold,
    butterfly_unfold,
    exclusive_prefix_offsets,
    synthesize_blocks,
)
from .product_refinement import (
    PackedCausalRootSpans,
    ProductRefinementSchedule,
    mixed_radix_coordinates,
    mixed_radix_ordinals,
)
from .ragged_search_triton import find_ragged_segment
from .source_sampling import packed_owner_ids


FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD = 7200
PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY = 7201
FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD = 7202
FINITE_PRODUCT_BLOCK_ORDINAL_ADDRESS_COLUMN = 0


@triton.jit(
    do_not_specialize=["block_count", "block_value_count", "document_count"],
    do_not_specialize_on_alignment=["block_count", "block_value_count"],
)
def _lower_finite_product_source_blocks_kernel(
    requested_block_ordinals, requested_block_offsets, domain_extents, block_extents,
    source_domain_ordinals, boundary_mask,
    block_count, block_value_count, document_count,
    RANK: tl.constexpr, BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = position < block_count * block_value_count
    block = position // block_value_count
    remaining_local = (position - block * block_value_count).to(tl.int64)
    document = find_ragged_segment(requested_block_offsets, document_count, block, live)
    remaining_block = tl.load(requested_block_ordinals + block, mask=live, other=0).to(tl.int64)
    source_ordinal = tl.zeros(position.shape, tl.int64)
    source_stride = tl.full(position.shape, 1, tl.int64)
    inside = live
    for axis_from_end in range(RANK):
        axis = RANK - axis_from_end - 1
        domain_extent = tl.load(domain_extents + document * RANK + axis, mask=live, other=1).to(tl.int64)
        block_extent = tl.load(block_extents + axis).to(tl.int64)
        grid_extent = (domain_extent + block_extent - 1) // block_extent
        coordinate = remaining_block % grid_extent * block_extent + remaining_local % block_extent
        inside &= coordinate < domain_extent
        source_ordinal += coordinate * source_stride
        source_stride *= domain_extent
        remaining_block = remaining_block // grid_extent
        remaining_local = remaining_local // block_extent
    tl.store(source_domain_ordinals + position, tl.where(inside, source_ordinal, 0), mask=live)
    tl.store(boundary_mask + position, inside, mask=live)


class FiniteProductRootPlacement(NamedTuple):
    """Implicit document grids and the placement of each causal root."""

    root_temporal_coordinates: torch.Tensor
    document_block_grid_extents: torch.Tensor
    document_root_block_extents: torch.Tensor
    document_chirp_rates_q16: torch.Tensor


class PackedFiniteProductRootGeometry(NamedTuple):
    """Source-authored causal spans and their intact placement product."""

    root_spans: PackedCausalRootSpans
    placement: FiniteProductRootPlacement


class FiniteProductPyramidEmission(NamedTuple):
    """One value-free pyramid emission in coarse-to-fine generator order."""

    stage: int
    orientation: tuple[int, ...]
    coordinate_axes: tuple[torch.Tensor, ...]
    leaf_position_axes: tuple[torch.Tensor, ...]


class FiniteProductAxisFold(NamedTuple):
    """One sparse present-coordinate binary fold along an arbitrary axis."""

    child_coordinates: torch.Tensor
    child_anchor_leaf_positions: torch.Tensor
    parent_coordinates: torch.Tensor
    child_parent_positions: torch.Tensor
    parent_anchor_leaf_positions: torch.Tensor
    parent_even_child_positions: torch.Tensor
    parent_odd_child_positions: torch.Tensor
    pair_parent_positions: torch.Tensor


class FiniteProductPyramidStructure(NamedTuple):
    """Immutable butterfly topology and its ordered output slots."""

    leaf_extents: torch.Tensor
    source_leaf_axes: tuple[torch.Tensor, ...]
    stage_coordinate_axes: tuple[tuple[torch.Tensor, ...], ...]
    stage_folds: tuple[tuple[FiniteProductAxisFold, ...], ...]
    emissions: tuple[FiniteProductPyramidEmission, ...]


class PyramidInverseBlock(NamedTuple):
    """One compiled pyramid and its positions in a packed leaf relation."""

    leaf_positions: torch.Tensor
    pyramid_template_position: int
    pyramid: FiniteProductPyramidStructure


class PyramidInverse(NamedTuple):
    """One source-neutral row-slot to packed-leaf inverse plan."""

    blocks: tuple[PyramidInverseBlock, ...]
    coefficient_slot_count: int
    leaf_count: int
    within_leaf_extents: tuple[int, ...]


class PyramidBatch(NamedTuple):
    """Active generators sharing one immutable sparse pyramid template."""

    generator_positions: torch.Tensor
    request_positions: torch.Tensor
    request_generator_positions: torch.Tensor
    request_slot_positions: torch.Tensor
    request_frequency_positions: torch.Tensor
    pyramid: FiniteProductPyramidStructure


class AffineGeneratorRun(NamedTuple):
    """One source-neutral template placement over an affine generator run."""

    document_position: int
    generator_origin: int
    root_span_origin: int
    repeat_count: int
    root_span_stride: int
    complete_row_origin: int
    row_count_per_root: int
    node_address_origin: int
    node_count_per_root: int
    emission_begin: int
    emission_limit: int
    pyramid_template_position: int
    pyramid: FiniteProductPyramidStructure


class FiniteProductChirpletAnalysisPlan(NamedTuple):
    """Compact retained operands for arbitrary selected-row requests."""

    block_extents: torch.Tensor
    block_shape: tuple[int, ...]
    temporal_axis_count: int
    root_placement: FiniteProductRootPlacement


class FiniteProductEmission(NamedTuple):
    """One implicit Cartesian coefficient span in a shared root template."""

    generator_row_origin: int
    node_address_origin: int
    stage: int
    axis_digit_counts: torch.Tensor
    coordinate_axes: tuple[torch.Tensor, ...]
    address_axes: tuple[torch.Tensor, ...]
    address_axis_steps: tuple[torch.Tensor, ...]
    node_address: torch.Tensor
    node_ordinal_address_column: int
    coordinate_address_columns: tuple[int, ...]
    within_node_address_column: int
    within_node_address_extents: torch.Tensor
    within_node_row_count: int


class FiniteProductStructure(NamedTuple):
    """Analysis authority plus emission spans, without complete row lowering."""

    analysis_plan: object
    root_spans: PackedCausalRootSpans
    document_groups: tuple[tuple[AffineGeneratorRun, ...], ...]
    emissions: tuple[FiniteProductEmission, ...]


class FiniteProductRowSelection(NamedTuple):
    """Requested rows in source-local generator coordinates."""

    generator_positions: torch.Tensor
    generator_row_positions: torch.Tensor
    run_positions: torch.Tensor
    repeat_positions: torch.Tensor


class FiniteProductValueIndex(NamedTuple):
    """Immutable run placement and distinct sparse-pyramid templates."""

    run_document_ids: torch.Tensor
    run_generator_offsets: torch.Tensor
    run_root_span_origins: torch.Tensor
    run_root_span_strides: torch.Tensor
    run_leaf_shapes: torch.Tensor
    run_template_positions: torch.Tensor
    pyramids: tuple[FiniteProductPyramidStructure, ...]


class FiniteProductValuePlan(NamedTuple):
    """One packed active-generator support and request-order projection."""

    generator_run_positions: torch.Tensor
    generator_repeat_positions: torch.Tensor
    generator_document_ids: torch.Tensor
    generator_root_span_positions: torch.Tensor
    generator_leaf_offsets: torch.Tensor
    pyramid_batches: tuple[PyramidBatch, ...]
    request_count: int


class FiniteProductBlockRequest(NamedTuple):
    """Packed rank-generic source positions and terminal boundary mask."""

    document_positions: torch.Tensor
    block_document_positions: torch.Tensor
    geometry: sampled_fields.PackedSampledFieldGeometry
    source_domain_ordinals: torch.Tensor
    boundary_mask: torch.Tensor
    request_block_offsets: torch.Tensor
    block_extents: tuple[int, ...]


class FiniteProductSynthesis(NamedTuple):
    """Exact-dual operands decoded from the transmitted metadata header."""

    domain_extent_values: torch.Tensor
    block_extent_values: torch.Tensor
    axis_document_offsets: torch.Tensor
    temporal_axis_counts: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    boundary_identifiers: torch.Tensor


class FiniteProductSynthesisState(NamedTuple):
    """Mergeable exact-dual state for a disjoint decoder-row sweep."""

    functional: FiniteProductSynthesis
    axis_root_extents: torch.Tensor
    chirp_rate_values_q16: torch.Tensor
    reconstructed: sampled_fields.PackedSampledFields


def _complex_coefficient_rows(values: torch.Tensor, scalar_capacity: int) -> torch.Tensor:
    return torch.view_as_complex(
        values[:, : 2 * scalar_capacity].to(torch.float32).reshape(values.shape[0], scalar_capacity, 2).contiguous()
    )


def _anchor_children(fold: FiniteProductAxisFold) -> torch.Tensor:
    return torch.where(
        fold.parent_even_child_positions >= 0, fold.parent_even_child_positions, fold.parent_odd_child_positions,
    )


def _pair_children(fold: FiniteProductAxisFold) -> tuple[torch.Tensor, torch.Tensor]:
    pairs = fold.pair_parent_positions
    return (
        fold.parent_even_child_positions.index_select(0, pairs),
        fold.parent_odd_child_positions.index_select(0, pairs),
    )


def _compact_emission_coordinates(
    emission: FiniteProductEmission,
    local_node_ordinals: torch.Tensor,
    coordinate_extents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    coordinate_positions = mixed_radix_coordinates(local_node_ordinals, coordinate_extents)
    coordinates = torch.stack(
        tuple(axis.index_select(0, coordinate_positions[:, i]) for i, axis in enumerate(emission.coordinate_axes)),
        dim=1,
    )
    return coordinates, coordinate_positions


def lower_compact_finite_product_emission_nodes(
    emission: FiniteProductEmission,
    local_node_ordinals: torch.Tensor,
    node_address_origins: torch.Tensor,
    repeat_ordinals: torch.Tensor,
    coordinate_extents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unrank requested node coordinates and their explicit address projection."""

    coordinates, coordinate_positions = _compact_emission_coordinates(emission, local_node_ordinals, coordinate_extents)
    addresses = emission.node_address[None].expand(local_node_ordinals.shape[0], -1).clone()
    if emission.node_ordinal_address_column >= 0:
        addresses[:, emission.node_ordinal_address_column] += node_address_origins + local_node_ordinals
    for axis_position, address_column in enumerate(emission.coordinate_address_columns):
        if address_column >= 0:
            axis_positions = coordinate_positions[:, axis_position]
            addresses[:, address_column] = (
                emission.address_axes[axis_position].index_select(0, axis_positions)
                + repeat_ordinals * emission.address_axis_steps[axis_position].index_select(0, axis_positions)
            )
    return addresses, coordinates


def recovered_finite_product_chirplet_functional(geometry: PackedIntegerDescriptorRows) -> FiniteProductSynthesis:
    """Recover the finite-product functional without reopening source config."""

    axes = geometry_schema.select_records(geometry, geometry_schema.BASIS_GEOMETRY_AXIS_RECORD)
    sources = geometry_schema.select_records(geometry, geometry_schema.BASIS_GEOMETRY_SOURCE_RECORD)
    source_documents = packed_owner_ids(sources.document_row_offsets)
    local_tags = sources.values[:, geometry_schema.SOURCE_RECORD_LOCAL_TAG_COLUMN]
    header_positions = torch.nonzero(local_tags.eq(FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD)).flatten()
    axis_positions = torch.nonzero(local_tags.eq(FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD)).flatten()
    header_rows = sources.values.index_select(0, header_positions)
    axis_rows = sources.values.index_select(0, axis_positions)
    document_count = geometry.document_row_offsets.shape[0] - 1
    summaries = geometry_schema.summary_rows(geometry)
    return FiniteProductSynthesis(
        domain_extent_values=axes.values[:, geometry_schema.AXIS_EXTENT_COLUMN],
        block_extent_values=axis_rows[:, 3],
        axis_document_offsets=exclusive_prefix_offsets(
            torch.bincount(source_documents.index_select(0, axis_positions), minlength=document_count)
        ),
        temporal_axis_counts=header_rows[:, 4],
        runtime_scalar_counts=torch.div(summaries[:, geometry_schema.SUMMARY_RUNTIME_SCALAR_COUNT_COLUMN], 2, rounding_mode="floor"),
        boundary_identifiers=header_rows[:, 2],
    )


def _pyramid_branch_orientations(folds: tuple[FiniteProductAxisFold, ...]) -> list[tuple[int, ...]]:
    """Ordered nonzero orientation tuples for present sibling pairs only."""

    pairable = [int(fold.pair_parent_positions.shape[0] > 0) for fold in folds]
    orientations: list[tuple[int, ...]] = []
    for ordinal in range(1, math.prod(1 + p for p in pairable)):
        digits = []
        remaining = ordinal
        for p in reversed(pairable):
            base = 1 + p
            digits.append(remaining % base)
            remaining //= base
        orientations.append(tuple(reversed(digits)))
    return orientations


def _pyramid_emission_axes(
    folds: tuple[FiniteProductAxisFold, ...],
    orientation: tuple[int, ...],
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    coordinates, leaves = [], []
    for digit, fold in zip(orientation, folds, strict=True):
        child_positions = (
            fold.parent_odd_child_positions.index_select(0, fold.pair_parent_positions)
            if digit else _anchor_children(fold)
        )
        coordinates.append(fold.child_coordinates.index_select(0, child_positions))
        leaves.append(fold.child_anchor_leaf_positions.index_select(0, child_positions))
    return tuple(coordinates), tuple(leaves)


def _sparse_axis_fold(
    child_coordinates: torch.Tensor,
    child_anchor_leaves: torch.Tensor,
    *,
    active: bool,
) -> FiniteProductAxisFold:
    parent_values = torch.bitwise_right_shift(child_coordinates, 1) if active else child_coordinates
    parent_coordinates, child_parents = torch.unique_consecutive(parent_values, return_inverse=True)
    missing = child_parents.new_full((parent_coordinates.shape[0],), -1)
    even, odd = missing.clone(), missing.clone()
    child_positions = torch.arange(child_coordinates.shape[0], dtype=torch.int64, device=child_coordinates.device)
    if active:
        even_mask = torch.bitwise_and(child_coordinates, 1).eq(0)
        even.index_copy_(0, child_parents[even_mask], child_positions[even_mask])
        odd.index_copy_(0, child_parents[~even_mask], child_positions[~even_mask])
    else:
        even.index_copy_(0, child_parents, child_positions)
    anchor_children = torch.where(even >= 0, even, odd)
    return FiniteProductAxisFold(
        child_coordinates, child_anchor_leaves, parent_coordinates, child_parents,
        child_anchor_leaves.index_select(0, anchor_children), even, odd,
        torch.nonzero((even >= 0) & (odd >= 0)).flatten(),
    )


def _dense_coordinate_axes(extents: torch.Tensor, offsets: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Construct the exact dense coordinate relation for declared extents."""

    return tuple(
        offsets[axis] + torch.arange(int(extents[axis]), dtype=torch.int64, device=extents.device)
        for axis in range(extents.shape[0])
    )


def compile_sparse_pyramid(
    leaf_extents: torch.Tensor,
    declared_widths: list[int],
    coordinate_axes: tuple[torch.Tensor, ...],
) -> FiniteProductPyramidStructure:
    """Compile a present-coordinate butterfly without filling absent siblings."""

    rank = leaf_extents.shape[0]
    sorted_pairs = tuple(torch.sort(axis, stable=True) for axis in coordinate_axes)
    leaf_axes = tuple(values for values, _ in sorted_pairs)
    source_leaf_axes = tuple(positions for _, positions in sorted_pairs)
    stage_count = max(declared_widths, default=0)
    stage_axes: list[tuple[torch.Tensor, ...]] = [()] * (stage_count + 1)
    stage_leaf_axes: list[tuple[torch.Tensor, ...]] = [()] * (stage_count + 1)
    stage_folds: list[tuple[FiniteProductAxisFold, ...]] = [()] * (stage_count + 1)
    stage_axes[stage_count], stage_leaf_axes[stage_count] = leaf_axes, source_leaf_axes
    for stage in range(stage_count, 0, -1):
        folds = tuple(
            _sparse_axis_fold(child_axis, child_leaves, active=stage <= declared_widths[axis])
            for axis, (child_axis, child_leaves) in enumerate(zip(stage_axes[stage], stage_leaf_axes[stage], strict=True))
        )
        stage_folds[stage] = folds
        stage_axes[stage - 1] = tuple(fold.parent_coordinates for fold in folds)
        stage_leaf_axes[stage - 1] = tuple(fold.parent_anchor_leaf_positions for fold in folds)
    emissions = [FiniteProductPyramidEmission(0, (0,) * rank, stage_axes[0], stage_leaf_axes[0])]
    for stage in range(1, stage_count + 1):
        folds = stage_folds[stage]
        for orientation in _pyramid_branch_orientations(folds):
            emission_axes, emission_leaves = _pyramid_emission_axes(folds, orientation)
            emissions.append(FiniteProductPyramidEmission(stage, orientation, emission_axes, emission_leaves))
    return FiniteProductPyramidStructure(
        leaf_extents, source_leaf_axes, tuple(stage_axes), tuple(stage_folds), tuple(emissions),
    )


def _pyramid_leaf_shape(structure: FiniteProductPyramidStructure) -> tuple[int, ...]:
    """Return the immutable sparse leaf rectangle from retained tensor shapes."""

    return tuple(axis.shape[0] for axis in structure.source_leaf_axes)


def _pyramid_source_coordinate_axes(structure: FiniteProductPyramidStructure) -> tuple[torch.Tensor, ...]:
    """Recover actual source-coordinate axes in their original source order."""

    return tuple(
        coordinates.index_select(0, torch.argsort(source_order))
        for coordinates, source_order in zip(structure.stage_coordinate_axes[-1], structure.source_leaf_axes, strict=True)
    )


def _forward_finite_product_pyramid(leaf_values: torch.Tensor, structure: FiniteProductPyramidStructure) -> torch.Tensor:
    """Apply one sparse orthonormal pyramid and concatenate canonical slots."""

    rank = structure.leaf_extents.shape[0]
    trailing = leaf_values.shape[rank:]
    current = leaf_values
    for axis, source_positions in enumerate(structure.source_leaf_axes):
        current = current.index_select(axis, source_positions)
    root_orientation = (0,) * rank
    details: dict[tuple[int, tuple[int, ...]], torch.Tensor] = {}
    for stage in range(len(structure.stage_folds) - 1, 0, -1):
        branches: dict[tuple[int, ...], torch.Tensor] = {(): current}
        for axis, fold in enumerate(structure.stage_folds[stage]):
            folded: dict[tuple[int, ...], torch.Tensor] = {}
            parent_children = _anchor_children(fold)
            pair_parents = fold.pair_parent_positions
            has_pairs = pair_parents.shape[0] > 0
            even_children, odd_children = _pair_children(fold) if has_pairs else (None, None)
            for orientation, values in branches.items():
                smooth = values.index_select(axis, parent_children)
                if has_pairs:
                    smooth_pairs, detail = butterfly_fold(
                        values.index_select(axis, even_children), values.index_select(axis, odd_children),
                    )
                    smooth.index_copy_(axis, pair_parents, smooth_pairs)
                    folded[orientation + (1,)] = detail
                folded[orientation + (0,)] = smooth
            branches = folded
        current = branches[root_orientation]
        for orientation, values in branches.items():
            if orientation != root_orientation:
                details[(stage, orientation)] = values
    return torch.cat(tuple(
        (current if emission.stage == 0 else details[(emission.stage, emission.orientation)]).reshape(-1, *trailing)
        for emission in structure.emissions
    ))


def _invert_finite_product_pyramid(slot_values: torch.Tensor, structure: FiniteProductPyramidStructure) -> torch.Tensor:
    """Invert values through one already compiled pyramid structure."""

    stage_axes = structure.stage_coordinate_axes
    rank = structure.leaf_extents.shape[0]
    trailing = slot_values.shape[1:]
    coarse_shape = tuple(axis.shape[0] for axis in stage_axes[0])
    cursor = math.prod(coarse_shape)
    current = slot_values[:cursor].reshape(*coarse_shape, *trailing)
    slices: dict[tuple[int, tuple[int, ...]], torch.Tensor] = {}
    for emission in structure.emissions[1:]:
        extents = tuple(axis.shape[0] for axis in emission.coordinate_axes)
        count = math.prod(extents)
        slices[(emission.stage, emission.orientation)] = slot_values[cursor : cursor + count].reshape(*extents, *trailing)
        cursor += count
    for stage in range(1, len(stage_axes)):
        folds = structure.stage_folds[stage]
        branches: dict[tuple[int, ...], torch.Tensor] = {(0,) * rank: current}
        for emission in structure.emissions:
            if emission.stage == stage:
                branches[emission.orientation] = slices[(stage, emission.orientation)]
        for axis in range(rank - 1, -1, -1):
            fold = folds[axis]
            unfolded: dict[tuple[int, ...], list] = {}
            for orientation, tensor in branches.items():
                unfolded.setdefault(orientation[:axis], [None, None])[orientation[axis]] = tensor
            merged: dict[tuple[int, ...], torch.Tensor] = {}
            pair_parents = fold.pair_parent_positions
            has_pairs = pair_parents.shape[0] > 0
            even_children, odd_children = _pair_children(fold) if has_pairs else (None, None)
            for key, (smooth, detail) in unfolded.items():
                restored = smooth.index_select(axis, fold.child_parent_positions)
                if has_pairs:
                    smooth_pairs = smooth.index_select(axis, pair_parents)
                    even, odd = butterfly_unfold(smooth_pairs, torch.zeros_like(smooth_pairs) if detail is None else detail)
                    restored.index_copy_(axis, even_children, even)
                    restored.index_copy_(axis, odd_children, odd)
                merged[key] = restored
            branches = merged
        current = branches[()]
    for axis, source_positions in enumerate(structure.source_leaf_axes):
        current = current.index_select(axis, torch.argsort(source_positions))
    return current


def invert_pyramids(coefficient_slots: torch.Tensor, plan: PyramidInverse) -> torch.Tensor:
    """Batch every present template and scatter its disjoint inverse leaves."""

    within_leaf_count = math.prod(plan.within_leaf_extents)
    trailing = coefficient_slots.shape[1:]
    leaves = coefficient_slots.new_zeros((plan.leaf_count, *plan.within_leaf_extents, *trailing))
    template_blocks: dict[int, list[tuple[PyramidInverseBlock, int, int]]] = {}
    slot_begin = 0
    for block in plan.blocks:
        slot_limit = slot_begin + block.leaf_positions.shape[0] * within_leaf_count
        template_blocks.setdefault(block.pyramid_template_position, []).append((block, slot_begin, slot_limit))
        slot_begin = slot_limit
    for placements in template_blocks.values():
        block = placements[0][0]
        leaf_count = block.leaf_positions.shape[0]
        batch_count = len(placements)
        batched_slots = torch.cat(tuple(coefficient_slots[b:e] for _, b, e in placements)).reshape(
            batch_count, leaf_count, *plan.within_leaf_extents, *trailing,
        ).transpose(0, 1)
        restored = _invert_finite_product_pyramid(batched_slots, block.pyramid).movedim(
            len(block.pyramid.leaf_extents), 0,
        ).reshape(batch_count * leaf_count, *plan.within_leaf_extents, *trailing)
        leaves.index_copy_(0, torch.cat(tuple(b.leaf_positions for b, _, _ in placements)), restored)
    return leaves


def compile_finite_product_source_blocks(
    plan: FiniteProductChirpletAnalysisPlan,
    request: FiniteProductValuePlan,
    source_geometry: sampled_fields.PackedSampledFieldGeometry,
) -> FiniteProductBlockRequest:
    """Extend one source-neutral value plan with fixed-block source lowering."""

    extents = plan.block_extents.to(dtype=torch.int64)
    device = extents.device
    block_value_count = math.prod(plan.block_shape)
    document_positions, generator_doc_pos = torch.unique_consecutive(request.generator_document_ids, return_inverse=True)
    document_block_counts = request.generator_leaf_offsets.diff().new_zeros(document_positions.shape[0]).index_add(
        0, generator_doc_pos, request.generator_leaf_offsets.diff(),
    )
    offsets = exclusive_prefix_offsets(document_block_counts).to(dtype=torch.int64, device=device)
    requested_count = sum(b.generator_positions.shape[0] * math.prod(_pyramid_leaf_shape(b.pyramid)) for b in request.pyramid_batches)
    blocks = torch.empty(requested_count, dtype=torch.int64, device=device)
    block_document_positions = torch.empty_like(blocks)
    placement = plan.root_placement
    for batch in request.pyramid_batches:
        generators = batch.generator_positions
        leaf_shape = _pyramid_leaf_shape(batch.pyramid)
        leaf_count = math.prod(leaf_shape)
        leaf_positions = (
            request.generator_leaf_offsets.index_select(0, generators)[:, None]
            + torch.arange(leaf_count, dtype=torch.int64, device=device)[None]
        ).reshape(-1)
        local_coords = mixed_radix_coordinates(
            torch.arange(leaf_count, dtype=torch.int64, device=device),
            torch.tensor(leaf_shape, dtype=torch.int64, device=device),
        )
        source_coords = torch.stack(
            tuple(axis.index_select(0, local_coords[:, i]) for i, axis in enumerate(_pyramid_source_coordinate_axes(batch.pyramid))),
            dim=1,
        )
        template_docs = request.generator_document_ids.index_select(0, generators)
        roots = request.generator_root_span_positions.index_select(0, generators)
        block_origins = source_coords.new_zeros((generators.shape[0], source_coords.shape[1]))
        block_origins[:, : plan.temporal_axis_count] = (
            placement.root_temporal_coordinates.index_select(0, roots)
            * placement.document_root_block_extents.index_select(0, template_docs)[:, : plan.temporal_axis_count]
        )
        template_coords = (source_coords[None] + block_origins[:, None]).reshape(-1, source_coords.shape[1])
        template_grid = placement.document_block_grid_extents.index_select(0, template_docs)[:, None].expand(-1, leaf_count, -1).reshape_as(template_coords)
        blocks.index_copy_(0, leaf_positions, mixed_radix_ordinals(template_coords, template_grid))
        block_document_positions.index_copy_(0, leaf_positions, template_docs[:, None].expand(-1, leaf_count).reshape(-1))
    projected_docs = document_positions.to(dtype=torch.int64, device=device)
    domains = source_geometry.domain_extents.index_select(0, projected_docs).to(dtype=torch.int64, device=device)
    position_count = blocks.shape[0] * block_value_count
    source_domain_ordinals = torch.empty(position_count, dtype=torch.int64, device=device)
    boundary_mask = torch.empty(position_count, dtype=torch.bool, device=device)
    _lower_finite_product_source_blocks_kernel[(triton.cdiv(position_count, 256),)](
        blocks, offsets, domains, extents, source_domain_ordinals, boundary_mask,
        blocks.shape[0], block_value_count, domains.shape[0], RANK=extents.shape[0], BLOCK=256, num_warps=8,
    )
    return FiniteProductBlockRequest(
        document_positions=projected_docs,
        block_document_positions=block_document_positions,
        geometry=source_geometry._replace(
            document_offsets=exclusive_prefix_offsets(offsets.diff() * block_value_count),
            domain_extents=domains,
            runtime_scalar_counts=source_geometry.runtime_scalar_counts.index_select(0, projected_docs),
        ),
        source_domain_ordinals=source_domain_ordinals,
        boundary_mask=boundary_mask,
        request_block_offsets=offsets,
        block_extents=plan.block_shape,
    )


def apply_finite_product_source_block_boundary(
    plan: FiniteProductBlockRequest,
    source_values: sampled_fields.PackedSampledFields,
) -> torch.Tensor:
    """Mask terminal cells and shape all requested blocks in one operation."""

    values = torch.where(plan.boundary_mask[:, None], source_values.values, source_values.values.new_zeros(()))
    return values.reshape(-1, *plan.block_extents, values.shape[1])


def compile_compact_finite_product_chirplet_structure(
    geometry: sampled_fields.PackedSampledFieldGeometry,
    roots: PackedFiniteProductRootGeometry,
    block_extents: torch.Tensor,
    schedules: tuple[ProductRefinementSchedule, ...],
    temporal_axis_count: int,
) -> FiniteProductStructure:
    """Compile one pyramid template per consecutive equal-layout root run."""

    extents = block_extents.to(dtype=torch.int64, device=geometry.domain_extents.device)
    frequency_count = int(torch.prod(extents))
    emissions: list[FiniteProductEmission] = []
    document_groups: list[tuple[AffineGeneratorRun, ...]] = []
    pyramid_templates: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[int, FiniteProductPyramidStructure]] = {}
    root_offsets = roots.root_spans.document_offsets.to(device="cpu").tolist()
    zeros_rank = extents.new_zeros(extents.shape[0])
    zeros_one = extents.new_zeros(1)
    for document in range(geometry.document_offsets.shape[0] - 1):
        local_groups: list[AffineGeneratorRun] = []
        root_begin, root_end = root_offsets[document], root_offsets[document + 1]
        grid_extents = roots.placement.document_block_grid_extents[document]
        declared_roots = roots.placement.document_root_block_extents[document]
        origins = grid_extents.new_zeros((root_end - root_begin, grid_extents.shape[0]))
        origins[:, :temporal_axis_count] = (
            roots.placement.root_temporal_coordinates[root_begin:root_end] * declared_roots[None, :temporal_axis_count]
        )
        effective_values = torch.minimum(declared_roots[None], grid_extents[None] - origins).to(device="cpu").tolist()
        axis_digit_counts = torch.bincount(schedules[document].stage_event_axis_ids, minlength=geometry.domain_extents.shape[1])
        axis_widths = tuple(int(v) for v in axis_digit_counts)
        node_address = torch.cat((zeros_one, zeros_rank, roots.placement.document_chirp_rates_q16[document]), dim=0)
        slot_base = document_row_count = local_root = 0
        while local_root < root_end - root_begin:
            eff_tuple = tuple(effective_values[local_root])
            group_limit = local_root + 1
            while group_limit < root_end - root_begin and tuple(effective_values[group_limit]) == eff_tuple:
                group_limit += 1
            repeat_count = group_limit - local_root
            template_key = (eff_tuple, axis_widths)
            if template_key not in pyramid_templates:
                eff_t = extents.new_tensor(eff_tuple)
                pyramid_templates[template_key] = (
                    len(pyramid_templates),
                    compile_sparse_pyramid(eff_t, list(axis_widths), _dense_coordinate_axes(eff_t, torch.zeros_like(eff_t))),
                )
            template_pos, pyramid = pyramid_templates[template_key]
            emission_begin = len(emissions)
            gen_rows = gen_nodes = 0
            for emission in pyramid.emissions:
                node_count = math.prod(axis.shape[0] for axis in emission.coordinate_axes)
                emissions.append(FiniteProductEmission(
                    gen_rows, gen_nodes, emission.stage, axis_digit_counts,
                    emission.coordinate_axes, emission.coordinate_axes,
                    tuple(torch.zeros_like(axis) for axis in emission.coordinate_axes),
                    node_address, 0, (-1,) * extents.shape[0], 1, extents, frequency_count,
                ))
                gen_nodes += node_count
                gen_rows += node_count * frequency_count
            local_groups.append(AffineGeneratorRun(
                document, local_root, root_begin + local_root, repeat_count, 1,
                document_row_count, gen_rows, slot_base, gen_nodes,
                emission_begin, len(emissions), template_pos, pyramid,
            ))
            slot_base += repeat_count * gen_nodes
            document_row_count += repeat_count * gen_rows
            local_root = group_limit
        document_groups.append(tuple(local_groups))
    return FiniteProductStructure(
        FiniteProductChirpletAnalysisPlan(extents, tuple(int(v) for v in extents), temporal_axis_count, roots.placement),
        roots.root_spans, tuple(document_groups), tuple(emissions),
    )


def compile_finite_product_value_plan(
    index: FiniteProductValueIndex,
    run_positions: torch.Tensor,
    repeat_positions: torch.Tensor,
    generator_row_positions: torch.Tensor,
    frequency_count: int,
) -> FiniteProductValuePlan:
    """Compile active generators and one request projection per pyramid."""

    gen_positions, request_generators = torch.unique(
        index.run_generator_offsets.index_select(0, run_positions) + repeat_positions,
        sorted=True, return_inverse=True,
    )
    gen_runs = torch.searchsorted(index.run_generator_offsets[1:], gen_positions, right=True)
    gen_repeats = gen_positions - index.run_generator_offsets.index_select(0, gen_runs)
    del gen_positions
    gen_docs = index.run_document_ids.index_select(0, gen_runs)
    gen_leaf_offsets = exclusive_prefix_offsets(index.run_leaf_shapes.index_select(0, gen_runs).prod(1))
    gen_roots = (
        index.run_root_span_origins.index_select(0, gen_runs)
        + gen_repeats * index.run_root_span_strides.index_select(0, gen_runs)
    )
    gen_templates = index.run_template_positions.index_select(0, gen_runs)
    gen_order = torch.argsort(gen_templates, stable=True)
    active_templates, tmpl_gen_counts = torch.unique_consecutive(gen_templates.index_select(0, gen_order), return_counts=True)
    tmpl_gen_offsets = exclusive_prefix_offsets(tmpl_gen_counts)
    req_templates = gen_templates.index_select(0, request_generators)
    req_order = torch.argsort(req_templates, stable=True)
    ordered_req_templates = req_templates.index_select(0, req_order)
    spans = torch.stack((
        active_templates, tmpl_gen_offsets[:-1], tmpl_gen_offsets[1:],
        torch.searchsorted(ordered_req_templates, active_templates),
        torch.searchsorted(ordered_req_templates, active_templates, right=True),
    ), dim=1).to(device="cpu").tolist()
    batches = []
    for tmpl_pos, g_begin, g_limit, r_begin, r_limit in spans:
        generators = gen_order[g_begin:g_limit]
        requests = req_order[r_begin:r_limit]
        req_rows = generator_row_positions.index_select(0, requests)
        batches.append(PyramidBatch(
            generators, requests,
            torch.searchsorted(generators, request_generators.index_select(0, requests)),
            torch.div(req_rows, frequency_count, rounding_mode="floor"),
            torch.remainder(req_rows, frequency_count),
            index.pyramids[tmpl_pos],
        ))
    return FiniteProductValuePlan(
        gen_runs, gen_repeats, gen_docs, gen_roots, gen_leaf_offsets, tuple(batches), generator_row_positions.shape[0],
    )


def evaluate_finite_product_value_plan(leaf_values: torch.Tensor, request_plan: FiniteProductValuePlan) -> torch.Tensor:
    """Apply each present pyramid once and gather values in request order."""

    frequency_count = leaf_values.shape[1]
    scalar_count = leaf_values.shape[-1]
    values = leaf_values.real.new_empty((request_plan.request_count, scalar_count * 2))
    for batch in request_plan.pyramid_batches:
        leaf_shape = _pyramid_leaf_shape(batch.pyramid)
        leaf_positions = (
            request_plan.generator_leaf_offsets.index_select(0, batch.generator_positions)[:, None]
            + torch.arange(math.prod(leaf_shape), dtype=torch.int64, device=leaf_values.device)[None]
        )
        leaves = leaf_values.index_select(0, leaf_positions.reshape(-1)).reshape(
            batch.generator_positions.shape[0], *leaf_shape, frequency_count, scalar_count,
        ).movedim(0, batch.pyramid.leaf_extents.shape[0])
        slots = _forward_finite_product_pyramid(leaves, batch.pyramid).movedim(1, 0)
        selected = slots[batch.request_generator_positions, batch.request_slot_positions, batch.request_frequency_positions]
        values.index_copy_(0, batch.request_positions, torch.view_as_real(selected).reshape(selected.shape[0], scalar_count * 2))
    return values


def analyze_selected_finite_product_chirplets(
    block_values: torch.Tensor,
    plan: FiniteProductChirpletAnalysisPlan,
    request_plan: FiniteProductValuePlan,
    source_blocks: FiniteProductBlockRequest,
) -> torch.Tensor:
    """Analyze requested fixed blocks, then evaluate the shared value plan."""

    spectra = analyze_blocks(
        block_values, plan.block_extents,
        plan.root_placement.document_chirp_rates_q16.index_select(0, source_blocks.block_document_positions),
        plan.temporal_axis_count,
    ).reshape(block_values.shape[0], math.prod(plan.block_shape), block_values.shape[-1])
    return evaluate_finite_product_value_plan(spectra, request_plan)


def _unblock_tensor(blocks: torch.Tensor, padded_extents: torch.Tensor, block_extents: torch.Tensor) -> torch.Tensor:
    domain_rank = block_extents.shape[0]
    grid_extents = torch.div(padded_extents, block_extents, rounding_mode="floor")
    separated = blocks.reshape(*(int(v) for v in grid_extents), *(int(v) for v in block_extents), blocks.shape[-1])
    axes = tuple(v for axis in range(domain_rank) for v in (axis, domain_rank + axis)) + (2 * domain_rank,)
    return separated.permute(axes).reshape(*(int(v) for v in padded_extents), blocks.shape[-1])


def _synthesize_document(
    coefficients: torch.Tensor,
    padded_extents: torch.Tensor,
    domain_extents: torch.Tensor,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor,
    temporal_axis_count: int,
) -> torch.Tensor:
    padded = _unblock_tensor(synthesize_blocks(coefficients, block_extents, chirp_rates_q16, temporal_axis_count), padded_extents, block_extents)
    return padded[tuple(slice(0, int(v)) for v in domain_extents)].reshape(-1, coefficients.shape[-1])


def allocate_finite_product_chirplet_synthesis_accumulator(
    geometry: PackedIntegerDescriptorRows,
    complete_layout: PackedBasisLayout,
) -> FiniteProductSynthesisState:
    """Allocate one rank-generic sampled-field destination before decoding."""

    functional = recovered_finite_product_chirplet_functional(geometry)
    axis_records = geometry_schema.select_records(geometry, geometry_schema.BASIS_GEOMETRY_AXIS_RECORD)
    chirp_parts, domain_parts = [], []
    for document in range(complete_layout.rows.document_offsets.shape[0] - 1):
        a0, a1 = int(functional.axis_document_offsets[document]), int(functional.axis_document_offsets[document + 1])
        rank = a1 - a0
        row_begin = int(complete_layout.rows.document_offsets[document])
        chirp_parts.append(complete_layout.rows.addresses[row_begin, rank + 1 : 2 * rank + 1])
        domain_parts.append(functional.domain_extent_values[a0:a1])
    field_geometry = sampled_fields.packed_sampled_field_geometry(torch.stack(domain_parts), functional.runtime_scalar_counts)
    return FiniteProductSynthesisState(
        functional,
        axis_records.values[:, geometry_schema.AXIS_ROOT_EXTENT_COLUMN],
        torch.cat(chirp_parts),
        sampled_fields.PackedSampledFields(
            torch.zeros(int(field_geometry.document_offsets[-1]), int(functional.runtime_scalar_counts.max()), dtype=torch.float32, device=geometry.values.device),
            field_geometry,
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
    grid_extents = torch.div(domain_extents + block_extents - 1, block_extents, rounding_mode="floor")
    block_ordinals = addresses[:, FINITE_PRODUCT_BLOCK_ORDINAL_ADDRESS_COLUMN]
    scalar_capacity = destination.shape[1]
    complex_values = _complex_coefficient_rows(values, scalar_capacity)
    frequency_ordinals = mixed_radix_ordinals(addresses[:, 1 : rank + 1], block_extents)
    buffered = torch.minimum(declared_root_extents[:temporal_axis_count], grid_extents[:temporal_axis_count])
    root_grid = torch.div(grid_extents[:temporal_axis_count] + buffered - 1, buffered.clamp_min(1), rounding_mode="floor")
    root_total = int(torch.prod(root_grid)) if temporal_axis_count else 1
    epochs = (
        mixed_radix_coordinates(torch.arange(root_total, dtype=torch.int64, device=destination.device), root_grid)
        if temporal_axis_count else torch.zeros(1, 0, dtype=torch.int64, device=destination.device)
    )
    destination_field = destination.reshape(*(int(v) for v in domain_extents), scalar_capacity)
    widths = tuple(max(int(v) - 1, 0).bit_length() for v in declared_root_extents)
    slot_cursor = 0
    for root in range(root_total):
        epoch = epochs[root]
        effective = torch.cat((torch.minimum(buffered, grid_extents[:temporal_axis_count] - epoch * buffered), grid_extents[temporal_axis_count:]))
        root_block_count = int(torch.prod(effective))
        root_positions = torch.nonzero(block_ordinals.ge(slot_cursor) & block_ordinals.lt(slot_cursor + root_block_count)).flatten()
        if root_positions.shape[0]:
            pyramid = compile_sparse_pyramid(effective, list(widths), _dense_coordinate_axes(effective, torch.zeros_like(effective)))
            inverse_plan = PyramidInverse(
                (PyramidInverseBlock(torch.arange(root_block_count, dtype=torch.int64, device=destination.device), 0, pyramid),),
                root_block_count, root_block_count, (frequency_count,),
            )
            slots = complex_values.new_zeros((root_block_count * frequency_count, scalar_capacity)).index_add_(
                0,
                (block_ordinals.index_select(0, root_positions) - slot_cursor) * frequency_count
                + frequency_ordinals.index_select(0, root_positions),
                complex_values.index_select(0, root_positions),
            )
            sample_start = torch.cat((epoch * buffered, torch.zeros_like(grid_extents[temporal_axis_count:]))) * block_extents
            local_padded = effective * block_extents
            sample_end = torch.minimum(sample_start + local_padded, domain_extents)
            local_domain = sample_end - sample_start
            coefficients = invert_pyramids(slots, inverse_plan).reshape(root_block_count, *(int(v) for v in block_extents), scalar_capacity)
            destination_field[tuple(slice(int(s), int(e)) for s, e in zip(sample_start, sample_end, strict=True))].add_(
                _synthesize_document(
                    coefficients, local_padded, local_domain, block_extents,
                    chirp_rates_q16[None].expand(root_block_count, -1), temporal_axis_count,
                ).reshape(*(int(v) for v in local_domain), scalar_capacity)
            )
        slot_cursor += root_block_count


def accumulate_finite_product_chirplet_synthesis_span_(
    accumulator: FiniteProductSynthesisState,
    values: torch.Tensor,
    layout: PackedBasisLayout,
) -> None:
    """Fold one bounded decoder span into the sampled-field destination."""

    rows, functional = layout.rows, accumulator.functional
    for document in range(functional.axis_document_offsets.shape[0] - 1):
        positions = torch.nonzero(rows.document_ids.eq(document)).flatten()
        if not positions.shape[0]:
            continue
        boundary = int(functional.boundary_identifiers[document])
        if boundary != PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY:
            raise TypeError(f"unsupported recovered finite-product boundary {boundary!r}")
        a0, a1 = int(functional.axis_document_offsets[document]), int(functional.axis_document_offsets[document + 1])
        o0, o1 = int(accumulator.reconstructed.geometry.document_offsets[document]), int(accumulator.reconstructed.geometry.document_offsets[document + 1])
        _accumulate_finite_product_chirplet_document_span_(
            accumulator.reconstructed.values[o0:o1], values.index_select(0, positions), rows.addresses.index_select(0, positions),
            functional.domain_extent_values[a0:a1], functional.block_extent_values[a0:a1],
            accumulator.axis_root_extents[a0:a1], accumulator.chirp_rate_values_q16[a0:a1],
            int(functional.temporal_axis_counts[document]),
        )


__all__ = [
    "FiniteProductStructure",
    "FiniteProductEmission",
    "CHIRP_RATE_Q16_DENOMINATOR",
    "FINITE_PRODUCT_CHIRPLET_ALGEBRA_RECORD",
    "FINITE_PRODUCT_CHIRPLET_AXIS_OPERAND_RECORD",
    "PERIODIC_BLOCK_ZERO_EXTENDED_TERMINAL_BOUNDARY",
    "FiniteProductChirpletAnalysisPlan",
    "AffineGeneratorRun",
    "FiniteProductSynthesisState",
    "FiniteProductRowSelection",
    "FiniteProductValuePlan",
    "FiniteProductBlockRequest",
    "PyramidInverseBlock",
    "PyramidInverse",
    "FiniteProductPyramidStructure",
    "FiniteProductRootPlacement",
    "PackedFiniteProductRootGeometry",
    "analyze_selected_finite_product_chirplets",
    "accumulate_finite_product_chirplet_synthesis_span_",
    "allocate_finite_product_chirplet_synthesis_accumulator",
    "apply_finite_product_source_block_boundary",
    "compile_compact_finite_product_chirplet_structure",
    "compile_finite_product_value_plan",
    "compile_sparse_pyramid",
    "compile_finite_product_source_blocks",
    "evaluate_finite_product_value_plan",
    "lower_compact_finite_product_emission_nodes",
    "invert_pyramids",
]
