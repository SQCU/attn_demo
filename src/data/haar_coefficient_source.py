"""Exact spatial Haar rows lowered through the shared declared-document path."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_geometry import stacked_axis_records
from .basis_rejection import (
    EdgeDomain,
    PackedCompactCoefficientRacePrefix,
    PackedCompactCoefficientRowBlocks,
    PackedEdgeRowSegments,
    select_activation_rank_node_budget,
)
from .basis_rows import PackedBasisRowLayout, TaskBasisLayoutSelection
from .basis_rows import PackedBasisRefinementTopology
from .document_lowering import (
    CompleteTaskBasisDocumentLayout,
    ExplicitCoefficientDocumentLayout,
    PackedGeometryPayloadRows,
    TaskBasisDocumentLayoutTemplateCache,
    TaskBasisDocumentLayoutTemplateKey,
    TaskBasisGeometryLayout,
    complete_task_basis_document_layout,
    lower_declared_document_layout,
)
from .haar_source_form import HAAR_SYNTHESIS_LEVEL_COUNT_RECORD
from .product_refinement import (
    PackedCausalRootSpans,
    PackedProductRefinementSchedules,
    ProductRefinementIndex,
    dyadic_product_morton_ranks,
    dyadic_product_schedule,
    leading_bases,
    lexicographic_relation_order,
    plane_morton_order,
    refinement_schedule_event_rows,
)
from .source_sampling import exclusive_prefix_offsets, packed_owner_ids


# CONSOLIDATION (2026-08-28): root ordering comes from the one header-owned
# declared-schedule order; the deleted fixed-2-D morton module is not a
# permissible source of orderings.


HAAR_SUPPORT_AXIS_COUNT = 2
HAAR_TEMPORAL_AXIS_COUNT = 0
HAAR_MAXIMUM_COMPACT_LEVEL_COUNT = 62


class PackedHaarDocumentSupport(NamedTuple):
    """One packed ragged Haar address relation and its document geometry."""

    source_shapes: torch.Tensor
    level_counts: torch.Tensor
    addresses: torch.Tensor
    address_offsets: torch.Tensor


class PackedCompactHaarTaskBasisLayout(NamedTuple):
    """Implicit dense Haar planes and their dyadic row-interval lowering."""

    source_shapes: torch.Tensor
    level_counts: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    maximum_level_count: int
    runtime_scalar_capacity: int
    document_row_offsets: torch.Tensor
    mandatory_row_counts: torch.Tensor
    mandatory_row_count: int
    mandatory_complete_row_positions: torch.Tensor
    plane_document_ids: torch.Tensor
    plane_basis_rounds: torch.Tensor
    plane_orientations: torch.Tensor
    plane_heights: torch.Tensor
    plane_widths: torch.Tensor
    plane_complete_row_origins: torch.Tensor
    blocks: PackedCompactCoefficientRowBlocks


class _CompactHaarTaskBasisDocumentTemplate(NamedTuple):
    """One immutable document view into a batched compact-layout compile."""

    layout: PackedCompactHaarTaskBasisLayout
    document_position: int
    plane_begin: int
    plane_limit: int
    block_begin: int
    block_limit: int
    mandatory_begin: int
    mandatory_limit: int
    level_count: int
    runtime_scalar_count: int


def _haar_document_level_counts(
    source_shapes: torch.Tensor,
    level_counts: int | torch.Tensor,
    device: torch.device | str,
) -> torch.Tensor:
    """Realize the scalar-or-per-document Haar depth operand once."""

    if source_shapes.ndim != 2 or source_shapes.shape[1] != 2:
        raise TypeError("Haar source shapes must be one packed [D, 2] tensor")
    if source_shapes.shape[0] == 0:
        raise ValueError("a Haar layout requires at least one source document")
    if bool(source_shapes.le(0).any().to(device="cpu")):
        raise ValueError("Haar source dimensions must be positive")
    match level_counts:
        case int() as shared_level_count:
            document_level_counts = torch.full(
                (source_shapes.shape[0],),
                shared_level_count,
                dtype=torch.int64,
                device=device,
            )
        case torch.Tensor() as document_level_counts if (
            document_level_counts.dtype == torch.int64
            and document_level_counts.shape == (source_shapes.shape[0],)
        ):
            document_level_counts = document_level_counts.to(device=device)
        case unsupported:
            raise TypeError(
                "Haar levels must be one int64 value per source document, "
                f"got {unsupported!r}"
            )
    if bool(document_level_counts.lt(0).any().to(device="cpu")):
        raise ValueError("Haar level counts must be nonnegative")
    return document_level_counts


def _haar_detail_shapes(
    source_shape: tuple[int, int],
    level_count: int,
) -> tuple[
    tuple[
        tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
        ...,
    ],
    tuple[int, int],
]:
    """Return coarse-to-fine detail shapes and the approximation shape."""

    detail_shapes = []
    height, width = source_shape
    for _ in range(level_count):
        low_height = (height + 1) // 2
        low_width = (width + 1) // 2
        high_height = height // 2
        high_width = width // 2
        detail_shapes.append(
            (
                (low_height, high_width),
                (high_height, low_width),
                (high_height, high_width),
            )
        )
        height, width = low_height, low_width
    detail_shapes.reverse()
    return tuple(detail_shapes), (height, width)


def _haar_root_addresses(
    root_height: int,
    root_width: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Enumerate approximation roots in the declared plane order."""

    root_order, _ = plane_morton_order(root_height, root_width, device)
    return torch.stack(
        (
            torch.zeros_like(root_order),
            torch.div(root_order, root_width, rounding_mode="floor"),
            torch.remainder(root_order, root_width),
            torch.zeros_like(root_order),
        ),
        dim=1,
    )


def _complete_haar_address_document(
    source_shape: tuple[int, int],
    level_count: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Enumerate dense Haar support as one producer of explicit addresses."""

    detail_shapes, (root_height, root_width) = _haar_detail_shapes(
        source_shape,
        level_count,
    )
    address_parts = [_haar_root_addresses(root_height, root_width, device)]
    for basis_round, orientation_shapes in enumerate(detail_shapes, start=1):
        for orientation, (height, width) in enumerate(
            orientation_shapes,
            start=1,
        ):
            rows, columns = torch.meshgrid(
                torch.arange(height, dtype=torch.int64, device=device),
                torch.arange(width, dtype=torch.int64, device=device),
                indexing="ij",
            )
            flat_rows = rows.reshape(-1)
            flat_columns = columns.reshape(-1)
            address_parts.append(
                torch.stack(
                    (
                        torch.full_like(flat_rows, basis_round),
                        flat_rows,
                        flat_columns,
                        torch.full_like(flat_rows, orientation),
                    ),
                    dim=1,
                )
            )
    return torch.cat(address_parts)


def _haar_runtime_scalar_counts(
    runtime_scalar_count: int | torch.Tensor,
    document_count: int,
    device: torch.device | str,
) -> torch.Tensor:
    match runtime_scalar_count:
        case int() as scalar_count if scalar_count > 0:
            counts = torch.full(
                (document_count,),
                scalar_count,
                dtype=torch.int64,
                device=device,
            )
        case torch.Tensor() as declared:
            counts = declared.to(dtype=torch.int64, device=device).reshape(-1)
        case unsupported:
            raise TypeError(
                f"unsupported Haar runtime scalar declaration {unsupported!r}"
            )
    if counts.shape != (document_count,) or bool(counts.le(0).any()):
        raise ValueError(
            "Haar runtime scalar counts must be one positive value per document"
        )
    return counts


def compile_compact_haar_task_basis_layout(
    source_shapes: torch.Tensor,
    level_counts: int | torch.Tensor,
    runtime_scalar_count: int | torch.Tensor,
    device: torch.device | str,
    template_cache: TaskBasisDocumentLayoutTemplateCache,
) -> PackedCompactHaarTaskBasisLayout:
    """Pack cached value-free Haar plane and block declarations."""

    target_device = torch.device(device)
    declared_shapes = torch.as_tensor(
        source_shapes,
        dtype=torch.int64,
        device="cpu",
    )
    declared_levels = _haar_document_level_counts(
        declared_shapes,
        level_counts,
        "cpu",
    )
    declared_scalar_counts = _haar_runtime_scalar_counts(
        runtime_scalar_count,
        declared_shapes.shape[0],
        "cpu",
    )
    if bool(declared_levels.gt(HAAR_MAXIMUM_COMPACT_LEVEL_COUNT).any()):
        raise ValueError("compact Haar depth must fit exact int64 dyadic extents")
    ordered_keys = []
    declarations = {}
    for source_shape, level_count, document_scalar_count in zip(
        declared_shapes.tolist(),
        declared_levels.tolist(),
        declared_scalar_counts.tolist(),
        strict=True,
    ):
        height, width = map(int, source_shape)
        levels = int(level_count)
        scalar_count = int(document_scalar_count)
        key = TaskBasisDocumentLayoutTemplateKey(
            geometry=(HAAR_SUPPORT_AXIS_COUNT, height, width),
            refinement=(HAAR_SYNTHESIS_LEVEL_COUNT_RECORD, levels),
            boundary=(HAAR_TEMPORAL_AXIS_COUNT, scalar_count),
            device=target_device,
        )
        ordered_keys.append(key)
        declarations.setdefault(key, ((height, width), levels, scalar_count))

    templates = {}
    missing_keys = []
    for key in declarations:
        match template_cache.find(key, _CompactHaarTaskBasisDocumentTemplate):
            case _CompactHaarTaskBasisDocumentTemplate() as template:
                templates[key] = template
            case None:
                missing_keys.append(key)
    match tuple(missing_keys):
        case ():
            pass
        case missing:
            missing_declarations = tuple(declarations[key] for key in missing)
            compiled = _compile_uncached_compact_haar_task_basis_layout(
                tuple(declaration[0] for declaration in missing_declarations),
                tuple(declaration[1] for declaration in missing_declarations),
                tuple(declaration[2] for declaration in missing_declarations),
                target_device,
            )
            relation_counts = tuple(
                _compact_haar_document_relation_counts(shape, levels)
                for shape, levels, _scalar_count in missing_declarations
            )
            plane_counts = tuple(counts[0] for counts in relation_counts)
            block_counts = tuple(counts[1] for counts in relation_counts)
            mandatory_counts = tuple(counts[2] for counts in relation_counts)
            plane_bases = leading_bases(plane_counts)
            block_bases = leading_bases(block_counts)
            mandatory_bases = leading_bases(mandatory_counts)
            for missing_position, (
                key,
                (_shape, levels, scalar_count),
                plane_begin,
                plane_count,
                block_begin,
                block_count,
                mandatory_begin,
                mandatory_count,
            ) in enumerate(
                zip(
                    missing,
                    missing_declarations,
                    plane_bases,
                    plane_counts,
                    block_bases,
                    block_counts,
                    mandatory_bases,
                    mandatory_counts,
                    strict=True,
                )
            ):
                template = _CompactHaarTaskBasisDocumentTemplate(
                    layout=compiled,
                    document_position=missing_position,
                    plane_begin=plane_begin,
                    plane_limit=plane_begin + plane_count,
                    block_begin=block_begin,
                    block_limit=block_begin + block_count,
                    mandatory_begin=mandatory_begin,
                    mandatory_limit=mandatory_begin + mandatory_count,
                    level_count=levels,
                    runtime_scalar_count=scalar_count,
                )
                templates[key] = template_cache.retain(key, template)
    return _pack_compact_haar_task_basis_layout_templates(
        tuple(templates[key] for key in ordered_keys)
    )


def _compact_haar_document_relation_counts(
    source_shape: tuple[int, int],
    level_count: int,
) -> tuple[int, int, int]:
    """Return exact live-plane and dyadic-block counts from CPU geometry."""

    detail_shapes, root_shape = _haar_detail_shapes(source_shape, level_count)
    plane_count = 1 + sum(
        height > 0 and width > 0
        for orientation_shapes in detail_shapes
        for height, width in orientation_shapes
    )
    blocks = _compact_haar_document_block_declarations(
        source_shape,
        level_count,
    )
    return (
        plane_count,
        len(blocks),
        sum(
            count
            for _plane, _origin, count, _complete, stage in blocks
            if stage == 0
        ),
    )


def _compact_haar_document_block_declarations(
    source_shape: tuple[int, int],
    level_count: int,
) -> tuple[tuple[int, int, int, int, int], ...]:
    """Partition implicit planes into dyadic constant-effective-stage runs."""

    detail_shapes, root_shape = _haar_detail_shapes(source_shape, level_count)
    planes = [(0, 0, *root_shape)]
    planes.extend(
        (basis_round, orientation, height, width)
        for basis_round, orientation_shapes in enumerate(detail_shapes, start=1)
        for orientation, (height, width) in enumerate(
            orientation_shapes,
            start=1,
        )
        if height > 0 and width > 0
    )
    run_declarations: list[tuple[int, int, int, int, int]] = []
    plane_origin = 0
    for plane_position, (basis_round, orientation, height, width) in enumerate(
        planes
    ):
        match basis_round:
            case 0:
                stage_runs = ((0, height * width, 0),)
            case _:
                column_breaks = {0, width}
                row_breaks = {0, height}
                for ancestor_distance in range(1, basis_round):
                    ancestor_height, ancestor_width = detail_shapes[
                        basis_round - ancestor_distance - 1
                    ][orientation - 1]
                    row_breaks.add(
                        min(height, ancestor_height << ancestor_distance)
                    )
                    column_breaks.add(
                        min(width, ancestor_width << ancestor_distance)
                    )
                ordered_breaks = tuple(sorted(column_breaks))
                ordered_row_breaks = tuple(sorted(row_breaks))
                row_runs: list[tuple[int, int, int]] = []
                for row_begin, row_limit in zip(
                    ordered_row_breaks,
                    ordered_row_breaks[1:],
                    strict=True,
                ):
                    column_runs: list[tuple[int, int, int]] = []
                    for column_begin, column_limit in zip(
                        ordered_breaks,
                        ordered_breaks[1:],
                        strict=True,
                    ):
                        stage = 0
                        for ancestor_distance in range(1, basis_round):
                            ancestor_height, ancestor_width = detail_shapes[
                                basis_round - ancestor_distance - 1
                            ][orientation - 1]
                            if (
                                ancestor_height == 0
                                or ancestor_width == 0
                                or (row_begin >> ancestor_distance)
                                >= ancestor_height
                                or (column_begin >> ancestor_distance)
                                >= ancestor_width
                            ):
                                break
                            stage = ancestor_distance
                        count = column_limit - column_begin
                        match column_runs:
                            case [*before, (previous_origin, previous_count, previous_stage)] if (
                                previous_stage == stage
                                and previous_origin + previous_count == column_begin
                            ):
                                column_runs = [
                                    *before,
                                    (previous_origin, previous_count + count, stage),
                                ]
                            case _:
                                column_runs.append((column_begin, count, stage))
                    match column_runs:
                        case [(0, column_count, stage)] if column_count == width:
                            row_runs.append(
                                (
                                    row_begin * width,
                                    (row_limit - row_begin) * width,
                                    stage,
                                )
                            )
                        case _:
                            for row in range(row_begin, row_limit):
                                row_runs.extend(
                                    (row * width + origin, count, stage)
                                    for origin, count, stage in column_runs
                                )
                coalesced_runs: list[tuple[int, int, int]] = []
                for origin, count, stage in row_runs:
                    match coalesced_runs:
                        case [*before, (previous_origin, previous_count, previous_stage)] if (
                            previous_stage == stage
                            and previous_origin + previous_count == origin
                        ):
                            coalesced_runs = [
                                *before,
                                (previous_origin, previous_count + count, stage),
                            ]
                        case _:
                            coalesced_runs.append((origin, count, stage))
                stage_runs = tuple(coalesced_runs)
        for run_origin, run_count, stage in stage_runs:
            chunk_origin = run_origin
            for bit in range(run_count.bit_length() - 1, -1, -1):
                chunk_count = 1 << bit
                if run_count & chunk_count:
                    run_declarations.append(
                        (
                            plane_position,
                            chunk_origin,
                            chunk_count,
                            plane_origin + chunk_origin,
                            stage,
                        )
                    )
                    chunk_origin += chunk_count
        plane_origin += height * width
    return tuple(run_declarations)


def _compile_haar_edge_domain(
    source_shapes: tuple[tuple[int, int], ...],
    level_counts: tuple[int, ...],
    descriptor_width: int,
    runtime_scalar_counts: torch.Tensor,
    document_row_offsets: torch.Tensor,
    plane_document_ids: torch.Tensor,
    plane_basis_rounds: torch.Tensor,
    plane_orientations: torch.Tensor,
    plane_heights: torch.Tensor,
    plane_widths: torch.Tensor,
    plane_complete_row_origins: torch.Tensor,
    blocks: PackedCompactCoefficientRowBlocks,
) -> EdgeDomain:
    """Author the present Haar graph without materializing row addresses."""

    device = document_row_offsets.device
    document_count = len(source_shapes)
    axis_geometry = []
    schedules = []
    schedule_events = []
    source_geometry = []
    for source_shape, level_count in zip(
        source_shapes, level_counts, strict=True
    ):
        stage_count = max(level_count - 1, 0)
        refinement_extent = 1 << stage_count
        schedule = dyadic_product_schedule(
            torch.tensor(
                (refinement_extent, refinement_extent),
                dtype=torch.int64,
                device=device,
            ),
            temporal_axis_count=HAAR_TEMPORAL_AXIS_COUNT,
        )
        events = refinement_schedule_event_rows(schedule)
        axis_ordinals = torch.arange(
            HAAR_SUPPORT_AXIS_COUNT,
            dtype=torch.int64,
            device=device,
        )
        axis_geometry.append(stacked_axis_records((
            axis_ordinals,
            axis_ordinals.new_tensor(source_shape),
            torch.full_like(axis_ordinals, refinement_extent),
            torch.zeros_like(axis_ordinals),
            torch.ones_like(axis_ordinals),
            torch.ones_like(axis_ordinals),
            torch.ones_like(axis_ordinals),
            torch.zeros_like(axis_ordinals),
            torch.full_like(axis_ordinals, stage_count),
        )))
        schedules.append(schedule)
        schedule_events.append(events)
        source_geometry.append(torch.tensor(
            ((HAAR_SYNTHESIS_LEVEL_COUNT_RECORD, level_count),),
            dtype=torch.int64,
            device=device,
        ))
    schedule_event_counts = document_row_offsets.new_tensor(
        tuple(schedule.stage_event_axis_ids.shape[0] for schedule in schedules)
    )
    packed_schedules = PackedProductRefinementSchedules(
        event_stages=torch.cat(tuple(
            packed_owner_ids(schedule.stage_event_offsets)
            for schedule in schedules
        )),
        event_axis_ids=torch.cat(tuple(
            schedule.stage_event_axis_ids for schedule in schedules
        )),
        event_axis_digit_ordinals=torch.cat(tuple(
            schedule.stage_event_axis_digit_ordinals for schedule in schedules
        )),
        event_radices=torch.cat(tuple(
            schedule.stage_event_radices for schedule in schedules
        )),
        document_event_offsets=exclusive_prefix_offsets(schedule_event_counts),
    )
    geometry = TaskBasisGeometryLayout(
        temporal_axis_counts=document_row_offsets.new_zeros(document_count),
        axis_geometry=PackedGeometryPayloadRows(
            torch.cat(tuple(axis_geometry)),
            exclusive_prefix_offsets(document_row_offsets.new_full(
                (document_count,), HAAR_SUPPORT_AXIS_COUNT
            )),
        ),
        refinement_stage_counts=document_row_offsets.new_tensor(tuple(
            max(level_count - 1, 0) for level_count in level_counts
        )),
        refinement_schedule=PackedGeometryPayloadRows(
            torch.cat(tuple(schedule_events)),
            exclusive_prefix_offsets(schedule_event_counts),
        ),
        source_geometry=PackedGeometryPayloadRows(
            torch.cat(tuple(source_geometry)),
            exclusive_prefix_offsets(document_row_offsets.new_ones(
                document_count
            )),
        ),
        descriptor_width=descriptor_width,
    )

    plane_counts = plane_heights * plane_widths
    plane_offsets = exclusive_prefix_offsets(plane_counts)
    source_planes = packed_owner_ids(plane_offsets)
    row_count = sum(height * width for height, width in source_shapes)
    source_positions = torch.arange(
        row_count,
        dtype=torch.int64,
        device=device,
    )
    plane_local_positions = source_positions - plane_offsets.index_select(
        0, source_planes
    )
    source_documents = plane_document_ids.index_select(0, source_planes)
    source_basis_rounds = plane_basis_rounds.index_select(0, source_planes)
    source_orientations = plane_orientations.index_select(0, source_planes)
    source_widths = plane_widths.index_select(0, source_planes)
    source_rows = torch.div(
        plane_local_positions,
        source_widths,
        rounding_mode="floor",
    )
    source_columns = torch.remainder(
        plane_local_positions,
        source_widths,
    )
    block_populations = blocks.row_counts * blocks.repeat_counts
    source_stages = torch.repeat_interleave(
        blocks.refinement_stages,
        block_populations,
        output_size=row_count,
    )

    plane_key_stride = 4 * (max(level_counts) + 1)
    plane_keys = (
        plane_document_ids * plane_key_stride
        + plane_basis_rounds * 4
        + plane_orientations
    )
    root_basis_rounds = source_basis_rounds - source_stages
    root_plane_keys = (
        source_documents * plane_key_stride
        + root_basis_rounds * 4
        + source_orientations
    )
    root_planes = torch.searchsorted(plane_keys, root_plane_keys)
    root_complete_positions = (
        document_row_offsets.index_select(0, source_documents)
        + plane_complete_row_origins.index_select(0, root_planes)
        + torch.bitwise_right_shift(source_rows, source_stages)
        * plane_widths.index_select(0, root_planes)
        + torch.bitwise_right_shift(source_columns, source_stages)
    )
    source_roots = source_stages.eq(0)
    root_storage_positions = source_positions[source_roots]
    root_documents = source_documents[source_roots]
    root_document_offsets = exclusive_prefix_offsets(torch.bincount(
        root_documents,
        minlength=document_count,
    ))
    root_positions = torch.searchsorted(
        root_storage_positions,
        root_complete_positions,
    )
    root_ordinals = torch.arange(
        root_storage_positions.shape[0],
        dtype=torch.int64,
        device=device,
    ) - root_document_offsets.index_select(0, root_documents)
    root_spans = PackedCausalRootSpans(
        temporal_precedence_key_values=document_row_offsets.new_empty(0),
        temporal_precedence_key_offsets=document_row_offsets.new_zeros(
            root_storage_positions.shape[0] + 1
        ),
        source_root_ordinals=root_ordinals,
        document_ids=root_documents,
        document_offsets=root_document_offsets,
    )

    refinement_extents = torch.bitwise_left_shift(
        torch.ones_like(source_stages), source_stages
    )
    morton_ordinals = dyadic_product_morton_ranks(
        torch.stack((
            torch.remainder(source_rows, refinement_extents),
            torch.remainder(source_columns, refinement_extents),
        ), dim=1),
        refinement_extents[:, None].expand(-1, HAAR_SUPPORT_AXIS_COUNT),
    )
    causal_order = lexicographic_relation_order(torch.stack((
        source_documents,
        source_stages,
        root_ordinals.index_select(0, root_positions),
        morton_ordinals,
    ), dim=1))
    source_to_node = torch.empty_like(causal_order)
    source_to_node.index_copy_(
        0,
        causal_order,
        torch.arange(row_count, dtype=torch.int64, device=device),
    )
    ordered_documents = source_documents.index_select(0, causal_order)
    ordered_stages = source_stages.index_select(0, causal_order)
    ordered_root_positions = root_positions.index_select(0, causal_order)
    ordered_morton = morton_ordinals.index_select(0, causal_order)

    parent_source_positions = torch.full_like(source_positions, -1)
    child_source_positions = source_positions[~source_roots]
    parent_plane_keys = (
        source_documents[~source_roots] * plane_key_stride
        + (source_basis_rounds[~source_roots] - 1) * 4
        + source_orientations[~source_roots]
    )
    parent_planes = torch.searchsorted(plane_keys, parent_plane_keys)
    parent_source_positions[~source_roots] = (
        document_row_offsets.index_select(
            0, source_documents[~source_roots]
        )
        + plane_complete_row_origins.index_select(0, parent_planes)
        + torch.bitwise_right_shift(source_rows[~source_roots], 1)
        * plane_widths.index_select(0, parent_planes)
        + torch.bitwise_right_shift(source_columns[~source_roots], 1)
    )
    ordered_parent_sources = parent_source_positions.index_select(
        0, causal_order
    )
    parent_positions = torch.where(
        ordered_parent_sources >= 0,
        source_to_node.index_select(0, ordered_parent_sources.clamp_min(0)),
        ordered_parent_sources,
    )
    child_nodes = source_to_node.index_select(0, child_source_positions)
    child_parent_nodes = parent_positions.index_select(0, child_nodes)
    edge_order = lexicographic_relation_order(torch.stack((
        child_parent_nodes,
        ordered_morton.index_select(0, child_nodes),
    ), dim=1))
    child_positions = child_nodes.index_select(0, edge_order)
    child_parents = child_parent_nodes.index_select(0, edge_order)
    child_offsets = exclusive_prefix_offsets(torch.bincount(
        child_parents,
        minlength=row_count,
    ))
    child_sources = causal_order.index_select(0, child_positions)
    edge_digits = torch.stack((
        torch.bitwise_and(source_rows.index_select(0, child_sources), 1),
        torch.bitwise_and(source_columns.index_select(0, child_sources), 1),
    ), dim=1)
    edge_count = child_positions.shape[0]
    index = ProductRefinementIndex(
        root_spans=root_spans,
        schedules=packed_schedules,
        original_node_positions=torch.arange(
            row_count, dtype=torch.int64, device=device
        ),
        node_root_span_positions=ordered_root_positions,
        node_source_root_ordinals=root_ordinals.index_select(
            0, ordered_root_positions
        ),
        node_stages=ordered_stages,
        node_morton_ordinals=ordered_morton,
        parent_positions=parent_positions,
        child_offsets=child_offsets,
        child_positions=child_positions,
        edge_digit_values=edge_digits.reshape(-1),
        edge_digit_offsets=torch.arange(
            0, edge_count * HAAR_SUPPORT_AXIS_COUNT + 1,
            HAAR_SUPPORT_AXIS_COUNT,
            dtype=torch.int64,
            device=device,
        ),
        coefficient_row_positions=causal_order,
        coefficient_node_positions=torch.arange(
            row_count, dtype=torch.int64, device=device
        ),
        node_coefficient_offsets=torch.arange(
            row_count + 1, dtype=torch.int64, device=device
        ),
    )
    edge_documents = ordered_documents.index_select(0, child_positions)
    return EdgeDomain(
        topology=PackedBasisRefinementTopology(
            index=index,
            node_mandatory=ordered_stages.eq(0),
        ),
        geometry=geometry,
        row_segments=PackedEdgeRowSegments(
            row_count=row_count,
            document_row_offsets=document_row_offsets,
            edge_document_ids=edge_documents,
            edge_positions=torch.arange(
                edge_count, dtype=torch.int64, device=device
            ),
            row_origins=(
                child_sources
                - document_row_offsets.index_select(0, edge_documents)
            ),
            row_counts=document_row_offsets.new_ones(edge_count),
            repeat_counts=document_row_offsets.new_ones(edge_count),
            repeat_strides=document_row_offsets.new_ones(edge_count),
        ),
        runtime_scalar_counts=runtime_scalar_counts,
        address_column_counts=document_row_offsets.new_full(
            (document_count,), 4
        ),
    )


def compile_haar_edge_domain(
    layout: PackedCompactHaarTaskBasisLayout,
    descriptor_width: int,
) -> EdgeDomain:
    """Compile the complete present-edge graph only for epsilon inference.

    The ordinary compact layout deliberately retains neither this graph nor an
    optional placeholder for it. Configuration realization calls this
    operation only for a current or frozen epsilon PDF policy.
    """

    source_shapes = tuple(
        tuple(map(int, source_shape))
        for source_shape in layout.source_shapes.to(device="cpu").tolist()
    )
    level_counts = tuple(map(
        int,
        layout.level_counts.to(device="cpu").tolist(),
    ))
    return _compile_haar_edge_domain(
        source_shapes,
        level_counts,
        descriptor_width,
        layout.runtime_scalar_counts,
        layout.document_row_offsets,
        layout.plane_document_ids,
        layout.plane_basis_rounds,
        layout.plane_orientations,
        layout.plane_heights,
        layout.plane_widths,
        layout.plane_complete_row_origins,
        layout.blocks,
    )


def _compile_uncached_compact_haar_task_basis_layout(
    source_shapes: tuple[tuple[int, int], ...],
    level_counts: tuple[int, ...],
    runtime_scalar_counts: tuple[int, ...],
    device: torch.device,
) -> PackedCompactHaarTaskBasisLayout:
    """Compile every distinct cold declaration in one vectorized relation."""

    shapes = torch.tensor(source_shapes, dtype=torch.int64, device=device)
    levels = torch.tensor(level_counts, dtype=torch.int64, device=device)
    scalar_counts = torch.tensor(
        runtime_scalar_counts,
        dtype=torch.int64,
        device=device,
    )
    maximum_level = max(level_counts)
    runtime_scalar_capacity = max(runtime_scalar_counts)
    basis_rounds = torch.cat((
        levels.new_zeros(1),
        torch.arange(
            1, maximum_level + 1, dtype=torch.int64, device=device
        ).repeat_interleave(3),
    ))
    orientations = torch.cat((
        levels.new_zeros(1),
        torch.arange(1, 4, dtype=torch.int64, device=device).repeat(
            maximum_level
        ),
    ))
    plane_count = basis_rounds.shape[0]
    document_count = shapes.shape[0]
    plane_basis = basis_rounds[None].expand(document_count, plane_count)
    plane_orientation = orientations[None].expand_as(plane_basis)
    plane_documents = torch.arange(
        document_count, dtype=torch.int64, device=device
    )[:, None].expand_as(plane_basis)

    root_divisors = torch.bitwise_left_shift(
        torch.ones_like(levels), levels
    )
    root_heights = torch.div(
        shapes[:, 0] + root_divisors - 1,
        root_divisors,
        rounding_mode="floor",
    )
    root_widths = torch.div(
        shapes[:, 1] + root_divisors - 1,
        root_divisors,
        rounding_mode="floor",
    )
    detail_shift = (levels[:, None] - plane_basis).clamp_min(0)
    detail_divisors = torch.bitwise_left_shift(
        torch.ones_like(detail_shift), detail_shift
    )
    input_heights = torch.div(
        shapes[:, 0, None] + detail_divisors - 1,
        detail_divisors,
        rounding_mode="floor",
    )
    input_widths = torch.div(
        shapes[:, 1, None] + detail_divisors - 1,
        detail_divisors,
        rounding_mode="floor",
    )
    low_heights = torch.div(input_heights + 1, 2, rounding_mode="floor")
    low_widths = torch.div(input_widths + 1, 2, rounding_mode="floor")
    high_heights = torch.div(input_heights, 2, rounding_mode="floor")
    high_widths = torch.div(input_widths, 2, rounding_mode="floor")
    detail_heights = torch.where(
        plane_orientation.eq(1), low_heights, high_heights
    )
    detail_widths = torch.where(
        plane_orientation.eq(2), low_widths, high_widths
    )
    plane_heights = torch.where(
        plane_basis.eq(0), root_heights[:, None], detail_heights
    )
    plane_widths = torch.where(
        plane_basis.eq(0), root_widths[:, None], detail_widths
    )
    valid_planes = plane_basis.le(levels[:, None]) & plane_heights.gt(0) & (
        plane_widths > 0
    )
    plane_row_counts = torch.where(
        valid_planes,
        plane_heights * plane_widths,
        torch.zeros_like(plane_heights),
    )
    plane_origins = plane_row_counts.cumsum(1) - plane_row_counts
    document_row_counts = plane_row_counts.sum(1)
    document_row_offsets = exclusive_prefix_offsets(document_row_counts)
    block_declaration_documents = tuple(
        _compact_haar_document_block_declarations(shape, level_count)
        for shape, level_count in zip(
            source_shapes,
            level_counts,
            strict=True,
        )
    )
    mandatory_position_documents = tuple(
        tuple(
            complete_origin + local_position
            for (
                _plane,
                _plane_origin,
                count,
                complete_origin,
                stage,
            ) in declarations
            if stage == 0
            for local_position in range(count)
        )
        for declarations in block_declaration_documents
    )
    mandatory_row_counts = shapes.new_tensor(tuple(
        len(positions) for positions in mandatory_position_documents
    ))

    live = valid_planes.flatten()
    live_documents = plane_documents.flatten()[live]
    live_basis = plane_basis.flatten()[live]
    live_orientations = plane_orientation.flatten()[live]
    live_heights = plane_heights.flatten()[live]
    live_widths = plane_widths.flatten()[live]
    live_origins = plane_origins.flatten()[live]
    block_counts_by_document = tuple(map(len, block_declaration_documents))
    plane_counts_by_document = tuple(
        declarations[-1][0] + 1
        for declarations in block_declaration_documents
    )
    block_counts = shapes.new_tensor(tuple(
        declaration[2]
        for declarations in block_declaration_documents
        for declaration in declarations
    ))
    block_complete_origins = shapes.new_tensor(tuple(
        declaration[3]
        for declarations in block_declaration_documents
        for declaration in declarations
    ))
    block_stages = shapes.new_tensor(tuple(
        declaration[4]
        for declarations in block_declaration_documents
        for declaration in declarations
    ))
    document_maximum_refinement_stages = shapes.new_tensor(tuple(
        max((declaration[4] for declaration in declarations), default=0)
        for declarations in block_declaration_documents
    ))
    block_counts_tensor = shapes.new_tensor(block_counts_by_document)
    block_documents = torch.arange(
        document_count,
        dtype=torch.int64,
        device=device,
    ).repeat_interleave(
        block_counts_tensor,
        output_size=sum(block_counts_by_document),
    )
    block_document_offsets = exclusive_prefix_offsets(block_counts_tensor)
    blocks = PackedCompactCoefficientRowBlocks(
        document_offsets=block_document_offsets,
        document_row_counts=document_row_counts,
        document_ids=block_documents,
        row_counts=block_counts,
        complete_row_origins=block_complete_origins,
        refinement_stages=block_stages,
        document_maximum_refinement_stages=(
            document_maximum_refinement_stages
        ),
        repeat_counts=torch.ones_like(block_counts),
        repeat_strides=block_counts,
    )
    return PackedCompactHaarTaskBasisLayout(
        source_shapes=shapes,
        level_counts=levels,
        runtime_scalar_counts=scalar_counts,
        maximum_level_count=maximum_level,
        runtime_scalar_capacity=runtime_scalar_capacity,
        document_row_offsets=document_row_offsets,
        mandatory_row_counts=mandatory_row_counts,
        mandatory_row_count=sum(map(len, mandatory_position_documents)),
        mandatory_complete_row_positions=torch.cat(tuple(
            shapes.new_tensor(positions)
            for positions in mandatory_position_documents
        )),
        plane_document_ids=live_documents,
        plane_basis_rounds=live_basis,
        plane_orientations=live_orientations,
        plane_heights=live_heights,
        plane_widths=live_widths,
        plane_complete_row_origins=live_origins,
        blocks=blocks,
    )


def _pack_compact_haar_task_basis_layout_templates(
    templates: tuple[_CompactHaarTaskBasisDocumentTemplate, ...],
) -> PackedCompactHaarTaskBasisLayout:
    """Pack retained one-document declarations in caller document order."""

    match templates:
        case (
            _CompactHaarTaskBasisDocumentTemplate(
                layout=PackedCompactHaarTaskBasisLayout() as layout,
                document_position=0,
                plane_begin=0,
                block_begin=0,
            ),
        ) if layout.source_shapes.shape[0] == 1:
            return layout
        case ():
            raise ValueError("at least one compact Haar layout is required")
        case (_first, *_rest):
            pass

    first = templates[0].layout
    device = first.source_shapes.device
    plane_counts = tuple(
        template.plane_limit - template.plane_begin for template in templates
    )
    block_counts = tuple(
        template.block_limit - template.block_begin for template in templates
    )
    plane_counts_tensor = first.source_shapes.new_tensor(plane_counts)
    block_counts_tensor = first.source_shapes.new_tensor(block_counts)
    document_row_counts = torch.cat(
        tuple(
            template.layout.blocks.document_row_counts[
                template.document_position : template.document_position + 1
            ]
            for template in templates
        )
    )
    document_positions = torch.arange(
        len(templates),
        dtype=torch.int64,
        device=device,
    )
    plane_document_ids = document_positions.repeat_interleave(
        plane_counts_tensor,
        output_size=sum(plane_counts),
    )
    block_document_ids = document_positions.repeat_interleave(
        block_counts_tensor,
        output_size=sum(block_counts),
    )
    packed_block_row_counts = torch.cat(
        tuple(
            template.layout.blocks.row_counts[
                template.block_begin : template.block_limit
            ]
            for template in templates
        )
    )
    source_shapes = torch.cat(tuple(
        template.layout.source_shapes[
            template.document_position : template.document_position + 1
        ]
        for template in templates
    ))
    level_counts = torch.cat(tuple(
        template.layout.level_counts[
            template.document_position : template.document_position + 1
        ]
        for template in templates
    ))
    runtime_scalar_counts = torch.cat(tuple(
        template.layout.runtime_scalar_counts[
            template.document_position : template.document_position + 1
        ]
        for template in templates
    ))
    document_row_offsets = exclusive_prefix_offsets(document_row_counts)
    plane_basis_rounds = torch.cat(tuple(
        template.layout.plane_basis_rounds[
            template.plane_begin : template.plane_limit
        ]
        for template in templates
    ))
    plane_orientations = torch.cat(tuple(
        template.layout.plane_orientations[
            template.plane_begin : template.plane_limit
        ]
        for template in templates
    ))
    plane_heights = torch.cat(tuple(
        template.layout.plane_heights[
            template.plane_begin : template.plane_limit
        ]
        for template in templates
    ))
    plane_widths = torch.cat(tuple(
        template.layout.plane_widths[
            template.plane_begin : template.plane_limit
        ]
        for template in templates
    ))
    plane_complete_row_origins = torch.cat(tuple(
        template.layout.plane_complete_row_origins[
            template.plane_begin : template.plane_limit
        ]
        for template in templates
    ))
    blocks = first.blocks._replace(
        document_offsets=exclusive_prefix_offsets(block_counts_tensor),
        document_row_counts=document_row_counts,
        document_ids=block_document_ids,
        row_counts=packed_block_row_counts,
        complete_row_origins=torch.cat(tuple(
            template.layout.blocks.complete_row_origins[
                template.block_begin : template.block_limit
            ]
            for template in templates
        )),
        refinement_stages=torch.cat(tuple(
            template.layout.blocks.refinement_stages[
                template.block_begin : template.block_limit
            ]
            for template in templates
        )),
        document_maximum_refinement_stages=torch.cat(tuple(
            template.layout.blocks.document_maximum_refinement_stages[
                template.document_position : template.document_position + 1
            ]
            for template in templates
        )),
        repeat_counts=torch.ones_like(packed_block_row_counts),
        repeat_strides=packed_block_row_counts,
    )
    return first._replace(
        source_shapes=source_shapes,
        level_counts=level_counts,
        runtime_scalar_counts=runtime_scalar_counts,
        maximum_level_count=max(template.level_count for template in templates),
        runtime_scalar_capacity=max(
            template.runtime_scalar_count for template in templates
        ),
        document_row_offsets=document_row_offsets,
        mandatory_row_counts=torch.cat(
            tuple(
                template.layout.mandatory_row_counts[
                    template.document_position : template.document_position + 1
                ]
                for template in templates
            )
        ),
        mandatory_row_count=sum(
            template.mandatory_limit - template.mandatory_begin
            for template in templates
        ),
        mandatory_complete_row_positions=torch.cat(tuple(
            template.layout.mandatory_complete_row_positions[
                template.mandatory_begin : template.mandatory_limit
            ]
            for template in templates
        )),
        plane_document_ids=plane_document_ids,
        plane_basis_rounds=plane_basis_rounds,
        plane_orientations=plane_orientations,
        plane_heights=plane_heights,
        plane_widths=plane_widths,
        plane_complete_row_origins=plane_complete_row_origins,
        blocks=blocks,
    )


def _haar_row_roots(
    layout: PackedCompactHaarTaskBasisLayout,
    documents: torch.Tensor,
    addresses: torch.Tensor,
    stages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve canonical root rows and their dense root-span ordinals."""

    root_basis_rounds = addresses[:, 0] - stages
    root_rows = torch.bitwise_right_shift(addresses[:, 1], stages)
    root_columns = torch.bitwise_right_shift(addresses[:, 2], stages)
    plane_key_stride = 4 * (HAAR_MAXIMUM_COMPACT_LEVEL_COUNT + 1)
    plane_keys = (
        layout.plane_document_ids * plane_key_stride
        + layout.plane_basis_rounds * 4
        + layout.plane_orientations
    )
    root_planes = torch.searchsorted(
        plane_keys,
        documents * plane_key_stride
        + root_basis_rounds * 4
        + addresses[:, 3],
    )
    root_complete_positions = (
        layout.plane_complete_row_origins.index_select(0, root_planes)
        + root_rows * layout.plane_widths.index_select(0, root_planes)
        + root_columns
    )
    root_blocks_live = layout.blocks.refinement_stages.eq(0)
    root_block_documents = layout.blocks.document_ids[root_blocks_live]
    root_block_origins = layout.blocks.complete_row_origins[root_blocks_live]
    root_block_counts = layout.blocks.row_counts[root_blocks_live]
    root_global_positions = (
        layout.document_row_offsets.index_select(0, documents)
        + root_complete_positions
    )
    root_block_positions = torch.searchsorted(
        layout.document_row_offsets.index_select(0, root_block_documents)
        + root_block_origins
        + root_block_counts,
        root_global_positions,
        right=True,
    )
    root_span_positions = (
        exclusive_prefix_offsets(root_block_counts).index_select(
            0, root_block_positions
        )
        + root_complete_positions
        - root_block_origins.index_select(0, root_block_positions)
    )
    return root_complete_positions, root_span_positions


def unrank_haar_rows(
    layout: PackedCompactHaarTaskBasisLayout,
    documents: torch.Tensor,
    complete_row_positions: torch.Tensor,
) -> TaskBasisLayoutSelection:
    """Unrank canonical document-local rows through the compact plane authority."""

    global_positions = (
        layout.document_row_offsets.index_select(0, documents)
        + complete_row_positions
    )
    plane_global_ends = (
        layout.document_row_offsets.index_select(
            0,
            layout.plane_document_ids,
        )
        + layout.plane_complete_row_origins
        + layout.plane_heights * layout.plane_widths
    )
    planes = torch.searchsorted(
        plane_global_ends,
        global_positions,
        right=True,
    )
    plane_positions = complete_row_positions - (
        layout.plane_complete_row_origins.index_select(0, planes)
    )
    widths = layout.plane_widths.index_select(0, planes)
    block_global_ends = (
        layout.document_row_offsets.index_select(0, layout.blocks.document_ids)
        + layout.blocks.complete_row_origins
        + layout.blocks.row_counts
    )
    blocks = torch.searchsorted(
        block_global_ends,
        global_positions,
        right=True,
    )
    addresses = torch.stack(
        (
            layout.plane_basis_rounds.index_select(0, planes),
            torch.div(plane_positions, widths, rounding_mode="floor"),
            torch.remainder(plane_positions, widths),
            layout.plane_orientations.index_select(0, planes),
        ),
        dim=1,
    )
    stages = layout.blocks.refinement_stages.index_select(0, blocks)
    _, root_span_positions = _haar_row_roots(
        layout, documents, addresses, stages
    )
    storage_positions = (
        layout.document_row_offsets.index_select(0, documents)
        + complete_row_positions
    )
    return TaskBasisLayoutSelection(
        rows=PackedBasisRowLayout(
            addresses=addresses,
            root_span_positions=root_span_positions,
            refinement_stages=stages,
            refinement_node_positions=storage_positions,
            complete_row_positions=complete_row_positions,
            valid_counts=layout.runtime_scalar_counts.index_select(0, documents),
            document_ids=documents,
            document_offsets=exclusive_prefix_offsets(torch.bincount(
                documents,
                minlength=layout.runtime_scalar_counts.shape[0],
            )),
            document_maximum_refinement_stages=(
                layout.blocks.document_maximum_refinement_stages
            ),
        ),
        complete_row_storage_positions=storage_positions,
    )


def select_compact_haar_task_basis_layout(
    layout: PackedCompactHaarTaskBasisLayout,
    prefix: PackedCompactCoefficientRacePrefix,
    coefficient_row_budgets: torch.Tensor,
) -> TaskBasisLayoutSelection:
    """Close one bounded PDF race and emit its budgeted causal Haar rows.

    Every proposal is expanded only through its actual detail ancestors.  The
    unavoidable stage-zero floor joins that same counted relation.  A single
    tuple ordering both coalesces repeated complete-row identities and leaves
    the surviving rows in their declared document/stage/root/Morton order.
    Activation ranks are reduced on that bounded relation, and the scalar
    budget cut is evaluated over the already allocated race prefix.  No
    complete layout, overprovisioned hash arena, host cardinality read, or
    word-sized packed ordering key is constructed.
    """

    device = layout.source_shapes.device
    document_count = layout.source_shapes.shape[0]
    prefix_documents = prefix.document_ids
    prefix_rows = unrank_haar_rows(
        layout,
        prefix_documents,
        prefix.complete_row_positions,
    )
    prefix_addresses = prefix_rows.rows.addresses
    prefix_stages = prefix_rows.rows.refinement_stages
    prefix_basis_rounds = prefix_addresses[:, 0]

    ancestor_round_domain = torch.arange(
        1,
        layout.maximum_level_count + 1,
        dtype=torch.int64,
        device=device,
    )
    plane_key_stride = 4 * (HAAR_MAXIMUM_COMPACT_LEVEL_COUNT + 1)
    plane_keys = (
        layout.plane_document_ids * plane_key_stride
        + layout.plane_basis_rounds * 4
        + layout.plane_orientations
    )
    prefix_root_basis_rounds = prefix_basis_rounds - prefix_stages
    prefix_root_complete_positions, _ = _haar_row_roots(
        layout,
        prefix_documents,
        prefix_addresses,
        prefix_stages,
    )

    ancestor_live = (
        ancestor_round_domain[None] >= prefix_root_basis_rounds[:, None]
    ) & (ancestor_round_domain[None] < prefix_basis_rounds[:, None])
    ancestor_owners = torch.arange(
        prefix_addresses.shape[0],
        dtype=torch.int64,
        device=device,
    )[:, None].expand(-1, ancestor_round_domain.shape[0])[ancestor_live]
    ancestor_rounds = ancestor_round_domain[None].expand(
        prefix_addresses.shape[0],
        -1,
    )[ancestor_live]
    descendant_addresses = prefix_addresses.index_select(0, ancestor_owners)
    ancestor_shifts = descendant_addresses[:, 0] - ancestor_rounds
    ancestor_documents = prefix_documents.index_select(0, ancestor_owners)
    ancestor_orientations = descendant_addresses[:, 3]
    ancestor_plane_keys = (
        ancestor_documents * plane_key_stride
        + ancestor_rounds * 4
        + ancestor_orientations
    )
    ancestor_plane_insertions = torch.searchsorted(
        plane_keys,
        ancestor_plane_keys,
    )
    ancestor_planes = ancestor_plane_insertions.clamp_max(
        plane_keys.shape[0] - 1
    )
    ancestor_widths = layout.plane_widths.index_select(0, ancestor_planes)
    ancestor_rows = torch.bitwise_right_shift(
        descendant_addresses[:, 1],
        ancestor_shifts,
    )
    ancestor_columns = torch.bitwise_right_shift(
        descendant_addresses[:, 2],
        ancestor_shifts,
    )
    present_ancestors = (
        ancestor_plane_insertions.lt(plane_keys.shape[0])
        & plane_keys.index_select(0, ancestor_planes).eq(ancestor_plane_keys)
        & ancestor_rows.lt(
            layout.plane_heights.index_select(0, ancestor_planes)
        )
        & ancestor_columns.lt(ancestor_widths)
    )
    ancestor_owners = ancestor_owners[present_ancestors]
    ancestor_rounds = ancestor_rounds[present_ancestors]
    ancestor_documents = ancestor_documents[present_ancestors]
    ancestor_orientations = ancestor_orientations[present_ancestors]
    ancestor_planes = ancestor_planes[present_ancestors]
    ancestor_widths = ancestor_widths[present_ancestors]
    ancestor_rows = ancestor_rows[present_ancestors]
    ancestor_columns = ancestor_columns[present_ancestors]
    ancestor_complete_row_positions = (
        layout.plane_complete_row_origins.index_select(0, ancestor_planes)
        + ancestor_rows * ancestor_widths
        + ancestor_columns
    )
    ancestor_addresses = torch.stack(
        (
            ancestor_rounds,
            ancestor_rows,
            ancestor_columns,
            ancestor_orientations,
        ),
        dim=1,
    )
    ancestor_activation_ranks = prefix.race_ranks.index_select(
        0,
        ancestor_owners,
    )
    ancestor_stages = (
        ancestor_rounds
        - prefix_root_basis_rounds.index_select(0, ancestor_owners)
    )
    ancestor_root_complete_positions = (
        prefix_root_complete_positions.index_select(0, ancestor_owners)
    )

    mandatory_documents = torch.repeat_interleave(
        torch.arange(document_count, dtype=torch.int64, device=device),
        layout.mandatory_row_counts,
        output_size=layout.mandatory_row_count,
    )
    mandatory_complete_row_positions = (
        layout.mandatory_complete_row_positions
    )
    mandatory_addresses, _ = _compact_haar_complete_rows(
        layout,
        mandatory_documents,
        mandatory_complete_row_positions,
    )
    mandatory_activation_ranks = prefix.document_offsets.diff().index_select(
        0,
        mandatory_documents,
    )

    contribution_documents = torch.cat(
        (prefix_documents, ancestor_documents, mandatory_documents)
    )
    contribution_addresses = torch.cat(
        (prefix_addresses, ancestor_addresses, mandatory_addresses)
    )
    contribution_complete_row_positions = torch.cat(
        (
            prefix.complete_row_positions,
            ancestor_complete_row_positions,
            mandatory_complete_row_positions,
        )
    )
    contribution_activation_ranks = torch.cat(
        (
            prefix.race_ranks,
            ancestor_activation_ranks,
            mandatory_activation_ranks,
        )
    )
    contribution_stages = torch.cat(
        (
            prefix_stages,
            ancestor_stages,
            torch.zeros_like(mandatory_complete_row_positions),
        )
    )
    contribution_root_complete_positions = torch.cat(
        (
            prefix_root_complete_positions,
            ancestor_root_complete_positions,
            mandatory_complete_row_positions,
        )
    )
    contribution_root_span_positions = (
        layout.document_row_offsets.index_select(
            0,
            contribution_documents,
        )
        + contribution_root_complete_positions
    )

    refinement_extents = torch.bitwise_left_shift(
        torch.ones_like(contribution_stages),
        contribution_stages,
    )
    refinement_ranks = dyadic_product_morton_ranks(
        torch.bitwise_and(
            contribution_addresses[:, 1:3],
            refinement_extents[:, None] - 1,
        ),
        refinement_extents[:, None].expand(-1, HAAR_SUPPORT_AXIS_COUNT),
    )
    causal_order = lexicographic_relation_order(
        torch.stack(
            (
                contribution_documents,
                contribution_stages,
                contribution_root_span_positions,
                refinement_ranks,
            ),
            dim=1,
        )
    )
    ordered_documents = contribution_documents.index_select(0, causal_order)
    ordered_addresses = contribution_addresses.index_select(0, causal_order)
    ordered_complete_positions = (
        contribution_complete_row_positions.index_select(0, causal_order)
    )
    ordered_stages = contribution_stages.index_select(0, causal_order)
    ordered_roots = contribution_root_span_positions.index_select(
        0,
        causal_order,
    )
    ordered_activation_ranks = contribution_activation_ranks.index_select(
        0,
        causal_order,
    )
    ordered_global_positions = (
        layout.document_row_offsets.index_select(0, ordered_documents)
        + ordered_complete_positions
    )

    first_contribution = torch.ones(
        ordered_global_positions.shape[0],
        dtype=torch.bool,
        device=device,
    )
    first_contribution[1:] = ordered_global_positions[1:].ne(
        ordered_global_positions[:-1]
    )
    contribution_groups = first_contribution.to(torch.int64).cumsum(0) - 1
    minimum_activation_ranks = torch.full_like(
        ordered_activation_ranks,
        torch.iinfo(torch.int64).max,
    )
    minimum_activation_ranks.scatter_reduce_(
        0,
        contribution_groups,
        ordered_activation_ranks,
        reduce="amin",
        include_self=True,
    )
    group_starts = torch.nonzero(first_contribution).flatten()
    group_ids = contribution_groups.index_select(0, group_starts)
    documents = ordered_documents.index_select(0, group_starts)
    addresses = ordered_addresses.index_select(0, group_starts)
    complete_row_positions = ordered_complete_positions.index_select(
        0,
        group_starts,
    )
    stages = ordered_stages.index_select(0, group_starts)
    root_span_positions = ordered_roots.index_select(
        0,
        group_starts,
    )
    activation_ranks = minimum_activation_ranks.index_select(0, group_ids)

    floor = stages.eq(0)
    retained = select_activation_rank_node_budget(
        prefix.document_offsets,
        prefix.race_ranks.shape[0],
        documents,
        activation_ranks,
        torch.ones_like(activation_ranks),
        floor,
        coefficient_row_budgets,
    )
    addresses = addresses[retained]
    documents = documents[retained]
    complete_row_positions = complete_row_positions[retained]
    stages = stages[retained]
    root_span_positions = root_span_positions[retained]
    document_offsets = exclusive_prefix_offsets(
        torch.zeros(
            document_count,
            dtype=torch.int64,
            device=device,
        ).index_add(
            0,
            documents,
            torch.ones_like(documents),
        )
    )
    node_positions = torch.arange(
        addresses.shape[0],
        dtype=torch.int64,
        device=device,
    )
    return TaskBasisLayoutSelection(
        rows=PackedBasisRowLayout(
            addresses=addresses,
            root_span_positions=root_span_positions,
            refinement_stages=stages,
            refinement_node_positions=node_positions,
            complete_row_positions=complete_row_positions,
            valid_counts=layout.runtime_scalar_counts.index_select(
                0,
                documents,
            ),
            document_ids=documents,
            document_offsets=document_offsets,
            document_maximum_refinement_stages=(
                layout.blocks.document_maximum_refinement_stages
            ),
        ),
        complete_row_storage_positions=(
            layout.document_row_offsets.index_select(0, documents)
            + complete_row_positions
        ),
    )


def compile_explicit_haar_task_basis_layout(
    support: PackedHaarDocumentSupport,
    runtime_scalar_count: int | torch.Tensor,
    descriptor_width: int,
    device: torch.device | str,
) -> CompleteTaskBasisDocumentLayout:
    """Lower complete Haar rows through the compact plane/block authority."""

    source_shapes = support.source_shapes.to(dtype=torch.int64, device=device)
    runtime_scalar_counts = _haar_runtime_scalar_counts(
        runtime_scalar_count,
        source_shapes.shape[0],
        device,
    )
    document_level_counts = _haar_document_level_counts(
        source_shapes,
        support.level_counts,
        device,
    )
    if support.addresses.dtype != torch.int64:
        raise TypeError("Haar addresses must use int64 storage")
    address_offsets = support.address_offsets.to(dtype=torch.int64, device=device)
    if address_offsets.shape != (source_shapes.shape[0] + 1,):
        raise ValueError("Haar address offsets do not align to source documents")
    addresses = support.addresses.to(device=device)
    documents = packed_owner_ids(address_offsets)
    compact_authority = _compile_uncached_compact_haar_task_basis_layout(
        tuple(tuple(map(int, shape)) for shape in source_shapes.tolist()),
        tuple(map(int, document_level_counts.tolist())),
        tuple(map(int, runtime_scalar_counts.tolist())),
        torch.device(device),
    )
    plane_key_stride = 4 * (HAAR_MAXIMUM_COMPACT_LEVEL_COUNT + 1)
    plane_keys = (
        compact_authority.plane_document_ids * plane_key_stride
        + compact_authority.plane_basis_rounds * 4
        + compact_authority.plane_orientations
    )
    row_plane_keys = (
        documents * plane_key_stride
        + addresses[:, 0] * 4
        + addresses[:, 3]
    )
    plane_insertions = torch.searchsorted(plane_keys, row_plane_keys)
    plane_positions = plane_insertions.clamp_max(plane_keys.shape[0] - 1)
    plane_widths = compact_authority.plane_widths.index_select(
        0, plane_positions
    )
    valid = (
        plane_insertions.lt(plane_keys.shape[0])
        & plane_keys.index_select(0, plane_positions).eq(row_plane_keys)
        & addresses[:, 1].ge(0)
        & addresses[:, 2].ge(0)
        & addresses[:, 1].lt(
            compact_authority.plane_heights.index_select(0, plane_positions)
        )
        & addresses[:, 2].lt(plane_widths)
    )
    if not bool(valid.all().to(device="cpu")):
        raise ValueError(
            "Haar addresses must lie in the declared level/orientation planes"
        )
    complete_row_positions = (
        compact_authority.plane_complete_row_origins.index_select(
            0, plane_positions
        )
        + addresses[:, 1] * plane_widths
        + addresses[:, 2]
    )
    global_complete_positions = (
        compact_authority.document_row_offsets.index_select(0, documents)
        + complete_row_positions
    )
    block_global_ends = (
        compact_authority.document_row_offsets.index_select(
            0, compact_authority.blocks.document_ids
        )
        + compact_authority.blocks.complete_row_origins
        + compact_authority.blocks.row_counts
    )
    block_positions = torch.searchsorted(
        block_global_ends, global_complete_positions, right=True
    )
    stages = compact_authority.blocks.refinement_stages.index_select(
        0, block_positions
    )
    root_basis_rounds = addresses[:, 0] - stages
    root_rows = torch.bitwise_right_shift(addresses[:, 1], stages)
    root_columns = torch.bitwise_right_shift(addresses[:, 2], stages)
    root_plane_keys = (
        documents * plane_key_stride
        + root_basis_rounds * 4
        + addresses[:, 3]
    )
    root_planes = torch.searchsorted(plane_keys, root_plane_keys)
    root_complete_positions = (
        compact_authority.plane_complete_row_origins.index_select(
            0, root_planes
        )
        + root_rows
        * compact_authority.plane_widths.index_select(0, root_planes)
        + root_columns
    )
    root_global_identities = (
        compact_authority.document_row_offsets.index_select(0, documents)
        + root_complete_positions
    )
    unique_root_identities, root_span_positions = torch.unique(
        root_global_identities,
        sorted=True,
        return_inverse=True,
    )
    root_document_ids = torch.searchsorted(
        compact_authority.document_row_offsets[1:],
        unique_root_identities,
        right=True,
    )
    root_document_offsets = exclusive_prefix_offsets(torch.bincount(
        root_document_ids,
        minlength=source_shapes.shape[0],
    ))
    root_positions = torch.arange(
        unique_root_identities.shape[0],
        dtype=torch.int64,
        device=addresses.device,
    )
    root_ordinals = root_positions - root_document_offsets.index_select(
        0, root_document_ids
    )
    refinement_extents = torch.bitwise_left_shift(
        torch.ones_like(stages), stages
    )
    refinement_coordinates = torch.bitwise_and(
        addresses[:, 1:3], refinement_extents[:, None] - 1
    )
    axis_geometry_documents = []
    axis_geometry_counts = []
    refinement_stage_counts = []
    refinement_schedule_documents = []
    refinement_schedule_counts = []
    source_geometry_documents = []
    source_geometry_counts = []

    for source_shape, document_level_count in zip(
        source_shapes.tolist(),
        document_level_counts.tolist(),
        strict=True,
    ):
        level_count = int(document_level_count)
        match level_count:
            case 0:
                refinement_extent = 1
                stage_count = 0
            case _:
                stage_count = level_count - 1
                refinement_extent = 1 << stage_count
        schedule = refinement_schedule_event_rows(
            dyadic_product_schedule(
                torch.tensor(
                    (refinement_extent, refinement_extent),
                    dtype=torch.int64,
                    device=device,
                ),
                temporal_axis_count=HAAR_TEMPORAL_AXIS_COUNT,
            )
        )
        source_geometry = torch.tensor(
            ((HAAR_SYNTHESIS_LEVEL_COUNT_RECORD, level_count),),
            dtype=torch.int64,
            device=device,
        )
        axis_ordinals = addresses.new_tensor((0, 1))
        axis_geometry = stacked_axis_records(
            (
                axis_ordinals,
                addresses.new_tensor(source_shape),
                torch.full_like(axis_ordinals, refinement_extent),
                torch.zeros_like(axis_ordinals),
                torch.ones_like(axis_ordinals),
                torch.ones_like(axis_ordinals),
                torch.ones_like(axis_ordinals),
                torch.zeros_like(axis_ordinals),
                torch.full_like(axis_ordinals, stage_count),
            )
        )
        axis_geometry_documents.append(axis_geometry)
        axis_geometry_counts.append(axis_geometry.shape[0])
        refinement_stage_counts.append(stage_count)
        refinement_schedule_documents.append(schedule)
        refinement_schedule_counts.append(schedule.shape[0])
        source_geometry_documents.append(source_geometry)
        source_geometry_counts.append(source_geometry.shape[0])

    coefficient_count = addresses.shape[0]
    explicit = ExplicitCoefficientDocumentLayout(
        addresses=addresses,
        refinement_coordinate_values=refinement_coordinates.reshape(-1),
        refinement_coordinate_offsets=torch.arange(
            0,
            coefficient_count * HAAR_SUPPORT_AXIS_COUNT + 1,
            HAAR_SUPPORT_AXIS_COUNT,
            dtype=torch.int64,
            device=addresses.device,
        ),
        root_span_positions=root_span_positions,
        refinement_stages=stages,
        document_offsets=address_offsets,
        runtime_scalar_counts=runtime_scalar_counts,
        address_column_counts=addresses.new_full(
            (source_shapes.shape[0],),
            addresses.shape[1],
        ),
    )
    geometry = TaskBasisGeometryLayout(
        temporal_axis_counts=addresses.new_full(
            (len(source_shapes),),
            HAAR_TEMPORAL_AXIS_COUNT,
        ),
        axis_geometry=PackedGeometryPayloadRows(
            torch.cat(axis_geometry_documents),
            exclusive_prefix_offsets(
                addresses.new_tensor(axis_geometry_counts)
            ),
        ),
        refinement_stage_counts=addresses.new_tensor(
            refinement_stage_counts
        ),
        refinement_schedule=PackedGeometryPayloadRows(
            torch.cat(refinement_schedule_documents),
            exclusive_prefix_offsets(
                addresses.new_tensor(refinement_schedule_counts)
            ),
        ),
        source_geometry=PackedGeometryPayloadRows(
            torch.cat(source_geometry_documents),
            exclusive_prefix_offsets(
                addresses.new_tensor(source_geometry_counts)
            ),
        ),
        descriptor_width=descriptor_width,
    )
    roots = PackedCausalRootSpans(
        temporal_precedence_key_values=addresses.new_empty(0),
        temporal_precedence_key_offsets=addresses.new_zeros(
            unique_root_identities.shape[0] + 1
        ),
        source_root_ordinals=root_ordinals,
        document_ids=root_document_ids,
        document_offsets=root_document_offsets,
    )
    prepared = lower_declared_document_layout(
        explicit,
        roots,
        geometry,
    )
    return complete_task_basis_document_layout(
        prepared,
        stages.eq(0).index_select(0, prepared.serialized_input_row_positions),
    )




def complete_haar_document_support(
    source_shapes: torch.Tensor,
    level_counts: int | torch.Tensor,
    device: torch.device | str,
) -> PackedHaarDocumentSupport:
    """Enumerate one dense packed Haar relation for arbitrary rectangles."""

    document_level_counts = _haar_document_level_counts(
        source_shapes,
        level_counts,
        device,
    )
    address_documents = tuple(
        _complete_haar_address_document(
            tuple(map(int, source_shape)),
            int(level_count),
            device,
        )
        for source_shape, level_count in zip(
            source_shapes.tolist(),
            document_level_counts,
            strict=True,
        )
    )
    return PackedHaarDocumentSupport(
        source_shapes.to(dtype=torch.int64, device=device),
        document_level_counts,
        torch.cat(address_documents),
        exclusive_prefix_offsets(
            document_level_counts.new_tensor(
                tuple(address.shape[0] for address in address_documents)
            )
        ),
    )


__all__ = [
    "PackedCompactHaarTaskBasisLayout",
    "compile_compact_haar_task_basis_layout",
    "compile_haar_edge_domain",
    "compile_explicit_haar_task_basis_layout",
    "complete_haar_document_support",
    "PackedHaarDocumentSupport",
    "select_compact_haar_task_basis_layout",
    "unrank_haar_rows",
]
