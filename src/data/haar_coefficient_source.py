"""Exact spatial Haar rows lowered through the shared declared-document path."""

from __future__ import annotations

import torch

from .header import (
    CompleteTaskBasisDocumentLayout,
    ExplicitCoefficientDocumentLayout,
    PackedCausalRootSpans,
    PackedGeometryPayloadRows,
    PreparedSourceDocumentLayout,
    TaskBasisGeometryLayout,
    HAAR_SYNTHESIS_LEVEL_COUNT_RECORD,
    complete_task_basis_document_layout,
    dyadic_product_schedule,
    lower_declared_document_layout,
    pack_explicit_coefficient_document_layouts,
    pack_task_basis_geometry_layouts,
    plane_morton_order,
    refinement_schedule_event_rows,
    stacked_axis_records,
)


# CONSOLIDATION (2026-08-28): root ordering comes from the one header-owned
# declared-schedule order; the deleted fixed-2-D morton module is not a
# permissible source of orderings.


HAAR_SUPPORT_AXIS_COUNT = 2
HAAR_TEMPORAL_AXIS_COUNT = 0


def compile_haar_document_layout(
    source_shape: tuple[int, int],
    level_count: int,
    runtime_scalar_count: int,
    descriptor_width: int,
    device: torch.device | str,
) -> tuple[
    ExplicitCoefficientDocumentLayout,
    TaskBasisGeometryLayout,
    PackedCausalRootSpans,
    torch.Tensor,
    torch.Tensor,
]:
    """Compile source-authored Haar row and geometry operands without values."""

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
    root_height, root_width = (
        (source_shape[0] + (1 << level_count) - 1) >> level_count,
        (source_shape[1] + (1 << level_count) - 1) >> level_count,
    )
    root_count = root_height * root_width
    root_order, root_inverse = plane_morton_order(
        root_height,
        root_width,
        device,
    )
    root_rows = torch.div(root_order, root_width, rounding_mode="floor")
    root_columns = torch.remainder(root_order, root_width)
    root_positions = torch.arange(
        root_count,
        dtype=torch.int64,
        device=root_order.device,
    )
    addresses = [
        torch.stack(
            (
                torch.zeros_like(root_order),
                root_rows,
                root_columns,
                torch.zeros_like(root_order),
            ),
            dim=1,
        )
    ]
    coefficient_root_spans = [root_positions]
    refinement_coordinates = [root_positions.new_zeros((root_count, 2))]
    refinement_stages = [torch.zeros_like(root_positions)]

    for stage, orientation_shapes in enumerate(detail_shapes):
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
            root_row = torch.bitwise_right_shift(flat_rows, stage)
            root_column = torch.bitwise_right_shift(flat_columns, stage)
            root_plane = root_row * root_width + root_column
            root_rank = root_inverse.index_select(0, root_plane)
            local_mask = (1 << stage) - 1
            local_coordinates = torch.stack(
                (
                    torch.bitwise_and(flat_rows, local_mask),
                    torch.bitwise_and(flat_columns, local_mask),
                ),
                dim=1,
            )
            addresses.append(
                torch.stack(
                    (
                        torch.full_like(flat_rows, stage + 1),
                        flat_rows,
                        flat_columns,
                        torch.full_like(flat_rows, orientation),
                    ),
                    dim=1,
                )
            )
            coefficient_root_spans.append(
                root_count + root_rank * 3 + orientation - 1
            )
            refinement_coordinates.append(local_coordinates)
            refinement_stages.append(torch.full_like(flat_rows, stage))

    match level_count:
        case 0:
            detail_root_count = 0
            refinement_extent = 1
            stage_count = 0
        case level_count:
            detail_root_count = root_count * 3
            stage_count = level_count - 1
            refinement_extent = 1 << stage_count
    root_span_count = root_count + detail_root_count
    packed_addresses = torch.cat(addresses)
    packed_roots = torch.cat(coefficient_root_spans)
    packed_stages = torch.cat(refinement_stages)
    axis_ordinals = root_positions.new_tensor((0, 1))
    axis_extents = root_positions.new_tensor(source_shape)
    coefficient_count = packed_addresses.shape[0]
    explicit = ExplicitCoefficientDocumentLayout(
        addresses=packed_addresses,
        refinement_coordinate_values=torch.cat(
            refinement_coordinates
        ).reshape(-1),
        refinement_coordinate_offsets=torch.arange(
            0,
            coefficient_count * HAAR_SUPPORT_AXIS_COUNT + 1,
            HAAR_SUPPORT_AXIS_COUNT,
            dtype=torch.int64,
            device=root_order.device,
        ),
        root_span_positions=packed_roots,
        refinement_stages=packed_stages,
        document_offsets=root_positions.new_tensor((0, coefficient_count)),
        runtime_scalar_counts=root_positions.new_tensor(
            (runtime_scalar_count,)
        ),
        address_column_counts=root_positions.new_tensor((4,)),
    )
    event_rows = refinement_schedule_event_rows(
        dyadic_product_schedule(
            root_positions.new_tensor((refinement_extent, refinement_extent)),
            temporal_axis_count=HAAR_TEMPORAL_AXIS_COUNT,
        )
    )
    geometry = TaskBasisGeometryLayout(
        temporal_axis_counts=root_positions.new_tensor(
            (HAAR_TEMPORAL_AXIS_COUNT,)
        ),
        axis_geometry=PackedGeometryPayloadRows(
            stacked_axis_records(
                (
                    axis_ordinals,
                    axis_extents,
                    torch.full_like(axis_ordinals, refinement_extent),
                    torch.zeros_like(axis_ordinals),
                    torch.ones_like(axis_ordinals),
                    torch.ones_like(axis_ordinals),
                    torch.ones_like(axis_ordinals),
                    torch.zeros_like(axis_ordinals),
                    torch.full_like(axis_ordinals, stage_count),
                )
            ),
            root_positions.new_tensor((0, HAAR_SUPPORT_AXIS_COUNT)),
        ),
        refinement_stage_counts=root_positions.new_tensor((stage_count,)),
        refinement_schedule=PackedGeometryPayloadRows(
            event_rows,
            root_positions.new_tensor((0, event_rows.shape[0])),
        ),
        source_geometry=PackedGeometryPayloadRows(
            root_positions.new_tensor(
                ((HAAR_SYNTHESIS_LEVEL_COUNT_RECORD, level_count),)
            ),
            root_positions.new_tensor((0, 1)),
        ),
        descriptor_width=descriptor_width,
    )
    root_spans = PackedCausalRootSpans(
        temporal_precedence_key_values=root_positions.new_empty(0),
        temporal_precedence_key_offsets=root_positions.new_zeros(
            root_span_count + 1
        ),
        source_root_ordinals=torch.arange(
            root_span_count,
            dtype=torch.int64,
            device=root_order.device,
        ),
        document_ids=root_positions.new_zeros(root_span_count),
        document_offsets=root_positions.new_tensor((0, root_span_count)),
    )
    return (
        explicit,
        geometry,
        root_spans,
        packed_stages.eq(0),
        root_order,
    )


def prepare_haar_document_layouts(
    compilations: tuple[
        tuple[
            ExplicitCoefficientDocumentLayout,
            TaskBasisGeometryLayout,
            PackedCausalRootSpans,
            torch.Tensor,
            torch.Tensor,
        ],
        ...,
    ],
) -> tuple[
    PreparedSourceDocumentLayout,
    CompleteTaskBasisDocumentLayout,
    tuple[torch.Tensor, ...],
]:
    """Pack and lower generic Haar layout products before value analysis."""

    (
        explicit_documents,
        geometry_documents,
        root_documents,
        mandatory_documents,
        value_swizzles,
    ) = zip(*compilations, strict=True)
    explicit, roots = pack_explicit_coefficient_document_layouts(
        explicit_documents,
        root_documents,
    )
    geometry = pack_task_basis_geometry_layouts(geometry_documents)
    prepared = lower_declared_document_layout(
        explicit,
        roots,
        geometry,
    )
    complete = complete_task_basis_document_layout(
        prepared,
        torch.cat(mandatory_documents).index_select(
            0,
            prepared.serialized_input_row_positions,
        ),
    )
    return prepared, complete, value_swizzles


__all__ = [
    "compile_haar_document_layout",
    "prepare_haar_document_layouts",
]
