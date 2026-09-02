"""Exact spatial Haar rows lowered through the shared declared-document path."""

from __future__ import annotations

import torch

from .basis_geometry import stacked_axis_records
from .document_lowering import (
    CompleteTaskBasisDocumentLayout,
    ExplicitCoefficientDocumentLayout,
    PackedGeometryPayloadRows,
    TaskBasisGeometryLayout,
    complete_task_basis_document_layout,
    lower_declared_document_layout,
)
from .haar_source_form import HAAR_SYNTHESIS_LEVEL_COUNT_RECORD
from .product_refinement import (
    PackedCausalRootSpans,
    dyadic_product_schedule,
    plane_morton_order,
    refinement_schedule_event_rows,
)
from .source_sampling import exclusive_prefix_offsets


# CONSOLIDATION (2026-08-28): root ordering comes from the one header-owned
# declared-schedule order; the deleted fixed-2-D morton module is not a
# permissible source of orderings.


HAAR_SUPPORT_AXIS_COUNT = 2
HAAR_TEMPORAL_AXIS_COUNT = 0


def compile_haar_task_basis_layout(
    source_shapes: tuple[tuple[int, int], ...],
    level_count: int,
    runtime_scalar_count: int,
    descriptor_width: int,
    device: torch.device | str,
) -> CompleteTaskBasisDocumentLayout:
    """Compile and lower one plural ragged Haar layout relation directly."""

    address_documents = []
    refinement_coordinate_documents = []
    root_position_documents = []
    stage_documents = []
    mandatory_documents = []
    coefficient_counts = []
    root_counts = []
    root_ordinal_documents = []
    root_document_ids = []
    axis_geometry_documents = []
    axis_geometry_counts = []
    root_base = 0

    match level_count:
        case 0:
            refinement_extent = 1
            stage_count = 0
        case _:
            stage_count = level_count - 1
            refinement_extent = 1 << stage_count
    shared_schedule = refinement_schedule_event_rows(
        dyadic_product_schedule(
            torch.tensor(
                (refinement_extent, refinement_extent),
                dtype=torch.int64,
                device=device,
            ),
            temporal_axis_count=HAAR_TEMPORAL_AXIS_COUNT,
        )
    )
    shared_source_geometry = torch.tensor(
        ((HAAR_SYNTHESIS_LEVEL_COUNT_RECORD, level_count),),
        dtype=torch.int64,
        device=device,
    )

    for document_position, source_shape in enumerate(source_shapes):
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
        refinement_coordinates = [
            root_positions.new_zeros((root_count, HAAR_SUPPORT_AXIS_COUNT))
        ]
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
                refinement_coordinates.append(
                    torch.stack(
                        (
                            torch.bitwise_and(flat_rows, local_mask),
                            torch.bitwise_and(flat_columns, local_mask),
                        ),
                        dim=1,
                    )
                )
                refinement_stages.append(torch.full_like(flat_rows, stage))

        detail_root_count = 0 if level_count == 0 else root_count * 3
        root_span_count = root_count + detail_root_count
        document_addresses = torch.cat(addresses)
        document_stages = torch.cat(refinement_stages)
        coefficient_count = document_addresses.shape[0]
        address_documents.append(document_addresses)
        refinement_coordinate_documents.append(
            torch.cat(refinement_coordinates).reshape(-1)
        )
        root_position_documents.append(
            torch.cat(coefficient_root_spans) + root_base
        )
        stage_documents.append(document_stages)
        mandatory_documents.append(document_stages.eq(0))
        coefficient_counts.append(coefficient_count)
        root_counts.append(root_span_count)
        root_ordinal_documents.append(
            torch.arange(
                root_span_count,
                dtype=torch.int64,
                device=root_order.device,
            )
        )
        root_document_ids.append(
            root_positions.new_full((root_span_count,), document_position)
        )
        root_base += root_span_count

        axis_ordinals = root_positions.new_tensor((0, 1))
        axis_geometry = stacked_axis_records(
            (
                axis_ordinals,
                root_positions.new_tensor(source_shape),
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

    addresses = torch.cat(address_documents)
    coefficient_count = addresses.shape[0]
    explicit = ExplicitCoefficientDocumentLayout(
        addresses=addresses,
        refinement_coordinate_values=torch.cat(
            refinement_coordinate_documents
        ),
        refinement_coordinate_offsets=torch.arange(
            0,
            coefficient_count * HAAR_SUPPORT_AXIS_COUNT + 1,
            HAAR_SUPPORT_AXIS_COUNT,
            dtype=torch.int64,
            device=addresses.device,
        ),
        root_span_positions=torch.cat(root_position_documents),
        refinement_stages=torch.cat(stage_documents),
        document_offsets=exclusive_prefix_offsets(
            addresses.new_tensor(coefficient_counts)
        ),
        runtime_scalar_counts=addresses.new_full(
            (len(source_shapes),),
            runtime_scalar_count,
        ),
        address_column_counts=addresses.new_full(
            (len(source_shapes),),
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
        refinement_stage_counts=addresses.new_full(
            (len(source_shapes),),
            stage_count,
        ),
        refinement_schedule=PackedGeometryPayloadRows(
            shared_schedule.repeat((len(source_shapes), 1)),
            exclusive_prefix_offsets(
                addresses.new_full(
                    (len(source_shapes),),
                    shared_schedule.shape[0],
                )
            ),
        ),
        source_geometry=PackedGeometryPayloadRows(
            shared_source_geometry.repeat((len(source_shapes), 1)),
            exclusive_prefix_offsets(
                addresses.new_full(
                    (len(source_shapes),),
                    shared_source_geometry.shape[0],
                )
            ),
        ),
        descriptor_width=descriptor_width,
    )
    roots = PackedCausalRootSpans(
        temporal_precedence_key_values=addresses.new_empty(0),
        temporal_precedence_key_offsets=addresses.new_zeros(root_base + 1),
        source_root_ordinals=torch.cat(root_ordinal_documents),
        document_ids=torch.cat(root_document_ids),
        document_offsets=exclusive_prefix_offsets(
            addresses.new_tensor(root_counts)
        ),
    )
    prepared = lower_declared_document_layout(
        explicit,
        roots,
        geometry,
    )
    return complete_task_basis_document_layout(
        prepared,
        torch.cat(mandatory_documents).index_select(
            0,
            prepared.serialized_input_row_positions,
        ),
    )


__all__ = [
    "compile_haar_task_basis_layout",
]
