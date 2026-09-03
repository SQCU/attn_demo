"""Exact spatial Haar rows lowered through the shared declared-document path."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .basis_geometry import stacked_axis_records
from .basis_rejection import (
    PackedCompactCoefficientRacePrefix,
    PackedCompactCoefficientRowBlocks,
    select_activation_rank_node_budget,
)
from .basis_rows import PackedBasisRowLayout, TaskBasisLayoutSelection
from .document_lowering import (
    CompleteTaskBasisDocumentLayout,
    ExplicitCoefficientDocumentLayout,
    PackedGeometryPayloadRows,
    TaskBasisDocumentLayoutTemplateCache,
    TaskBasisDocumentLayoutTemplateKey,
    TaskBasisGeometryLayout,
    complete_task_basis_document_layout,
    lower_declared_document_layout,
    pack_complete_task_basis_document_layouts,
)
from .haar_source_form import HAAR_SYNTHESIS_LEVEL_COUNT_RECORD
from .product_refinement import (
    PackedCausalRootSpans,
    dyadic_product_morton_ranks,
    dyadic_product_schedule,
    leading_bases,
    plane_morton_order,
    refinement_schedule_event_rows,
)
from .ragged_search_triton import find_ragged_segment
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
    plane_document_ids: torch.Tensor
    plane_basis_rounds: torch.Tensor
    plane_orientations: torch.Tensor
    plane_widths: torch.Tensor
    plane_complete_row_origins: torch.Tensor
    block_plane_positions: torch.Tensor
    block_plane_local_origins: torch.Tensor
    blocks: PackedCompactCoefficientRowBlocks


class _CompactHaarTaskBasisDocumentTemplate(NamedTuple):
    """One immutable document view into a batched compact-layout compile."""

    layout: PackedCompactHaarTaskBasisLayout
    document_position: int
    plane_begin: int
    plane_limit: int
    block_begin: int
    block_limit: int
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


def _ancestor_closed_packed_haar_support(
    support: PackedHaarDocumentSupport,
    document_level_counts: torch.Tensor,
    device: torch.device | str,
) -> PackedHaarDocumentSupport:
    """Close every packed document under ancestors in one tensor reduction."""

    if support.addresses.dtype != torch.int64:
        raise TypeError("Haar addresses must use int64 storage")
    source_shapes = support.source_shapes.to(dtype=torch.int64, device=device)
    addresses = support.addresses.to(device=device)
    address_offsets = support.address_offsets.to(dtype=torch.int64, device=device)
    if addresses.ndim != 2 or addresses.shape[1] != 4:
        raise TypeError("Haar addresses must be one rank-2 int64 tensor")
    if address_offsets.shape != (source_shapes.shape[0] + 1,):
        raise ValueError("Haar address offsets do not align to source documents")
    if bool(
        document_level_counts.gt(HAAR_MAXIMUM_COMPACT_LEVEL_COUNT)
        .any()
        .to(device="cpu")
    ):
        raise ValueError("Haar depth must fit exact int64 dyadic extents")
    documents = packed_owner_ids(address_offsets)
    basis_rounds = addresses[:, 0]
    orientations = addresses[:, 3]
    row_shapes = source_shapes.index_select(0, documents)
    row_levels = document_level_counts.index_select(0, documents)
    root_divisors = torch.bitwise_left_shift(
        torch.ones_like(row_levels), row_levels
    )
    root_heights = torch.div(
        row_shapes[:, 0] + root_divisors - 1,
        root_divisors,
        rounding_mode="floor",
    )
    root_widths = torch.div(
        row_shapes[:, 1] + root_divisors - 1,
        root_divisors,
        rounding_mode="floor",
    )
    detail_shifts = (row_levels - basis_rounds).clamp_min(0)
    detail_divisors = torch.bitwise_left_shift(
        torch.ones_like(detail_shifts), detail_shifts
    )
    input_heights = torch.div(
        row_shapes[:, 0] + detail_divisors - 1,
        detail_divisors,
        rounding_mode="floor",
    )
    input_widths = torch.div(
        row_shapes[:, 1] + detail_divisors - 1,
        detail_divisors,
        rounding_mode="floor",
    )
    low_heights = torch.div(input_heights + 1, 2, rounding_mode="floor")
    low_widths = torch.div(input_widths + 1, 2, rounding_mode="floor")
    high_heights = torch.div(input_heights, 2, rounding_mode="floor")
    high_widths = torch.div(input_widths, 2, rounding_mode="floor")
    detail_heights = torch.where(orientations.eq(1), low_heights, high_heights)
    detail_widths = torch.where(orientations.eq(2), low_widths, high_widths)
    approximation = basis_rounds.eq(0)
    valid = (
        basis_rounds.ge(0)
        & basis_rounds.le(row_levels)
        & addresses[:, 1].ge(0)
        & addresses[:, 2].ge(0)
        & torch.where(
            approximation,
            orientations.eq(0)
            & addresses[:, 1].lt(root_heights)
            & addresses[:, 2].lt(root_widths),
            orientations.ge(1)
            & orientations.le(3)
            & addresses[:, 1].lt(detail_heights)
            & addresses[:, 2].lt(detail_widths),
        )
    )
    if not bool(valid.all().to(device="cpu")):
        raise ValueError(
            "Haar addresses must lie in the declared level/orientation planes"
        )

    document_root_divisors = torch.bitwise_left_shift(
        torch.ones_like(document_level_counts), document_level_counts
    )
    document_root_heights = torch.div(
        source_shapes[:, 0] + document_root_divisors - 1,
        document_root_divisors,
        rounding_mode="floor",
    )
    document_root_widths = torch.div(
        source_shapes[:, 1] + document_root_divisors - 1,
        document_root_divisors,
        rounding_mode="floor",
    )
    root_offsets = exclusive_prefix_offsets(
        document_root_heights * document_root_widths
    )
    root_documents = packed_owner_ids(root_offsets)
    root_slots = torch.arange(
        int(root_offsets[-1].to(device="cpu")),
        dtype=torch.int64,
        device=addresses.device,
    )
    root_local_positions = root_slots - root_offsets.index_select(
        0, root_documents
    )
    root_width_rows = document_root_widths.index_select(0, root_documents)
    root_addresses = torch.stack((
        torch.zeros_like(root_local_positions),
        torch.div(root_local_positions, root_width_rows, rounding_mode="floor"),
        torch.remainder(root_local_positions, root_width_rows),
        torch.zeros_like(root_local_positions),
    ), dim=1)

    ancestor_counts = (basis_rounds - 1).clamp_min(0)
    ancestor_offsets = exclusive_prefix_offsets(ancestor_counts)
    descendant_positions = packed_owner_ids(ancestor_offsets)
    ancestor_slots = torch.arange(
        int(ancestor_offsets[-1].to(device="cpu")),
        dtype=torch.int64,
        device=addresses.device,
    )
    ancestor_basis_rounds = (
        ancestor_slots
        - ancestor_offsets.index_select(0, descendant_positions)
        + 1
    )
    descendant_addresses = addresses.index_select(0, descendant_positions)
    ancestor_shifts = descendant_addresses[:, 0] - ancestor_basis_rounds
    ancestor_addresses = torch.stack((
        ancestor_basis_rounds,
        torch.bitwise_right_shift(descendant_addresses[:, 1], ancestor_shifts),
        torch.bitwise_right_shift(descendant_addresses[:, 2], ancestor_shifts),
        descendant_addresses[:, 3],
    ), dim=1)
    address_documents = torch.cat((
        documents,
        root_documents,
        documents.index_select(0, descendant_positions),
    ))
    all_addresses = torch.cat((addresses, root_addresses, ancestor_addresses))
    unique_rows = torch.unique(
        torch.cat((address_documents[:, None], all_addresses), dim=1),
        dim=0,
        sorted=True,
    )
    closed_documents = unique_rows[:, 0]
    return PackedHaarDocumentSupport(
        source_shapes=source_shapes,
        level_counts=document_level_counts,
        addresses=unique_rows[:, 1:],
        address_offsets=exclusive_prefix_offsets(torch.bincount(
            closed_documents,
            minlength=source_shapes.shape[0],
        )),
    )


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
            plane_bases = leading_bases(plane_counts)
            block_bases = leading_bases(block_counts)
            for missing_position, (
                key,
                (_shape, levels, scalar_count),
                plane_begin,
                plane_count,
                block_begin,
                block_count,
            ) in enumerate(
                zip(
                    missing,
                    missing_declarations,
                    plane_bases,
                    plane_counts,
                    block_bases,
                    block_counts,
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
) -> tuple[int, int]:
    """Return exact live-plane and dyadic-block counts from CPU geometry."""

    detail_shapes, root_shape = _haar_detail_shapes(source_shape, level_count)
    row_counts = [root_shape[0] * root_shape[1]]
    row_counts.extend(
        height * width
        for orientation_shapes in detail_shapes
        for height, width in orientation_shapes
        if height > 0 and width > 0
    )
    return len(row_counts), sum(row_count.bit_count() for row_count in row_counts)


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
    plane_stages = torch.where(
        plane_basis.le(1), torch.zeros_like(plane_basis), plane_basis - 1
    )
    mandatory_row_counts = torch.where(
        plane_stages.eq(0), plane_row_counts, torch.zeros_like(plane_row_counts)
    ).sum(1)

    live = valid_planes.flatten()
    live_documents = plane_documents.flatten()[live]
    live_basis = plane_basis.flatten()[live]
    live_orientations = plane_orientation.flatten()[live]
    live_widths = plane_widths.flatten()[live]
    live_origins = plane_origins.flatten()[live]
    live_stages = plane_stages.flatten()[live]
    live_counts = plane_row_counts.flatten()[live]
    live_plane_positions = torch.arange(
        live_counts.shape[0], dtype=torch.int64, device=device
    )

    bit_ordinals = torch.arange(
        62, -1, -1, dtype=torch.int64, device=device
    )
    bit_sizes = torch.bitwise_left_shift(
        torch.ones_like(bit_ordinals), bit_ordinals
    )
    chunk_present = torch.bitwise_and(
        live_counts[:, None], bit_sizes[None]
    ).gt(0)
    chunk_sizes = torch.where(
        chunk_present, bit_sizes[None], torch.zeros_like(bit_sizes)[None]
    )
    chunk_origins = chunk_sizes.cumsum(1) - chunk_sizes
    block_plane_positions = live_plane_positions[:, None].expand_as(
        chunk_sizes
    )[chunk_present]
    block_counts = chunk_sizes[chunk_present]
    block_plane_origins = chunk_origins[chunk_present]
    block_documents = live_documents.index_select(0, block_plane_positions)
    block_complete_origins = (
        live_origins.index_select(0, block_plane_positions)
        + block_plane_origins
    )
    block_stages = live_stages.index_select(0, block_plane_positions)
    block_document_offsets = exclusive_prefix_offsets(
        torch.bincount(block_documents, minlength=document_count)
    )
    return PackedCompactHaarTaskBasisLayout(
        source_shapes=shapes,
        level_counts=levels,
        runtime_scalar_counts=scalar_counts,
        maximum_level_count=maximum_level,
        runtime_scalar_capacity=runtime_scalar_capacity,
        document_row_offsets=document_row_offsets,
        mandatory_row_counts=mandatory_row_counts,
        plane_document_ids=live_documents,
        plane_basis_rounds=live_basis,
        plane_orientations=live_orientations,
        plane_widths=live_widths,
        plane_complete_row_origins=live_origins,
        block_plane_positions=block_plane_positions,
        block_plane_local_origins=block_plane_origins,
        blocks=PackedCompactCoefficientRowBlocks(
            document_offsets=block_document_offsets,
            document_row_counts=document_row_counts,
            document_ids=block_documents,
            row_counts=block_counts,
            complete_row_origins=block_complete_origins,
            refinement_stages=block_stages,
        ),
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
    plane_bases = leading_bases(plane_counts)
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
    block_plane_adjustments = first.source_shapes.new_tensor(
        tuple(
            plane_base - template.plane_begin
            for plane_base, template in zip(
                plane_bases,
                templates,
                strict=True,
            )
        )
    ).repeat_interleave(
        block_counts_tensor,
        output_size=sum(block_counts),
    )
    return first._replace(
        source_shapes=torch.cat(
            tuple(
                template.layout.source_shapes[
                    template.document_position : template.document_position + 1
                ]
                for template in templates
            )
        ),
        level_counts=torch.cat(
            tuple(
                template.layout.level_counts[
                    template.document_position : template.document_position + 1
                ]
                for template in templates
            )
        ),
        runtime_scalar_counts=torch.cat(
            tuple(
                template.layout.runtime_scalar_counts[
                    template.document_position : template.document_position + 1
                ]
                for template in templates
            )
        ),
        maximum_level_count=max(template.level_count for template in templates),
        runtime_scalar_capacity=max(
            template.runtime_scalar_count for template in templates
        ),
        document_row_offsets=exclusive_prefix_offsets(document_row_counts),
        mandatory_row_counts=torch.cat(
            tuple(
                template.layout.mandatory_row_counts[
                    template.document_position : template.document_position + 1
                ]
                for template in templates
            )
        ),
        plane_document_ids=plane_document_ids,
        plane_basis_rounds=torch.cat(
            tuple(
                template.layout.plane_basis_rounds[
                    template.plane_begin : template.plane_limit
                ]
                for template in templates
            )
        ),
        plane_orientations=torch.cat(
            tuple(
                template.layout.plane_orientations[
                    template.plane_begin : template.plane_limit
                ]
                for template in templates
            )
        ),
        plane_widths=torch.cat(
            tuple(
                template.layout.plane_widths[
                    template.plane_begin : template.plane_limit
                ]
                for template in templates
            )
        ),
        plane_complete_row_origins=torch.cat(
            tuple(
                template.layout.plane_complete_row_origins[
                    template.plane_begin : template.plane_limit
                ]
                for template in templates
            )
        ),
        block_plane_positions=(
            torch.cat(
                tuple(
                    template.layout.block_plane_positions[
                        template.block_begin : template.block_limit
                    ]
                    for template in templates
                )
            )
            + block_plane_adjustments
        ),
        block_plane_local_origins=torch.cat(
            tuple(
                template.layout.block_plane_local_origins[
                    template.block_begin : template.block_limit
                ]
                for template in templates
            )
        ),
        blocks=first.blocks._replace(
            document_offsets=exclusive_prefix_offsets(
                block_counts_tensor
            ),
            document_row_counts=document_row_counts,
            document_ids=block_document_ids,
            row_counts=torch.cat(
                tuple(
                    template.layout.blocks.row_counts[
                        template.block_begin : template.block_limit
                    ]
                    for template in templates
                )
            ),
            complete_row_origins=torch.cat(
                tuple(
                    template.layout.blocks.complete_row_origins[
                        template.block_begin : template.block_limit
                    ]
                    for template in templates
                )
            ),
            refinement_stages=torch.cat(
                tuple(
                    template.layout.blocks.refinement_stages[
                        template.block_begin : template.block_limit
                    ]
                    for template in templates
                )
            ),
        ),
    )


def _compact_haar_block_addresses(
    layout: PackedCompactHaarTaskBasisLayout,
    block_positions: torch.Tensor,
    block_local_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unrank compact block-local rows to Haar addresses and documents."""

    planes = layout.block_plane_positions.index_select(0, block_positions)
    plane_positions = (
        layout.block_plane_local_origins.index_select(0, block_positions)
        + block_local_positions
    )
    widths = layout.plane_widths.index_select(0, planes)
    return (
        torch.stack((
            layout.plane_basis_rounds.index_select(0, planes),
            torch.div(plane_positions, widths, rounding_mode="floor"),
            torch.remainder(plane_positions, widths),
            layout.plane_orientations.index_select(0, planes),
        ), dim=1),
        layout.plane_document_ids.index_select(0, planes),
    )


@triton.jit
def _compact_haar_plane_position_tl(
    plane_document_ids,
    plane_basis_rounds,
    plane_orientations,
    plane_count,
    document,
    basis_round,
    orientation,
    live,
    KEY_STRIDE: tl.constexpr,
):
    """Find one compact plane from its document/basis/orientation key."""

    target = document * KEY_STRIDE + basis_round * 4 + orientation
    low = tl.zeros(document.shape, tl.int64)
    high = plane_count.to(tl.int64) + tl.zeros(document.shape, tl.int64)
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        middle_key = (
            tl.load(plane_document_ids + middle, mask=searching, other=0)
            * KEY_STRIDE
            + tl.load(plane_basis_rounds + middle, mask=searching, other=0)
            * 4
            + tl.load(plane_orientations + middle, mask=searching, other=0)
        )
        less = middle_key < target
        low = tl.where(searching & less, middle + 1, low)
        high = tl.where(searching & ~less, middle, high)
        searching = live & (low < high)
    return low


@triton.jit
def _compact_haar_closure_key_hash_tl(key):
    """Disperse nonnegative complete-row keys inside a power-of-two table."""

    value = key.to(tl.uint64)
    multiplier = tl.full(
        key.shape,
        -7046029254386353131,
        tl.int64,
    ).to(tl.uint64)
    value *= multiplier
    return value ^ (value >> 32)


@triton.jit
def _compact_haar_insert_activation_tl(
    table_keys,
    table_activation_ranks,
    table_mask,
    key,
    activation_rank,
):
    """Insert one key and atomically retain its minimum activation rank."""

    slot = (
        _compact_haar_closure_key_hash_tl(key)
        & table_mask.to(tl.uint64)
    ).to(tl.int64)
    pending = tl.full(key.shape, True, tl.int1)
    empty_key = tl.full(key.shape, -1, tl.int64)
    while tl.sum(pending.to(tl.int32), axis=0) > 0:
        previous = tl.atomic_cas(
            table_keys + slot,
            empty_key,
            key.to(tl.int64),
        )
        matched = pending & (
            (previous == empty_key) | (previous == key)
        )
        tl.atomic_min(
            table_activation_ranks + slot,
            activation_rank,
            mask=matched,
        )
        pending &= ~matched
        slot = tl.where(pending, (slot + 1) & table_mask, slot)


@triton.jit(
    do_not_specialize=["prefix_count", "mandatory_count", "document_count"],
    do_not_specialize_on_alignment=["prefix_count", "mandatory_count"],
)
def _compact_haar_closure_key_reduction_kernel(
    prefix_block_positions,
    prefix_block_local_positions,
    prefix_complete_row_positions,
    prefix_race_ranks,
    prefix_count,
    block_plane_positions,
    block_plane_local_origins,
    plane_document_ids,
    plane_basis_rounds,
    plane_orientations,
    plane_widths,
    plane_complete_row_origins,
    plane_count,
    document_row_offsets,
    document_race_offsets,
    mandatory_offsets,
    mandatory_count,
    document_count,
    table_keys,
    table_activation_ranks,
    table_mask,
    PLANE_KEY_STRIDE: tl.constexpr,
    MAXIMUM_LEVEL_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Hash-reduce a bounded race prefix, its ancestors, and its floor."""

    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    prefix_live = position < prefix_count
    block = tl.load(
        prefix_block_positions + position,
        mask=prefix_live,
        other=0,
    )
    plane = tl.load(
        block_plane_positions + block,
        mask=prefix_live,
        other=0,
    )
    document = tl.load(
        plane_document_ids + plane,
        mask=prefix_live,
        other=0,
    ).to(tl.int64)
    basis_round = tl.load(
        plane_basis_rounds + plane,
        mask=prefix_live,
        other=0,
    ).to(tl.int64)
    orientation = tl.load(
        plane_orientations + plane,
        mask=prefix_live,
        other=0,
    ).to(tl.int64)
    width = tl.load(
        plane_widths + plane,
        mask=prefix_live,
        other=1,
    ).to(tl.int64)
    plane_local_position = tl.load(
        block_plane_local_origins + block,
        mask=prefix_live,
        other=0,
    ) + tl.load(
        prefix_block_local_positions + position,
        mask=prefix_live,
        other=0,
    )
    row = plane_local_position // width
    column = plane_local_position - row * width
    activation_rank = tl.load(
        prefix_race_ranks + position,
        mask=prefix_live,
        other=0,
    )
    document_origin = tl.load(
        document_row_offsets + document,
        mask=prefix_live,
        other=0,
    )
    complete_row_position = tl.load(
        prefix_complete_row_positions + position,
        mask=prefix_live,
        other=0,
    )
    # Inactive tail lanes share one ignored negative key. This lets the
    # vectorized open-addressing reduction use the unmasked int64 CAS while
    # preserving every nonnegative complete-row key exactly.
    inactive_key = tl.full(position.shape, -2, tl.int64)
    _compact_haar_insert_activation_tl(
        table_keys,
        table_activation_ranks,
        table_mask,
        tl.where(
            prefix_live,
            document_origin + complete_row_position,
            inactive_key,
        ),
        tl.where(prefix_live, activation_rank, 0),
    )
    for ancestor_round in range(1, MAXIMUM_LEVEL_COUNT + 1):
        ancestor_live = prefix_live & (ancestor_round < basis_round)
        shift = basis_round - ancestor_round
        ancestor_row = row >> tl.maximum(shift, 0)
        ancestor_column = column >> tl.maximum(shift, 0)
        ancestor_plane = _compact_haar_plane_position_tl(
            plane_document_ids,
            plane_basis_rounds,
            plane_orientations,
            plane_count,
            document,
            ancestor_round,
            orientation,
            ancestor_live,
            KEY_STRIDE=PLANE_KEY_STRIDE,
        )
        ancestor_width = tl.load(
            plane_widths + ancestor_plane,
            mask=ancestor_live,
            other=1,
        )
        ancestor_local_position = tl.load(
            plane_complete_row_origins + ancestor_plane,
            mask=ancestor_live,
            other=0,
        ) + ancestor_row * ancestor_width + ancestor_column
        _compact_haar_insert_activation_tl(
            table_keys,
            table_activation_ranks,
            table_mask,
            tl.where(
                ancestor_live,
                document_origin + ancestor_local_position,
                inactive_key,
            ),
            tl.where(ancestor_live, activation_rank, 0),
        )

    mandatory_live = position < mandatory_count
    mandatory_document = find_ragged_segment(
        mandatory_offsets,
        document_count,
        position,
        mandatory_live,
    )
    mandatory_local_position = position - tl.load(
        mandatory_offsets + mandatory_document,
        mask=mandatory_live,
        other=0,
    )
    mandatory_origin = tl.load(
        document_row_offsets + mandatory_document,
        mask=mandatory_live,
        other=0,
    )
    mandatory_activation = (
        tl.load(
            document_race_offsets + mandatory_document + 1,
            mask=mandatory_live,
            other=0,
        )
        - tl.load(
            document_race_offsets + mandatory_document,
            mask=mandatory_live,
            other=0,
        )
    )
    _compact_haar_insert_activation_tl(
        table_keys,
        table_activation_ranks,
        table_mask,
        tl.where(
            mandatory_live,
            mandatory_origin + mandatory_local_position,
            inactive_key,
        ),
        tl.where(mandatory_live, mandatory_activation, 0),
    )


def _compact_haar_causal_radix_key(
    documents: torch.Tensor,
    stages: torch.Tensor,
    root_span_positions: torch.Tensor,
    refinement_ranks: torch.Tensor,
) -> torch.Tensor:
    """Pack one nonnegative causal tuple for a single radix ordering."""

    columns = (documents, stages, root_span_positions, refinement_ranks)
    maxima = torch.stack(tuple(column.max() for column in columns)).to(
        device="cpu"
    ).tolist()
    bit_widths = tuple(max(1, int(value).bit_length()) for value in maxima)
    if sum(bit_widths) > 63:
        raise ValueError("compact Haar causal radix key exceeds int64 storage")
    key = torch.zeros_like(documents)
    for column, bit_width in zip(columns, bit_widths, strict=True):
        key = torch.bitwise_left_shift(key, bit_width) | column
    return key


def select_compact_haar_task_basis_layout(
    layout: PackedCompactHaarTaskBasisLayout,
    prefix: PackedCompactCoefficientRacePrefix,
    coefficient_row_budgets: torch.Tensor,
) -> TaskBasisLayoutSelection:
    """Lower one bounded race prefix directly to selected causal Haar rows.

    The compact complete-row ordinal is the one candidate identity throughout
    the reduction. One bounded open-addressed reduction inserts each race row,
    its detail ancestors, and the stage-zero floor while retaining minimum
    activation rank per key. Descendant activation feeds the shared scalar-
    budget cut. One packed causal radix key then orders retained rows by the
    declared generalized-Morton relation; no explicit complete layout,
    product-refinement index, topology, or expanded ancestor tensor exists.
    """

    prefix_planes = layout.block_plane_positions.index_select(
        0, prefix.block_positions
    )
    prefix_basis_rounds = layout.plane_basis_rounds.index_select(
        0, prefix_planes
    )
    ancestor_contribution_count = int(
        (prefix_basis_rounds - 1).clamp_min(0).sum().to(device="cpu")
    )
    mandatory_offsets = exclusive_prefix_offsets(layout.mandatory_row_counts)
    mandatory_count = int(mandatory_offsets[-1].to(device="cpu"))
    contribution_capacity = (
        prefix.block_positions.shape[0]
        + ancestor_contribution_count
        + mandatory_count
    )
    table_capacity = 1 << max(
        1,
        (2 * contribution_capacity - 1).bit_length(),
    )
    table_keys = torch.full(
        (table_capacity,),
        -1,
        dtype=torch.int64,
        device=layout.source_shapes.device,
    )
    table_activation_ranks = torch.full_like(
        table_keys,
        torch.iinfo(torch.int64).max,
    )
    work_count = max(prefix.block_positions.shape[0], mandatory_count)
    block = 128
    _compact_haar_closure_key_reduction_kernel[
        (triton.cdiv(work_count, block),)
    ](
        prefix.block_positions,
        prefix.block_local_positions,
        prefix.complete_row_positions,
        prefix.race_ranks,
        prefix.block_positions.shape[0],
        layout.block_plane_positions,
        layout.block_plane_local_origins,
        layout.plane_document_ids,
        layout.plane_basis_rounds,
        layout.plane_orientations,
        layout.plane_widths,
        layout.plane_complete_row_origins,
        layout.plane_document_ids.shape[0],
        layout.document_row_offsets,
        prefix.document_offsets,
        mandatory_offsets,
        mandatory_count,
        layout.source_shapes.shape[0],
        table_keys,
        table_activation_ranks,
        table_capacity - 1,
        PLANE_KEY_STRIDE=4 * (HAAR_MAXIMUM_COMPACT_LEVEL_COUNT + 1),
        MAXIMUM_LEVEL_COUNT=layout.maximum_level_count,
        BLOCK=block,
        num_warps=4,
    )
    occupied = table_keys.ge(0)
    safe_global_positions = table_keys.clamp_min(0)
    candidate_documents = torch.searchsorted(
        layout.document_row_offsets[1:],
        safe_global_positions,
        right=True,
    )
    candidate_local_positions = safe_global_positions - (
        layout.document_row_offsets.index_select(0, candidate_documents)
    )
    block_global_ends = (
        layout.document_row_offsets.index_select(
            0, layout.blocks.document_ids
        )
        + layout.blocks.complete_row_origins
        + layout.blocks.row_counts
    )
    candidate_blocks = torch.searchsorted(
        block_global_ends,
        safe_global_positions,
        right=True,
    )
    candidate_addresses, _ = _compact_haar_block_addresses(
        layout,
        candidate_blocks,
        candidate_local_positions
        - layout.blocks.complete_row_origins.index_select(
            0, candidate_blocks
        ),
    )
    candidate_stages = torch.where(
        candidate_addresses[:, 0].eq(0),
        torch.zeros_like(candidate_addresses[:, 0]),
        candidate_addresses[:, 0] - 1,
    )
    retained = select_activation_rank_node_budget(
        prefix.document_offsets,
        candidate_documents,
        table_activation_ranks,
        occupied.to(torch.int64),
        occupied & candidate_stages.eq(0),
        coefficient_row_budgets,
    ) & occupied

    addresses = candidate_addresses[retained]
    documents = candidate_documents[retained]
    complete_row_positions = candidate_local_positions[retained]
    stages = candidate_stages[retained]

    row_levels = layout.level_counts.index_select(0, documents)
    root_divisors = torch.bitwise_left_shift(
        torch.ones_like(row_levels), row_levels
    )
    row_shapes = layout.source_shapes.index_select(0, documents)
    root_heights = torch.div(
        row_shapes[:, 0] + root_divisors - 1,
        root_divisors,
        rounding_mode="floor",
    )
    root_widths = torch.div(
        row_shapes[:, 1] + root_divisors - 1,
        root_divisors,
        rounding_mode="floor",
    )
    root_coordinates = torch.stack((
        torch.bitwise_right_shift(addresses[:, 1], stages),
        torch.bitwise_right_shift(addresses[:, 2], stages),
    ), dim=1)
    root_shapes = torch.stack((root_heights, root_widths), dim=1)
    root_ranks = dyadic_product_morton_ranks(
        root_coordinates,
        root_shapes,
    )

    root_counts = root_heights * root_widths
    document_root_divisors = torch.bitwise_left_shift(
        torch.ones_like(layout.level_counts), layout.level_counts
    )
    document_root_shapes = torch.div(
        layout.source_shapes + document_root_divisors[:, None] - 1,
        document_root_divisors[:, None],
        rounding_mode="floor",
    )
    document_root_counts = document_root_shapes.prod(1)
    document_root_span_counts = document_root_counts * torch.where(
        layout.level_counts.gt(0),
        layout.level_counts.new_full(layout.level_counts.shape, 4),
        torch.ones_like(layout.level_counts),
    )
    root_span_bases = exclusive_prefix_offsets(document_root_span_counts)
    local_root_span_positions = torch.where(
        addresses[:, 0].eq(0),
        root_ranks,
        root_counts + root_ranks * 3 + addresses[:, 3] - 1,
    )
    root_span_positions = (
        root_span_bases.index_select(0, documents)
        + local_root_span_positions
    )

    refinement_extents = torch.bitwise_left_shift(
        torch.ones_like(stages),
        stages,
    )
    refinement_shapes = refinement_extents[:, None].expand(
        -1,
        HAAR_SUPPORT_AXIS_COUNT,
    )
    refinement_ranks = dyadic_product_morton_ranks(
        torch.bitwise_and(
            addresses[:, 1:3],
            refinement_extents[:, None] - 1,
        ),
        refinement_shapes,
    )
    causal_key = _compact_haar_causal_radix_key(
        documents,
        stages,
        local_root_span_positions,
        refinement_ranks,
    )
    causal_order = torch.argsort(causal_key)
    addresses = addresses.index_select(0, causal_order)
    documents = documents.index_select(0, causal_order)
    stages = stages.index_select(0, causal_order)
    root_span_positions = root_span_positions.index_select(0, causal_order)
    complete_row_positions = complete_row_positions.index_select(
        0, causal_order
    )
    document_count = layout.source_shapes.shape[0]
    document_offsets = exclusive_prefix_offsets(torch.bincount(
        documents,
        minlength=document_count,
    ))
    node_positions = torch.arange(
        addresses.shape[0], dtype=torch.int64, device=addresses.device
    )
    return TaskBasisLayoutSelection(
        rows=PackedBasisRowLayout(
            addresses=addresses,
            root_span_positions=root_span_positions,
            refinement_stages=stages,
            refinement_node_positions=node_positions,
            complete_row_positions=complete_row_positions,
            valid_counts=layout.runtime_scalar_counts.index_select(
                0, documents
            ),
            document_ids=documents,
            document_offsets=document_offsets,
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
    """Lower explicit sparse Haar addresses through the one shared hierarchy.

    The supplied relation names support, not retained-by-epsilon values. Every
    approximation root and every required detail ancestor is inserted before
    generalized Morton lowering; later source value acquisition evaluates the
    resulting address rows, including any zero-valued structural rows.
    """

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
    closed_support = _ancestor_closed_packed_haar_support(
        support,
        document_level_counts,
        device,
    )
    addresses = closed_support.addresses
    address_bounds = closed_support.address_offsets.to(device="cpu").tolist()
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
    refinement_stage_counts = []
    refinement_schedule_documents = []
    refinement_schedule_counts = []
    source_geometry_documents = []
    source_geometry_counts = []
    root_base = 0

    for document_position, (
        source_shape,
        document_level_count,
        document_addresses,
    ) in enumerate(
        zip(
            source_shapes.tolist(),
            document_level_counts.tolist(),
            (
                addresses[address_bounds[document]:address_bounds[document + 1]]
                for document in range(source_shapes.shape[0])
            ),
            strict=True,
        )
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
        _, (root_height, root_width) = _haar_detail_shapes(
            source_shape,
            level_count,
        )
        root_count = root_height * root_width
        root_order, root_inverse = plane_morton_order(
            root_height,
            root_width,
            device,
        )
        root_positions = torch.arange(
            root_count,
            dtype=torch.int64,
            device=root_order.device,
        )
        basis_rounds = document_addresses[:, 0]
        document_stages = torch.where(
            basis_rounds.eq(0),
            torch.zeros_like(basis_rounds),
            basis_rounds - 1,
        )
        root_rows = torch.bitwise_right_shift(
            document_addresses[:, 1],
            document_stages,
        )
        root_columns = torch.bitwise_right_shift(
            document_addresses[:, 2],
            document_stages,
        )
        root_planes = root_rows * root_width + root_columns
        root_ranks = root_inverse.index_select(0, root_planes)
        detail_root_spans = (
            root_count
            + root_ranks * 3
            + document_addresses[:, 3]
            - 1
        )
        coefficient_root_spans = torch.where(
            basis_rounds.eq(0),
            root_ranks,
            detail_root_spans,
        )
        local_masks = torch.bitwise_left_shift(
            torch.ones_like(document_stages),
            document_stages,
        ) - 1
        refinement_coordinates = torch.stack(
            (
                torch.bitwise_and(document_addresses[:, 1], local_masks),
                torch.bitwise_and(document_addresses[:, 2], local_masks),
            ),
            dim=1,
        )
        detail_root_count = 0 if level_count == 0 else root_count * 3
        root_span_count = root_count + detail_root_count
        coefficient_count = document_addresses.shape[0]
        refinement_coordinate_documents.append(
            refinement_coordinates.reshape(-1)
        )
        root_position_documents.append(
            coefficient_root_spans + root_base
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
        refinement_stage_counts.append(stage_count)
        refinement_schedule_documents.append(schedule)
        refinement_schedule_counts.append(schedule.shape[0])
        source_geometry_documents.append(source_geometry)
        source_geometry_counts.append(source_geometry.shape[0])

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


def compile_haar_task_basis_layout(
    source_shapes: torch.Tensor,
    level_counts: int | torch.Tensor,
    runtime_scalar_count: int | torch.Tensor,
    descriptor_width: int,
    device: torch.device | str,
    template_cache: TaskBasisDocumentLayoutTemplateCache | None = None,
) -> CompleteTaskBasisDocumentLayout:
    """Pack dense Haar documents from immutable declared-layout templates.

    A run-owned cache permits repeated geometry to reuse one value-free
    lowering across independently drawn shards. Without one, the same
    mechanism still deduplicates declarations within this call. Source
    identities and coefficient values remain outside both template and key.
    """

    target_device = torch.device(device)
    document_level_counts = _haar_document_level_counts(
        source_shapes,
        level_counts,
        target_device,
    )
    runtime_scalar_counts = _haar_runtime_scalar_counts(
        runtime_scalar_count,
        source_shapes.shape[0],
        target_device,
    )
    match template_cache:
        case TaskBasisDocumentLayoutTemplateCache() as shared_templates:
            pass
        case None:
            shared_templates = TaskBasisDocumentLayoutTemplateCache(
                source_shapes.shape[0]
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis layout template cache {unsupported!r}"
            )

    layouts = []
    for source_shape, level_count, document_scalar_count in zip(
        source_shapes.tolist(),
        document_level_counts.tolist(),
        runtime_scalar_counts.tolist(),
        strict=True,
    ):
        height, width = map(int, source_shape)
        levels = int(level_count)
        scalar_count = int(document_scalar_count)
        key = TaskBasisDocumentLayoutTemplateKey(
            geometry=(HAAR_SUPPORT_AXIS_COUNT, height, width),
            refinement=(HAAR_SYNTHESIS_LEVEL_COUNT_RECORD, levels),
            boundary=(
                HAAR_TEMPORAL_AXIS_COUNT,
                scalar_count,
                descriptor_width,
            ),
            device=target_device,
        )
        match shared_templates.find(key, CompleteTaskBasisDocumentLayout):
            case CompleteTaskBasisDocumentLayout() as layout:
                pass
            case None:
                layout = shared_templates.retain(
                    key,
                    compile_explicit_haar_task_basis_layout(
                        complete_haar_document_support(
                            torch.tensor(
                                ((height, width),),
                                dtype=torch.int64,
                            ),
                            torch.tensor((levels,), dtype=torch.int64),
                            target_device,
                        ),
                        scalar_count,
                        descriptor_width,
                        target_device,
                    ),
                )
            case unsupported:
                raise TypeError(
                    f"unsupported cached task-basis layout {unsupported!r}"
                )
        layouts.append(layout)
    return pack_complete_task_basis_document_layouts(tuple(layouts))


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
    "compile_explicit_haar_task_basis_layout",
    "compile_haar_task_basis_layout",
    "complete_haar_document_support",
    "PackedHaarDocumentSupport",
    "select_compact_haar_task_basis_layout",
]
