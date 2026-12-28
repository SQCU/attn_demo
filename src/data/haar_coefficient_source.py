"""Exact spatial Haar rows lowered through the shared declared-document path."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise
from typing import Literal, NamedTuple

import torch
import triton
import triton.language as tl
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .basis_geometry import stacked_axis_records
from .basis_rejection import (
    RacePrefix,
    PackedCompactCoefficientRowBlocks,
    select_activation_rank_node_budget,
)
from .basis_rows import PackedBasisRowLayout, TaskBasisLayoutSelection
from .coefficient_population_preconditioning import (
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
)
from .document_lowering import (
    CompleteTaskBasisDocumentLayout,
    DeclaredCoefficientDomain,
    ExplicitCoefficientDocumentLayout,
    PackedGeometryPayloadRows,
    TaskBasisDocumentLayoutTemplateCache,
    TaskBasisDocumentLayoutTemplateKey,
    TaskBasisGeometryLayout,
    complete_task_basis_document_layout,
    lower_declared_document_layout,
    packed_task_basis_geometry_layout,
)
from .haar import (
    PackedHaarAnalysisSchedule,
    accumulate_packed_haar_coefficients_,
    packed_haar_analysis_schedule,
    synthesize_packed_haar_coefficients_,
)
from .product_refinement import (
    PackedCausalRootSpans,
    dyadic_product_morton_ranks,
    dyadic_product_schedule,
    leading_bases,
    lexicographic_relation_order,
)
from .sampled_fields import (
    PackedSampledFieldGeometry,
    PackedSampledFields,
    PackedScalarLaneToRGBPresentation,
    packed_sampled_field_geometry,
)
from .source_sampling import exclusive_prefix_offsets, packed_owner_ids


HAAR_SYNTHESIS_LEVEL_COUNT_RECORD = 7100
HaarPopulationClassLaw = Literal[
    "approximation_detail_v1",
    "orientation_v1",
]


class HaarTaskBasisConfig(NamedTuple):
    support_rms_law: str
    population_class_law: HaarPopulationClassLaw


class HaarTaskBasisSourcePlan(NamedTuple):
    """One common Haar layout around an opaque source-authored plan."""

    source_authority: object
    coefficient_layout: "PackedCompactHaarTaskBasisLayout"
    source_identities: torch.Tensor
    source_shapes: torch.Tensor
    rgb_presentation: PackedScalarLaneToRGBPresentation
    value_scalar_capacity: int
    descriptor_width: int
    acquisition_byte_counts: torch.Tensor


class HaarTaskBasisValueRequest(NamedTuple):
    """Requested source-authored row identities in caller order."""

    addresses: torch.Tensor
    document_ids: torch.Tensor
    complete_row_positions: torch.Tensor


def haar_coefficient_row_boundary(
    rows: PackedBasisRowLayout,
    source_shapes: torch.Tensor,
    population_class_law: HaarPopulationClassLaw,
) -> PackedCoefficientRowBoundary:
    """Declare Haar population coordinates and continuous-domain row scale."""

    basis_rounds = rows.addresses[:, 0].to(torch.int64).contiguous()
    match population_class_law:
        case "approximation_detail_v1":
            statistical_class_ids = basis_rounds.ne(0).to(torch.int64)
        case "orientation_v1":
            statistical_class_ids = (
                rows.addresses[:, 3].to(torch.int64).contiguous()
            )
    row_shapes = source_shapes.to(
        dtype=torch.float64,
        device=rows.addresses.device,
    ).index_select(0, rows.document_ids)
    quadrature_factors = torch.sqrt(row_shapes[:, 0] * row_shapes[:, 1])
    detail_dilation_exponents = torch.where(
        basis_rounds.gt(1),
        1 - basis_rounds,
        torch.zeros_like(basis_rounds),
    )
    return PackedCoefficientRowBoundary(
        statistical_coordinates=PackedCoefficientRowStatisticalCoordinates(
            statistical_class_ids=statistical_class_ids,
            resolution_band_ids=basis_rounds,
        ),
        scale_covariant_factors=(
            quadrature_factors
            * torch.exp2(detail_dilation_exponents.to(torch.float64))
        ),
    )


def haar_task_basis_config_from_mapping(
    values: Mapping[str, object],
) -> HaarTaskBasisConfig:
    match values:
        case {
            "support_rms_law": (
                "document_coefficient_row_l2_rms_v1" as support_rms_law
            ),
            "population_class_law": (
                "approximation_detail_v1" | "orientation_v1"
            ) as population_class_law,
            **remaining,
        } if not remaining:
            return HaarTaskBasisConfig(support_rms_law, population_class_law)
        case unsupported:
            raise TypeError(
                f"unsupported Haar task-basis configuration {unsupported!r}"
            )


class HaarSynthesisGeometry(NamedTuple):
    """Decoded-header operands, including each document's Haar level count."""

    sampled_field: PackedSampledFieldGeometry
    levels: torch.Tensor


class HaarRasterSynthesisAccumulator(NamedTuple):
    """Mergeable sparse coefficient state for one packed inverse pyramid."""

    samples: PackedSampledFields
    schedule: PackedHaarAnalysisSchedule
    coefficient_values: torch.Tensor


def haar_synthesis_geometry(
    geometry: PackedIntegerDescriptorRows,
) -> HaarSynthesisGeometry | None:
    """Decode the complete Haar synthesis functional from metadata alone."""

    summaries = geometry_schema.summary_rows(geometry)
    document_count = summaries.shape[0]
    axis_records = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_AXIS_RECORD,
    )
    axis_rows = axis_records.values[
        :,
        geometry_schema.AXIS_LOCAL_ORDINAL_COLUMN:
        geometry_schema.AXIS_RECORD_USED_COLUMN_COUNT,
    ]
    axis_counts = axis_records.document_row_offsets.diff()
    axis_documents = packed_owner_ids(axis_records.document_row_offsets)
    axis_ordinals = axis_rows[:, geometry_schema.AXIS_VALUE_LOCAL_ORDINAL]
    admitted_axes = axis_ordinals.ge(0) & axis_ordinals.lt(2)
    admitted_documents = axis_documents[admitted_axes]
    admitted_ordinals = axis_ordinals[admitted_axes]
    axis_positions = admitted_documents * 2 + admitted_ordinals
    axis_extents = axis_rows.new_zeros(document_count * 2).index_add(
        0,
        axis_positions,
        axis_rows[admitted_axes, geometry_schema.AXIS_VALUE_EXTENT],
    ).view(document_count, 2)
    ordinal_counts = torch.zeros(
        document_count * 2,
        dtype=torch.int64,
        device=axis_rows.device,
    ).index_add(
        0,
        axis_positions,
        torch.ones_like(axis_positions),
    ).view(document_count, 2)
    summary_records = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_SUMMARY_RECORD,
    )
    source_records = geometry_schema.select_records(
        geometry,
        geometry_schema.BASIS_GEOMETRY_SOURCE_RECORD,
    )
    haar_mask = source_records.values[
        :, geometry_schema.SOURCE_RECORD_LOCAL_TAG_COLUMN
    ].eq(HAAR_SYNTHESIS_LEVEL_COUNT_RECORD)
    haar_records = source_records.values[haar_mask]
    haar_record_documents = packed_owner_ids(
        source_records.document_row_offsets
    )[haar_mask]
    haar_record_counts = torch.bincount(
        haar_record_documents,
        minlength=document_count,
    )
    levels = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=source_records.values.device,
    ).index_add(
        0,
        haar_record_documents,
        haar_records[:, geometry_schema.SOURCE_RECORD_PAYLOAD_BEGIN_COLUMN],
    )
    domain_is_well_formed = (
        axis_counts.eq(2)
        & ordinal_counts.eq(1).all(1)
        & summary_records.document_row_offsets.diff().eq(1)
        & summaries[:, geometry_schema.SUMMARY_AXIS_RECORD_COUNT_COLUMN].eq(2)
        & haar_record_counts.eq(1)
        & levels.ge(0)
    )
    if not bool(domain_is_well_formed.all().to("cpu")):
        return None
    return HaarSynthesisGeometry(
        sampled_field=packed_sampled_field_geometry(
            axis_extents,
            summaries[:, geometry_schema.SUMMARY_RUNTIME_SCALAR_COUNT_COLUMN],
        ),
        levels=levels,
    )


def allocate_haar_raster_synthesis_accumulator(
    geometry: HaarSynthesisGeometry,
) -> HaarRasterSynthesisAccumulator:
    """Allocate the one retained raster state from source geometry alone."""

    field = geometry.sampled_field
    channel_capacity = int(field.runtime_scalar_counts.max())
    schedule = packed_haar_analysis_schedule(
        field.domain_extents,
        geometry.levels,
        field.document_offsets.device,
    )
    return HaarRasterSynthesisAccumulator(
        samples=PackedSampledFields(
            values=torch.zeros(
                int(field.document_offsets[-1]),
                channel_capacity,
                dtype=torch.float32,
                device=field.document_offsets.device,
            ),
            geometry=field,
        ),
        schedule=schedule,
        coefficient_values=torch.zeros(
            max(1, schedule.arena_value_count) * 4,
            channel_capacity,
            dtype=torch.float32,
            device=field.document_offsets.device,
        ),
    )


def accumulate_haar_raster_synthesis_span_(
    accumulator: HaarRasterSynthesisAccumulator,
    values: torch.Tensor,
    rows: PackedBasisRowLayout,
) -> None:
    """Fold one source-authored coefficient layout into the raster state."""

    accumulate_packed_haar_coefficients_(
        accumulator.samples,
        accumulator.coefficient_values,
        values,
        rows.addresses,
        rows.document_ids,
        rows.valid_counts,
        accumulator.schedule,
    )


def finalize_haar_raster_synthesis_accumulator(
    accumulator: HaarRasterSynthesisAccumulator,
) -> PackedSampledFields:
    """Unfold the accumulated sparse rows into the source-form raster."""

    synthesize_packed_haar_coefficients_(
        accumulator.samples,
        accumulator.coefficient_values,
        accumulator.schedule,
    )
    return accumulator.samples


# CONSOLIDATION (2026-08-28): root ordering comes from the one header-owned
# declared-schedule order; the deleted fixed-2-D morton module is not a
# permissible source of orderings.


HAAR_SUPPORT_AXIS_COUNT = 2
HAAR_TEMPORAL_AXIS_COUNT = 0
HAAR_MAXIMUM_COMPACT_LEVEL_COUNT = 62


class _HaarBlock(NamedTuple):
    """One constant-stage interval in canonical document row order."""

    row_count: int
    complete_row_origin: int
    refinement_stage: int


class _HaarDeclaration(NamedTuple):
    """One host-authored plane count and its compact row intervals."""

    plane_count: int
    blocks: tuple[_HaarBlock, ...]


class PackedCompactHaarTaskBasisLayout(NamedTuple):
    """Implicit dense Haar planes and their dyadic row-interval lowering."""

    source_shapes: torch.Tensor
    level_counts: torch.Tensor
    axis_refinement_extents: torch.Tensor
    axis_stage_counts: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    maximum_level_count: int
    runtime_scalar_capacity: int
    document_row_offsets: torch.Tensor
    mandatory_row_counts: torch.Tensor
    plane_document_ids: torch.Tensor
    plane_basis_rounds: torch.Tensor
    plane_orientations: torch.Tensor
    plane_heights: torch.Tensor
    plane_widths: torch.Tensor
    plane_complete_row_origins: torch.Tensor
    blocks: PackedCompactCoefficientRowBlocks


class _HaarTemplate(NamedTuple):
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
        match template_cache.find(key, _HaarTemplate):
            case _HaarTemplate() as template:
                templates[key] = template
            case None:
                missing_keys.append(key)
    match tuple(missing_keys):
        case ():
            pass
        case missing:
            missing_declarations = tuple(declarations[key] for key in missing)
            haar_declarations = tuple(
                _declare_haar_document(shape, levels)
                for shape, levels, _scalar_count in missing_declarations
            )
            compiled = _compile_uncached_compact_haar_task_basis_layout(
                tuple(declaration[0] for declaration in missing_declarations),
                tuple(declaration[1] for declaration in missing_declarations),
                tuple(declaration[2] for declaration in missing_declarations),
                haar_declarations,
                target_device,
            )
            plane_counts = tuple(
                declaration.plane_count for declaration in haar_declarations
            )
            block_counts = tuple(
                len(declaration.blocks) for declaration in haar_declarations
            )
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
                template = _HaarTemplate(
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


def _declare_haar_document(
    source_shape: tuple[int, int],
    level_count: int,
) -> _HaarDeclaration:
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
    blocks: list[_HaarBlock] = []
    plane_origin = 0
    for basis_round, orientation, height, width in planes:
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
                for row_begin, row_limit in pairwise(ordered_row_breaks):
                    column_runs: list[tuple[int, int, int]] = []
                    for column_begin, column_limit in pairwise(ordered_breaks):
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
                    blocks.append(
                        _HaarBlock(
                            row_count=chunk_count,
                            complete_row_origin=plane_origin + chunk_origin,
                            refinement_stage=stage,
                        )
                    )
                    chunk_origin += chunk_count
        plane_origin += height * width
    return _HaarDeclaration(len(planes), tuple(blocks))



def _compile_uncached_compact_haar_task_basis_layout(
    source_shapes: tuple[tuple[int, int], ...],
    level_counts: tuple[int, ...],
    runtime_scalar_counts: tuple[int, ...],
    declarations: tuple[_HaarDeclaration, ...],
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
    mandatory_row_counts = shapes.new_tensor(tuple(
        sum(
            block.row_count
            for block in declaration.blocks
            if block.refinement_stage == 0
        )
        for declaration in declarations
    ))

    live = valid_planes.flatten()
    live_documents = plane_documents.flatten()[live]
    live_basis = plane_basis.flatten()[live]
    live_orientations = plane_orientation.flatten()[live]
    live_heights = plane_heights.flatten()[live]
    live_widths = plane_widths.flatten()[live]
    live_origins = plane_origins.flatten()[live]
    block_counts_by_document = tuple(
        len(declaration.blocks) for declaration in declarations
    )
    block_counts = shapes.new_tensor(tuple(
        block.row_count
        for declaration in declarations
        for block in declaration.blocks
    ))
    block_complete_origins = shapes.new_tensor(tuple(
        block.complete_row_origin
        for declaration in declarations
        for block in declaration.blocks
    ))
    block_stages = shapes.new_tensor(tuple(
        block.refinement_stage
        for declaration in declarations
        for block in declaration.blocks
    ))
    document_maximum_stages = tuple(
        max(
            (block.refinement_stage for block in declaration.blocks),
            default=0,
        )
        for declaration in declarations
    )
    document_maximum_refinement_stages = shapes.new_tensor(
        document_maximum_stages
    )
    axis_refinement_extent_values = tuple(
        tuple(
            min(axis_extent, 1 << maximum_stage)
            for axis_extent in source_shape
        )
        for source_shape, maximum_stage in zip(
            source_shapes,
            document_maximum_stages,
            strict=True,
        )
    )
    axis_refinement_extents = shapes.new_tensor(
        axis_refinement_extent_values
    )
    axis_stage_counts = shapes.new_tensor(tuple(
        tuple((axis_extent - 1).bit_length() for axis_extent in extents)
        for extents in axis_refinement_extent_values
    ))
    block_counts_tensor = shapes.new_tensor(block_counts_by_document)
    block_documents = torch.repeat_interleave(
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
        axis_refinement_extents=axis_refinement_extents,
        axis_stage_counts=axis_stage_counts,
        runtime_scalar_counts=scalar_counts,
        maximum_level_count=maximum_level,
        runtime_scalar_capacity=runtime_scalar_capacity,
        document_row_offsets=document_row_offsets,
        mandatory_row_counts=mandatory_row_counts,
        plane_document_ids=live_documents,
        plane_basis_rounds=live_basis,
        plane_orientations=live_orientations,
        plane_heights=live_heights,
        plane_widths=live_widths,
        plane_complete_row_origins=live_origins,
        blocks=blocks,
    )


def _pack_compact_haar_task_basis_layout_templates(
    templates: tuple[_HaarTemplate, ...],
) -> PackedCompactHaarTaskBasisLayout:
    """Pack retained one-document declarations in caller document order."""

    match templates:
        case (
            _HaarTemplate(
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
    plane_document_ids = torch.repeat_interleave(
        plane_counts_tensor,
        output_size=sum(plane_counts),
    )
    block_document_ids = torch.repeat_interleave(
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
    axis_stage_counts = torch.cat(tuple(
        template.layout.axis_stage_counts[
            template.document_position : template.document_position + 1
        ]
        for template in templates
    ))
    axis_refinement_extents = torch.cat(tuple(
        template.layout.axis_refinement_extents[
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
        axis_refinement_extents=axis_refinement_extents,
        axis_stage_counts=axis_stage_counts,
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
) -> torch.Tensor:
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
    return root_span_positions


class _HaarCoordinates(NamedTuple):
    addresses: torch.Tensor
    refinement_stages: torch.Tensor


@triton.jit
def _unrank_haar_coordinates_kernel(
    documents, positions, document_offsets,
    plane_documents, plane_origins, plane_heights, plane_widths, plane_rounds, plane_orientations,
    block_documents, block_origins, block_counts, block_stages,
    addresses, stages, count, plane_count, block_count, BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = row < count
    document = tl.load(documents + row, live, other=0)
    position = tl.load(positions + row, live, other=0)
    global_position = tl.load(document_offsets + document, live, other=0) + position
    low = tl.zeros((BLOCK,), tl.int64)
    high = tl.full((BLOCK,), plane_count, tl.int64)
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), 0) > 0:
        middle = (low + high) // 2
        owner = tl.load(plane_documents + middle, searching, other=0)
        end = tl.load(document_offsets + owner, searching, other=0) + tl.load(plane_origins + middle, searching, other=0) + tl.load(plane_heights + middle, searching, other=0) * tl.load(plane_widths + middle, searching, other=0)
        advance = end <= global_position
        low = tl.where(searching & advance, middle + 1, low)
        high = tl.where(searching & ~advance, middle, high)
        searching = live & (low < high)
    plane = low
    local = position - tl.load(plane_origins + plane, live, other=0)
    width = tl.load(plane_widths + plane, live, other=1)
    tl.store(addresses + row * 4, tl.load(plane_rounds + plane, live, other=0), live)
    tl.store(addresses + row * 4 + 1, local // width, live)
    tl.store(addresses + row * 4 + 2, local % width, live)
    tl.store(addresses + row * 4 + 3, tl.load(plane_orientations + plane, live, other=0), live)
    low = tl.zeros((BLOCK,), tl.int64)
    high = tl.full((BLOCK,), block_count, tl.int64)
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), 0) > 0:
        middle = (low + high) // 2
        owner = tl.load(block_documents + middle, searching, other=0)
        end = tl.load(document_offsets + owner, searching, other=0) + tl.load(block_origins + middle, searching, other=0) + tl.load(block_counts + middle, searching, other=0)
        advance = end <= global_position
        low = tl.where(searching & advance, middle + 1, low)
        high = tl.where(searching & ~advance, middle, high)
        searching = live & (low < high)
    tl.store(stages + row, tl.load(block_stages + low, live, other=0), live)


def _unrank_haar_coordinates(
    layout: PackedCompactHaarTaskBasisLayout,
    documents: torch.Tensor,
    complete_row_positions: torch.Tensor,
) -> _HaarCoordinates:
    """Project only the address and stage needed by closure and ordering."""

    count = documents.shape[0]
    result = _HaarCoordinates(documents.new_empty((count, 4)), torch.empty_like(documents))
    if count:
        _unrank_haar_coordinates_kernel[(triton.cdiv(count, 256),)](
            documents, complete_row_positions, layout.document_row_offsets,
            layout.plane_document_ids, layout.plane_complete_row_origins,
            layout.plane_heights, layout.plane_widths, layout.plane_basis_rounds, layout.plane_orientations,
            layout.blocks.document_ids, layout.blocks.complete_row_origins,
            layout.blocks.row_counts, layout.blocks.refinement_stages,
            *result, count, layout.plane_document_ids.shape[0], layout.blocks.document_ids.shape[0], BLOCK=256,
        )
    return result

class _HaarPath(NamedTuple):
    """Canonical rows and the race rank that first activates each path."""

    documents: torch.Tensor
    complete_positions: torch.Tensor
    activation_ranks: torch.Tensor


class _HaarClosure(NamedTuple):
    paths: _HaarPath
    coordinates: _HaarCoordinates
    root_span_positions: torch.Tensor


def _haar_morton_ranks(
    axis_refinement_extents: torch.Tensor,
    axis_stage_counts: torch.Tensor,
    documents: torch.Tensor,
    addresses: torch.Tensor,
    stages: torch.Tensor,
) -> torch.Tensor:
    """Rank root-relative coordinates in the exact active-axis product."""

    axis_stages = axis_stage_counts.index_select(0, documents)
    occupied_axis_stages = torch.minimum(stages[:, None], axis_stages)
    dyadic_extents = torch.bitwise_left_shift(
        torch.ones_like(occupied_axis_stages), occupied_axis_stages
    )
    extents = torch.minimum(
        axis_refinement_extents.index_select(0, documents),
        dyadic_extents,
    )
    return dyadic_product_morton_ranks(
        torch.bitwise_and(addresses[:, 1:3], dyadic_extents - 1),
        extents,
    )


def _coalesce_haar_paths(
    layout: PackedCompactHaarTaskBasisLayout,
    paths: _HaarPath,
) -> _HaarClosure:
    """Reduce repeated canonical rows to their earliest activation rank."""

    global_positions = (
        layout.document_row_offsets.index_select(0, paths.documents)
        + paths.complete_positions
    )
    # Collapse repeated ancestor identities before decoding addresses or sorting
    # the multi-column causal relation. The exact complete-row foreign key is
    # sufficient for this reduction; wide address products are unnecessary.
    positions, groups = torch.unique(global_positions, sorted=True, return_inverse=True)
    activations = torch.full_like(positions, torch.iinfo(torch.int64).max)
    activations.scatter_reduce_(0, groups, paths.activation_ranks, reduce="amin", include_self=True)
    documents = torch.searchsorted(layout.document_row_offsets[1:], positions, right=True)
    complete_positions = positions - layout.document_row_offsets.index_select(0, documents)
    rows = _unrank_haar_coordinates(layout, documents, complete_positions)
    roots = _haar_row_roots(layout, documents, *rows)
    order = lexicographic_relation_order(torch.stack((
        documents,
        rows.refinement_stages,
        roots,
        _haar_morton_ranks(
            layout.axis_refinement_extents,
            layout.axis_stage_counts,
            documents,
            rows.addresses,
            rows.refinement_stages,
        ),
    ), dim=1))
    return _HaarClosure(
        _HaarPath(*(field.index_select(0, order) for field in (
            documents, complete_positions, activations,
        ))),
        _HaarCoordinates._make(field.index_select(0, order) for field in rows),
        roots.index_select(0, order),
    )


def _mandatory_haar_paths(
    layout: PackedCompactHaarTaskBasisLayout,
    document_race_counts: torch.Tensor,
) -> _HaarPath:
    """Expand only the exact stage-zero row intervals."""

    mandatory_blocks = torch.nonzero(
        layout.blocks.refinement_stages.eq(0)
    ).flatten()
    populations = (
        layout.blocks.row_counts.index_select(0, mandatory_blocks)
        * layout.blocks.repeat_counts.index_select(0, mandatory_blocks)
    )
    offsets = exclusive_prefix_offsets(populations)
    owners = torch.repeat_interleave(populations)
    blocks = mandatory_blocks.index_select(0, owners)
    positions = torch.arange(
        blocks.shape[0], dtype=torch.int64, device=blocks.device
    ) - offsets.index_select(0, owners)
    widths = layout.blocks.row_counts.index_select(0, blocks)
    documents = layout.blocks.document_ids.index_select(0, blocks)
    return _HaarPath(
        documents=documents,
        complete_positions=(
            layout.blocks.complete_row_origins.index_select(0, blocks)
            + torch.div(positions, widths, rounding_mode="floor")
            * layout.blocks.repeat_strides.index_select(0, blocks)
            + torch.remainder(positions, widths)
        ),
        activation_ranks=document_race_counts.index_select(0, documents),
    )


@triton.jit
def _haar_ancestor_paths_kernel(
    owners, offsets, seed_documents, seed_addresses, seed_ranks,
    plane_documents, plane_rounds, plane_orientations, plane_widths, plane_origins,
    documents, positions, ranks, count, plane_count, KEY_STRIDE: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = row < count
    owner = tl.load(owners + row, live, other=0)
    distance = row - tl.load(offsets + owner, live, other=0) + 1
    document = tl.load(seed_documents + owner, live, other=0)
    basis_round = tl.load(seed_addresses + owner * 4, live, other=0) - distance
    orientation = tl.load(seed_addresses + owner * 4 + 3, live, other=0)
    key = document * KEY_STRIDE + basis_round * 4 + orientation
    low = tl.zeros((BLOCK,), tl.int64)
    high = tl.full((BLOCK,), plane_count, tl.int64)
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), 0) > 0:
        middle = (low + high) // 2
        middle_key = tl.load(plane_documents + middle, searching, other=0) * KEY_STRIDE + tl.load(plane_rounds + middle, searching, other=0) * 4 + tl.load(plane_orientations + middle, searching, other=0)
        advance = middle_key < key
        low = tl.where(searching & advance, middle + 1, low)
        high = tl.where(searching & ~advance, middle, high)
        searching = live & (low < high)
    position = tl.load(plane_origins + low, live, other=0)
    position += (tl.load(seed_addresses + owner * 4 + 1, live, other=0) >> distance) * tl.load(plane_widths + low, live, other=0)
    position += tl.load(seed_addresses + owner * 4 + 2, live, other=0) >> distance
    tl.store(documents + row, document, live)
    tl.store(positions + row, position, live)
    tl.store(ranks + row, tl.load(seed_ranks + owner, live, other=0), live)


def _haar_closure(
    layout: PackedCompactHaarTaskBasisLayout,
    prefix: RacePrefix,
) -> _HaarClosure:
    """Expand exact ragged present paths and causally coalesce once."""

    mandatory = _mandatory_haar_paths(
        layout, prefix.document_offsets.diff()
    )
    seeds = _HaarPath(
        documents=torch.cat((prefix.document_ids, mandatory.documents)),
        complete_positions=torch.cat((
            prefix.complete_row_positions,
            mandatory.complete_positions,
        )),
        activation_ranks=torch.cat((
            prefix.race_ranks,
            mandatory.activation_ranks,
        )),
    )
    seed_rows = _unrank_haar_coordinates(layout, seeds.documents, seeds.complete_positions)
    ancestor_counts = seed_rows.refinement_stages
    ancestor_offsets = exclusive_prefix_offsets(ancestor_counts)
    ancestor_owners = packed_owner_ids(ancestor_offsets)
    count = ancestor_owners.shape[0]
    ancestors = _HaarPath._make(torch.empty_like(ancestor_owners) for _ in range(3))
    if count:
        _haar_ancestor_paths_kernel[(triton.cdiv(count, 256),)](
            ancestor_owners, ancestor_offsets, seeds.documents, seed_rows.addresses, seeds.activation_ranks,
            layout.plane_document_ids, layout.plane_basis_rounds, layout.plane_orientations,
            layout.plane_widths, layout.plane_complete_row_origins, *ancestors,
            count, layout.plane_document_ids.shape[0],
            KEY_STRIDE=4 * (HAAR_MAXIMUM_COMPACT_LEVEL_COUNT + 1), BLOCK=256,
        )
    closed = _coalesce_haar_paths(
        layout,
        _HaarPath._make(torch.cat(parts) for parts in zip(seeds, ancestors, strict=True)),
    )
    return closed


def select_compact_haar_task_basis_layout(
    layout: PackedCompactHaarTaskBasisLayout,
    prefix: RacePrefix,
    coefficient_row_budgets: torch.Tensor,
) -> TaskBasisLayoutSelection:
    """Budget one exact ragged actual-present Haar ancestor closure."""

    closed = _haar_closure(layout, prefix)
    paths, coordinates, roots = closed
    retained = select_activation_rank_node_budget(
        prefix.document_offsets,
        prefix.race_ranks.shape[0],
        paths.documents,
        paths.activation_ranks,
        torch.ones_like(paths.activation_ranks),
        coordinates.refinement_stages.eq(0),
        coefficient_row_budgets,
    )
    positions = torch.nonzero(retained).flatten()
    documents = paths.documents.index_select(0, positions)
    complete_positions = paths.complete_positions.index_select(0, positions)
    storage_positions = layout.document_row_offsets.index_select(0, documents) + complete_positions
    return TaskBasisLayoutSelection(
        rows=PackedBasisRowLayout(
            addresses=coordinates.addresses.index_select(0, positions),
            root_span_positions=roots.index_select(0, positions),
            refinement_stages=coordinates.refinement_stages.index_select(0, positions),
            refinement_node_positions=torch.arange(positions.shape[0], dtype=torch.int64, device=positions.device),
            complete_row_positions=complete_positions,
            valid_counts=layout.runtime_scalar_counts.index_select(0, documents),
            document_ids=documents,
            document_offsets=exclusive_prefix_offsets(torch.bincount(documents, minlength=layout.source_shapes.shape[0])),
            document_maximum_refinement_stages=layout.blocks.document_maximum_refinement_stages,
        ),
        complete_row_storage_positions=storage_positions,
    )


def _haar_coefficient_domain(
    layout: PackedCompactHaarTaskBasisLayout,
    descriptor_width: int,
) -> DeclaredCoefficientDomain:
    """Declare roots, axes, refinement and synthesis without coefficient expansion."""

    device = layout.source_shapes.device
    document_count = layout.source_shapes.shape[0]
    axis_stage_counts = layout.axis_stage_counts
    declared_refinement_extents = layout.axis_refinement_extents
    stage_counts = layout.blocks.document_maximum_refinement_stages
    axis_ordinals = torch.arange(
        HAAR_SUPPORT_AXIS_COUNT,
        dtype=torch.int64,
        device=device,
    ).repeat(document_count)
    axis_geometry = stacked_axis_records((
        axis_ordinals,
        layout.source_shapes.reshape(-1),
        declared_refinement_extents.reshape(-1),
        torch.zeros_like(axis_ordinals),
        torch.ones_like(axis_ordinals),
        torch.ones_like(axis_ordinals),
        torch.ones_like(axis_ordinals),
        torch.zeros_like(axis_ordinals),
        axis_stage_counts.reshape(-1),
    ))
    axis_geometry_offsets = torch.arange(
        0,
        document_count * HAAR_SUPPORT_AXIS_COUNT + 1,
        HAAR_SUPPORT_AXIS_COUNT,
        dtype=torch.int64,
        device=device,
    )

    schedules = tuple(
        dyadic_product_schedule(
            declared_refinement_extents[document],
            HAAR_TEMPORAL_AXIS_COUNT,
        )
        for document in range(document_count)
    )
    geometry = packed_task_basis_geometry_layout(
        temporal_axis_counts=torch.full(
            (document_count,),
            HAAR_TEMPORAL_AXIS_COUNT,
            dtype=torch.int64,
            device=device,
        ),
        axis_geometry=PackedGeometryPayloadRows(
            axis_geometry,
            axis_geometry_offsets,
        ),
        schedules=schedules,
        refinement_stage_counts=stage_counts,
        source_geometry=PackedGeometryPayloadRows(
            torch.stack(
                (
                    torch.full_like(
                        layout.level_counts,
                        HAAR_SYNTHESIS_LEVEL_COUNT_RECORD,
                    ),
                    layout.level_counts,
                ),
                dim=1,
            ),
            torch.arange(
                document_count + 1,
                dtype=torch.int64,
                device=device,
            ),
        ),
        descriptor_width=descriptor_width,
    )

    root_blocks = layout.blocks.refinement_stages.eq(0)
    root_block_documents = layout.blocks.document_ids[root_blocks]
    root_block_row_counts = (
        layout.blocks.row_counts[root_blocks]
        * layout.blocks.repeat_counts[root_blocks]
    )
    document_root_counts = torch.zeros(
        document_count,
        dtype=torch.int64,
        device=device,
    ).index_add(
        0,
        root_block_documents,
        root_block_row_counts,
    )
    root_document_offsets = exclusive_prefix_offsets(document_root_counts)
    root_document_ids = torch.repeat_interleave(
        document_root_counts
    )
    root_positions = torch.arange(
        root_document_ids.shape[0],
        dtype=torch.int64,
        device=device,
    )
    roots = PackedCausalRootSpans(
        temporal_precedence_key_values=torch.empty(
            0,
            dtype=torch.int64,
            device=device,
        ),
        temporal_precedence_key_offsets=torch.zeros(
            root_document_ids.shape[0] + 1,
            dtype=torch.int64,
            device=device,
        ),
        source_root_ordinals=(
            root_positions
            - root_document_offsets.index_select(0, root_document_ids)
        ),
        document_ids=root_document_ids,
        document_offsets=root_document_offsets,
    )
    return DeclaredCoefficientDomain(roots, geometry)


def _lower_requested_haar_rows(
    layout: PackedCompactHaarTaskBasisLayout,
    descriptor_width: int,
    source_row_positions: torch.Tensor,
) -> CompleteTaskBasisDocumentLayout:
    """Lower only the explicitly requested, document-grouped source identities."""

    device = layout.source_shapes.device
    document_count = layout.source_shapes.shape[0]
    documents = torch.searchsorted(
        layout.document_row_offsets[1:], source_row_positions, right=True,
    )
    complete_row_positions = source_row_positions - layout.document_row_offsets.index_select(0, documents)
    addresses, stages = _unrank_haar_coordinates(
        layout,
        documents,
        complete_row_positions,
    )
    root_span_positions = _haar_row_roots(layout, documents, addresses, stages)
    axis_stage_counts = layout.axis_stage_counts
    occupied_axis_stages = torch.minimum(
        stages[:, None],
        axis_stage_counts.index_select(0, documents),
    )
    refinement_extents = torch.bitwise_left_shift(
        torch.ones_like(occupied_axis_stages),
        occupied_axis_stages,
    )
    refinement_coordinates = torch.bitwise_and(
        addresses[:, 1:3],
        refinement_extents - 1,
    )
    del complete_row_positions, occupied_axis_stages, refinement_extents

    explicit = ExplicitCoefficientDocumentLayout(
        addresses=addresses,
        refinement_coordinate_values=refinement_coordinates.reshape(-1),
        refinement_coordinate_offsets=torch.arange(
            0,
            refinement_coordinates.numel() + 1,
            HAAR_SUPPORT_AXIS_COUNT,
            dtype=torch.int64,
            device=device,
        ),
        root_span_positions=root_span_positions,
        refinement_stages=stages,
        document_offsets=exclusive_prefix_offsets(
            torch.bincount(documents, minlength=document_count),
        ),
        runtime_scalar_counts=layout.runtime_scalar_counts,
        address_column_counts=torch.full(
            (document_count,),
            addresses.shape[1],
            dtype=torch.int64,
            device=device,
        ),
    )
    prepared = lower_declared_document_layout(
        explicit,
        *_haar_coefficient_domain(layout, descriptor_width),
    )
    return complete_task_basis_document_layout(
        prepared,
        stages.eq(0).index_select(
            0,
            prepared.serialized_input_row_positions,
        ),
    )


__all__ = [
    "HAAR_SYNTHESIS_LEVEL_COUNT_RECORD",
    "HaarPopulationClassLaw",
    "HaarRasterSynthesisAccumulator",
    "HaarSynthesisGeometry",
    "HaarTaskBasisConfig",
    "HaarTaskBasisSourcePlan",
    "HaarTaskBasisValueRequest",
    "PackedCompactHaarTaskBasisLayout",
    "accumulate_haar_raster_synthesis_span_",
    "allocate_haar_raster_synthesis_accumulator",
    "compile_compact_haar_task_basis_layout",
    "finalize_haar_raster_synthesis_accumulator",
    "haar_coefficient_row_boundary",
    "haar_synthesis_geometry",
    "haar_task_basis_config_from_mapping",
    "select_compact_haar_task_basis_layout",
]
