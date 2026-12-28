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
    PackedCompactCoefficientRowBlocks,
    RacePrefix,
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
HAAR_SUPPORT_AXIS_COUNT = 2
HAAR_TEMPORAL_AXIS_COUNT = 0
HAAR_MAXIMUM_COMPACT_LEVEL_COUNT = 62
_HAAR_PLANE_KEY_STRIDE = 4 * (HAAR_MAXIMUM_COMPACT_LEVEL_COUNT + 1)

HaarPopulationClassLaw = Literal["approximation_detail_v1", "orientation_v1"]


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


class HaarSynthesisGeometry(NamedTuple):
    """Decoded-header operands, including each document's Haar level count."""

    sampled_field: PackedSampledFieldGeometry
    levels: torch.Tensor


class HaarRasterSynthesisAccumulator(NamedTuple):
    """Mergeable sparse coefficient state for one packed inverse pyramid."""

    samples: PackedSampledFields
    schedule: PackedHaarAnalysisSchedule
    coefficient_values: torch.Tensor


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


class _HaarCoordinates(NamedTuple):
    addresses: torch.Tensor
    refinement_stages: torch.Tensor


class _HaarPath(NamedTuple):
    """Canonical rows and the race rank that first activates each path."""

    documents: torch.Tensor
    complete_positions: torch.Tensor
    activation_ranks: torch.Tensor


class _HaarClosure(NamedTuple):
    paths: _HaarPath
    coordinates: _HaarCoordinates
    root_span_positions: torch.Tensor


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
            statistical_class_ids = rows.addresses[:, 3].to(torch.int64).contiguous()
    row_shapes = source_shapes.to(dtype=torch.float64, device=rows.addresses.device).index_select(0, rows.document_ids)
    detail_exponents = torch.where(basis_rounds.gt(1), 1 - basis_rounds, torch.zeros_like(basis_rounds))
    return PackedCoefficientRowBoundary(
        statistical_coordinates=PackedCoefficientRowStatisticalCoordinates(
            statistical_class_ids=statistical_class_ids,
            resolution_band_ids=basis_rounds,
        ),
        scale_covariant_factors=(
            torch.sqrt(row_shapes[:, 0] * row_shapes[:, 1]) * torch.exp2(detail_exponents.to(torch.float64))
        ),
    )


def haar_task_basis_config_from_mapping(values: Mapping[str, object]) -> HaarTaskBasisConfig:
    match values:
        case {
            "support_rms_law": "document_coefficient_row_l2_rms_v1" as support_rms_law,
            "population_class_law": ("approximation_detail_v1" | "orientation_v1") as population_class_law,
            **remaining,
        } if not remaining:
            return HaarTaskBasisConfig(support_rms_law, population_class_law)
        case unsupported:
            raise TypeError(f"unsupported Haar task-basis configuration {unsupported!r}")


def haar_synthesis_geometry(geometry: PackedIntegerDescriptorRows) -> HaarSynthesisGeometry | None:
    """Decode the complete Haar synthesis functional from metadata alone."""

    summaries = geometry_schema.summary_rows(geometry)
    document_count = summaries.shape[0]
    axis_records = geometry_schema.select_records(geometry, geometry_schema.BASIS_GEOMETRY_AXIS_RECORD)
    axis_rows = axis_records.values[:, geometry_schema.AXIS_LOCAL_ORDINAL_COLUMN : geometry_schema.AXIS_RECORD_USED_COLUMN_COUNT]
    axis_documents = packed_owner_ids(axis_records.document_row_offsets)
    axis_ordinals = axis_rows[:, geometry_schema.AXIS_VALUE_LOCAL_ORDINAL]
    admitted = axis_ordinals.ge(0) & axis_ordinals.lt(2)
    axis_positions = axis_documents[admitted] * 2 + axis_ordinals[admitted]
    axis_extents = axis_rows.new_zeros(document_count * 2).index_add(
        0, axis_positions, axis_rows[admitted, geometry_schema.AXIS_VALUE_EXTENT],
    ).view(document_count, 2)
    ordinal_counts = torch.zeros(document_count * 2, dtype=torch.int64, device=axis_rows.device).index_add(
        0, axis_positions, torch.ones_like(axis_positions),
    ).view(document_count, 2)
    summary_records = geometry_schema.select_records(geometry, geometry_schema.BASIS_GEOMETRY_SUMMARY_RECORD)
    source_records = geometry_schema.select_records(geometry, geometry_schema.BASIS_GEOMETRY_SOURCE_RECORD)
    haar_mask = source_records.values[:, geometry_schema.SOURCE_RECORD_LOCAL_TAG_COLUMN].eq(HAAR_SYNTHESIS_LEVEL_COUNT_RECORD)
    haar_docs = packed_owner_ids(source_records.document_row_offsets)[haar_mask]
    levels = torch.zeros(document_count, dtype=torch.int64, device=source_records.values.device).index_add(
        0, haar_docs, source_records.values[haar_mask, geometry_schema.SOURCE_RECORD_PAYLOAD_BEGIN_COLUMN],
    )
    well_formed = (
        axis_records.document_row_offsets.diff().eq(2)
        & ordinal_counts.eq(1).all(1)
        & summary_records.document_row_offsets.diff().eq(1)
        & summaries[:, geometry_schema.SUMMARY_AXIS_RECORD_COUNT_COLUMN].eq(2)
        & torch.bincount(haar_docs, minlength=document_count).eq(1)
        & levels.ge(0)
    )
    if not bool(well_formed.all().to("cpu")):
        return None
    return HaarSynthesisGeometry(
        sampled_field=packed_sampled_field_geometry(
            axis_extents, summaries[:, geometry_schema.SUMMARY_RUNTIME_SCALAR_COUNT_COLUMN],
        ),
        levels=levels,
    )


def allocate_haar_raster_synthesis_accumulator(geometry: HaarSynthesisGeometry) -> HaarRasterSynthesisAccumulator:
    """Allocate the one retained raster state from source geometry alone."""

    field = geometry.sampled_field
    channel_capacity = int(field.runtime_scalar_counts.max())
    dev = field.document_offsets.device
    schedule = packed_haar_analysis_schedule(field.domain_extents, geometry.levels, dev)
    return HaarRasterSynthesisAccumulator(
        samples=PackedSampledFields(
            torch.zeros(int(field.document_offsets[-1]), channel_capacity, dtype=torch.float32, device=dev),
            field,
        ),
        schedule=schedule,
        coefficient_values=torch.zeros(max(1, schedule.arena_value_count) * 4, channel_capacity, dtype=torch.float32, device=dev),
    )


def accumulate_haar_raster_synthesis_span_(
    accumulator: HaarRasterSynthesisAccumulator,
    values: torch.Tensor,
    rows: PackedBasisRowLayout,
) -> None:
    """Fold one source-authored coefficient layout into the raster state."""

    accumulate_packed_haar_coefficients_(
        accumulator.samples, accumulator.coefficient_values, values,
        rows.addresses, rows.document_ids, rows.valid_counts, accumulator.schedule,
    )


def finalize_haar_raster_synthesis_accumulator(accumulator: HaarRasterSynthesisAccumulator) -> PackedSampledFields:
    """Unfold the accumulated sparse rows into the source-form raster."""

    synthesize_packed_haar_coefficients_(accumulator.samples, accumulator.coefficient_values, accumulator.schedule)
    return accumulator.samples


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
        case int() as shared:
            counts = torch.full((source_shapes.shape[0],), shared, dtype=torch.int64, device=device)
        case torch.Tensor() as declared if declared.dtype == torch.int64 and declared.shape == (source_shapes.shape[0],):
            counts = declared.to(device=device)
        case unsupported:
            raise TypeError(f"Haar levels must be one int64 value per source document, got {unsupported!r}")
    if bool(counts.lt(0).any().to(device="cpu")):
        raise ValueError("Haar level counts must be nonnegative")
    return counts


def _haar_detail_shapes(source_shape: tuple[int, int], level_count: int):
    """Return coarse-to-fine detail shapes and the approximation shape."""

    details = []
    height, width = source_shape
    for _ in range(level_count):
        low_h, low_w, high_h, high_w = (height + 1) // 2, (width + 1) // 2, height // 2, width // 2
        details.append(((low_h, high_w), (high_h, low_w), (high_h, high_w)))
        height, width = low_h, low_w
    details.reverse()
    return tuple(details), (height, width)


def _haar_runtime_scalar_counts(
    runtime_scalar_count: int | torch.Tensor,
    document_count: int,
    device: torch.device | str,
) -> torch.Tensor:
    match runtime_scalar_count:
        case int() as scalar_count if scalar_count > 0:
            counts = torch.full((document_count,), scalar_count, dtype=torch.int64, device=device)
        case torch.Tensor() as declared:
            counts = declared.to(dtype=torch.int64, device=device).reshape(-1)
        case unsupported:
            raise TypeError(f"unsupported Haar runtime scalar declaration {unsupported!r}")
    if counts.shape != (document_count,) or bool(counts.le(0).any()):
        raise ValueError("Haar runtime scalar counts must be one positive value per document")
    return counts


def _append_run(runs: list[tuple[int, int, int]], origin: int, count: int, stage: int) -> None:
    if runs and runs[-1][2] == stage and runs[-1][0] + runs[-1][1] == origin:
        runs[-1] = (runs[-1][0], runs[-1][1] + count, stage)
    else:
        runs.append((origin, count, stage))


def _declare_haar_document(source_shape: tuple[int, int], level_count: int) -> _HaarDeclaration:
    """Partition implicit planes into dyadic constant-effective-stage runs."""

    detail_shapes, root_shape = _haar_detail_shapes(source_shape, level_count)
    planes = [(0, 0, *root_shape)]
    planes.extend(
        (basis_round, orientation, h, w)
        for basis_round, orientation_shapes in enumerate(detail_shapes, start=1)
        for orientation, (h, w) in enumerate(orientation_shapes, start=1)
        if h > 0 and w > 0
    )
    blocks: list[_HaarBlock] = []
    plane_origin = 0
    for basis_round, orientation, height, width in planes:
        if basis_round == 0:
            stage_runs: tuple[tuple[int, int, int], ...] = ((0, height * width, 0),)
        else:
            row_breaks, col_breaks = {0, height}, {0, width}
            for dist in range(1, basis_round):
                ah, aw = detail_shapes[basis_round - dist - 1][orientation - 1]
                row_breaks.add(min(height, ah << dist))
                col_breaks.add(min(width, aw << dist))
            ordered_col_breaks = tuple(sorted(col_breaks))
            coalesced: list[tuple[int, int, int]] = []
            for row_begin, row_limit in pairwise(sorted(row_breaks)):
                col_runs: list[tuple[int, int, int]] = []
                for col_begin, col_limit in pairwise(ordered_col_breaks):
                    stage = 0
                    for dist in range(1, basis_round):
                        ah, aw = detail_shapes[basis_round - dist - 1][orientation - 1]
                        if ah == 0 or aw == 0 or (row_begin >> dist) >= ah or (col_begin >> dist) >= aw:
                            break
                        stage = dist
                    _append_run(col_runs, col_begin, col_limit - col_begin, stage)
                match col_runs:
                    case [(0, col_count, stage)] if col_count == width:
                        _append_run(coalesced, row_begin * width, (row_limit - row_begin) * width, stage)
                    case _:
                        for row in range(row_begin, row_limit):
                            for origin, count, stage in col_runs:
                                _append_run(coalesced, row * width + origin, count, stage)
            stage_runs = tuple(coalesced)
        for run_origin, run_count, stage in stage_runs:
            chunk_origin = run_origin
            for bit in range(run_count.bit_length() - 1, -1, -1):
                chunk_count = 1 << bit
                if run_count & chunk_count:
                    blocks.append(_HaarBlock(chunk_count, plane_origin + chunk_origin, stage))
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
    scalar_counts = torch.tensor(runtime_scalar_counts, dtype=torch.int64, device=device)
    maximum_level = max(level_counts)
    basis_rounds = torch.cat((
        levels.new_zeros(1),
        torch.arange(1, maximum_level + 1, dtype=torch.int64, device=device).repeat_interleave(3),
    ))
    orientations = torch.cat((
        levels.new_zeros(1),
        torch.arange(1, 4, dtype=torch.int64, device=device).repeat(maximum_level),
    ))
    document_count = shapes.shape[0]
    plane_basis = basis_rounds[None].expand(document_count, basis_rounds.shape[0])
    plane_orientation = orientations[None].expand_as(plane_basis)
    plane_documents = torch.arange(document_count, dtype=torch.int64, device=device)[:, None].expand_as(plane_basis)

    root_divisors = torch.bitwise_left_shift(torch.ones_like(levels), levels)
    root_heights = torch.div(shapes[:, 0] + root_divisors - 1, root_divisors, rounding_mode="floor")
    root_widths = torch.div(shapes[:, 1] + root_divisors - 1, root_divisors, rounding_mode="floor")
    detail_shift = (levels[:, None] - plane_basis).clamp_min(0)
    detail_divisors = torch.bitwise_left_shift(torch.ones_like(detail_shift), detail_shift)
    in_h = torch.div(shapes[:, 0, None] + detail_divisors - 1, detail_divisors, rounding_mode="floor")
    in_w = torch.div(shapes[:, 1, None] + detail_divisors - 1, detail_divisors, rounding_mode="floor")
    plane_heights = torch.where(
        plane_basis.eq(0), root_heights[:, None],
        torch.where(plane_orientation.eq(1), (in_h + 1) // 2, in_h // 2),
    )
    plane_widths = torch.where(
        plane_basis.eq(0), root_widths[:, None],
        torch.where(plane_orientation.eq(2), (in_w + 1) // 2, in_w // 2),
    )
    valid_planes = plane_basis.le(levels[:, None]) & plane_heights.gt(0) & plane_widths.gt(0)
    plane_row_counts = torch.where(valid_planes, plane_heights * plane_widths, torch.zeros_like(plane_heights))
    plane_origins = plane_row_counts.cumsum(1) - plane_row_counts
    document_row_counts = plane_row_counts.sum(1)
    live = valid_planes.flatten()

    all_blocks = [(b.row_count, b.complete_row_origin, b.refinement_stage) for d in declarations for b in d.blocks]
    block_counts, block_complete_origins, block_stages = (shapes.new_tensor(col) for col in zip(*all_blocks, strict=True))
    block_counts_by_doc = tuple(len(d.blocks) for d in declarations)
    block_counts_tensor = shapes.new_tensor(block_counts_by_doc)
    max_stages = tuple(max((b.refinement_stage for b in d.blocks), default=0) for d in declarations)
    refinement_extent_values = tuple(
        tuple(min(extent, 1 << stage) for extent in shape)
        for shape, stage in zip(source_shapes, max_stages, strict=True)
    )
    blocks = PackedCompactCoefficientRowBlocks(
        document_offsets=exclusive_prefix_offsets(block_counts_tensor),
        document_row_counts=document_row_counts,
        document_ids=torch.repeat_interleave(block_counts_tensor, output_size=len(all_blocks)),
        row_counts=block_counts,
        complete_row_origins=block_complete_origins,
        refinement_stages=block_stages,
        document_maximum_refinement_stages=shapes.new_tensor(max_stages),
        repeat_counts=torch.ones_like(block_counts),
        repeat_strides=block_counts,
    )
    return PackedCompactHaarTaskBasisLayout(
        source_shapes=shapes,
        level_counts=levels,
        axis_refinement_extents=shapes.new_tensor(refinement_extent_values),
        axis_stage_counts=shapes.new_tensor(tuple(tuple((e - 1).bit_length() for e in ext) for ext in refinement_extent_values)),
        runtime_scalar_counts=scalar_counts,
        maximum_level_count=maximum_level,
        runtime_scalar_capacity=max(runtime_scalar_counts),
        document_row_offsets=exclusive_prefix_offsets(document_row_counts),
        mandatory_row_counts=shapes.new_tensor(tuple(sum(b.row_count for b in d.blocks if b.refinement_stage == 0) for d in declarations)),
        plane_document_ids=plane_documents.flatten()[live],
        plane_basis_rounds=plane_basis.flatten()[live],
        plane_orientations=plane_orientation.flatten()[live],
        plane_heights=plane_heights.flatten()[live],
        plane_widths=plane_widths.flatten()[live],
        plane_complete_row_origins=plane_origins.flatten()[live],
        blocks=blocks,
    )


def _cat_doc(templates: tuple[_HaarTemplate, ...], attr: str, *, block: bool = False) -> torch.Tensor:
    return torch.cat(tuple(
        getattr(t.layout.blocks if block else t.layout, attr)[t.document_position : t.document_position + 1]
        for t in templates
    ))


def _cat_span(templates: tuple[_HaarTemplate, ...], attr: str, *, block: bool = False) -> torch.Tensor:
    if block:
        return torch.cat(tuple(getattr(t.layout.blocks, attr)[t.block_begin : t.block_limit] for t in templates))
    return torch.cat(tuple(getattr(t.layout, attr)[t.plane_begin : t.plane_limit] for t in templates))


def _pack_compact_haar_task_basis_layout_templates(
    templates: tuple[_HaarTemplate, ...],
) -> PackedCompactHaarTaskBasisLayout:
    """Pack retained one-document declarations in caller document order."""

    match templates:
        case (_HaarTemplate(layout=layout, document_position=0, plane_begin=0, block_begin=0),) if layout.source_shapes.shape[0] == 1:
            return layout
        case ():
            raise ValueError("at least one compact Haar layout is required")
    first = templates[0].layout
    plane_counts = tuple(t.plane_limit - t.plane_begin for t in templates)
    block_counts = tuple(t.block_limit - t.block_begin for t in templates)
    plane_counts_t = first.source_shapes.new_tensor(plane_counts)
    block_counts_t = first.source_shapes.new_tensor(block_counts)
    document_row_counts = _cat_doc(templates, "document_row_counts", block=True)
    block_row_counts = _cat_span(templates, "row_counts", block=True)
    blocks = first.blocks._replace(
        document_offsets=exclusive_prefix_offsets(block_counts_t),
        document_row_counts=document_row_counts,
        document_ids=torch.repeat_interleave(block_counts_t, output_size=sum(block_counts)),
        row_counts=block_row_counts,
        complete_row_origins=_cat_span(templates, "complete_row_origins", block=True),
        refinement_stages=_cat_span(templates, "refinement_stages", block=True),
        document_maximum_refinement_stages=_cat_doc(templates, "document_maximum_refinement_stages", block=True),
        repeat_counts=torch.ones_like(block_row_counts),
        repeat_strides=block_row_counts,
    )
    return first._replace(
        source_shapes=_cat_doc(templates, "source_shapes"),
        level_counts=_cat_doc(templates, "level_counts"),
        axis_refinement_extents=_cat_doc(templates, "axis_refinement_extents"),
        axis_stage_counts=_cat_doc(templates, "axis_stage_counts"),
        runtime_scalar_counts=_cat_doc(templates, "runtime_scalar_counts"),
        maximum_level_count=max(t.level_count for t in templates),
        runtime_scalar_capacity=max(t.runtime_scalar_count for t in templates),
        document_row_offsets=exclusive_prefix_offsets(document_row_counts),
        mandatory_row_counts=_cat_doc(templates, "mandatory_row_counts"),
        plane_document_ids=torch.repeat_interleave(plane_counts_t, output_size=sum(plane_counts)),
        plane_basis_rounds=_cat_span(templates, "plane_basis_rounds"),
        plane_orientations=_cat_span(templates, "plane_orientations"),
        plane_heights=_cat_span(templates, "plane_heights"),
        plane_widths=_cat_span(templates, "plane_widths"),
        plane_complete_row_origins=_cat_span(templates, "plane_complete_row_origins"),
        blocks=blocks,
    )


def compile_compact_haar_task_basis_layout(
    source_shapes: torch.Tensor,
    level_counts: int | torch.Tensor,
    runtime_scalar_count: int | torch.Tensor,
    device: torch.device | str,
    template_cache: TaskBasisDocumentLayoutTemplateCache,
) -> PackedCompactHaarTaskBasisLayout:
    """Pack cached value-free Haar plane and block declarations."""

    target_device = torch.device(device)
    shapes = torch.as_tensor(source_shapes, dtype=torch.int64, device="cpu")
    levels = _haar_document_level_counts(shapes, level_counts, "cpu")
    scalar_counts = _haar_runtime_scalar_counts(runtime_scalar_count, shapes.shape[0], "cpu")
    if bool(levels.gt(HAAR_MAXIMUM_COMPACT_LEVEL_COUNT).any()):
        raise ValueError("compact Haar depth must fit exact int64 dyadic extents")
    ordered_keys = []
    declarations: dict[TaskBasisDocumentLayoutTemplateKey, tuple[tuple[int, int], int, int]] = {}
    for (height, width), level, scalars in zip(shapes.tolist(), levels.tolist(), scalar_counts.tolist(), strict=True):
        key = TaskBasisDocumentLayoutTemplateKey(
            geometry=(HAAR_SUPPORT_AXIS_COUNT, int(height), int(width)),
            refinement=(HAAR_SYNTHESIS_LEVEL_COUNT_RECORD, int(level)),
            boundary=(HAAR_TEMPORAL_AXIS_COUNT, int(scalars)),
            device=target_device,
        )
        ordered_keys.append(key)
        declarations.setdefault(key, ((int(height), int(width)), int(level), int(scalars)))

    templates = {}
    missing_keys = []
    for key in declarations:
        cached = template_cache.find(key, _HaarTemplate)
        if cached is not None:
            templates[key] = cached
        else:
            missing_keys.append(key)
    if missing_keys:
        missing_decls = tuple(declarations[key] for key in missing_keys)
        haar_decls = tuple(_declare_haar_document(shape, level) for shape, level, _ in missing_decls)
        compiled = _compile_uncached_compact_haar_task_basis_layout(
            tuple(d[0] for d in missing_decls),
            tuple(d[1] for d in missing_decls),
            tuple(d[2] for d in missing_decls),
            haar_decls,
            target_device,
        )
        plane_counts = tuple(d.plane_count for d in haar_decls)
        block_counts = tuple(len(d.blocks) for d in haar_decls)
        for pos, (key, (_shape, level, scalars), p_begin, p_count, b_begin, b_count) in enumerate(zip(
            missing_keys, missing_decls, leading_bases(plane_counts), plane_counts,
            leading_bases(block_counts), block_counts, strict=True,
        )):
            templates[key] = template_cache.retain(
                key, _HaarTemplate(compiled, pos, p_begin, p_begin + p_count, b_begin, b_begin + b_count, level, scalars),
            )
    return _pack_compact_haar_task_basis_layout_templates(tuple(templates[key] for key in ordered_keys))


def _haar_row_roots(
    layout: PackedCompactHaarTaskBasisLayout,
    documents: torch.Tensor,
    addresses: torch.Tensor,
    stages: torch.Tensor,
) -> torch.Tensor:
    """Resolve canonical root rows and their dense root-span ordinals."""

    plane_keys = (
        layout.plane_document_ids * _HAAR_PLANE_KEY_STRIDE
        + layout.plane_basis_rounds * 4
        + layout.plane_orientations
    )
    root_planes = torch.searchsorted(
        plane_keys,
        documents * _HAAR_PLANE_KEY_STRIDE + (addresses[:, 0] - stages) * 4 + addresses[:, 3],
    )
    root_complete = (
        layout.plane_complete_row_origins.index_select(0, root_planes)
        + torch.bitwise_right_shift(addresses[:, 1], stages) * layout.plane_widths.index_select(0, root_planes)
        + torch.bitwise_right_shift(addresses[:, 2], stages)
    )
    live = layout.blocks.refinement_stages.eq(0)
    block_docs = layout.blocks.document_ids[live]
    block_origins = layout.blocks.complete_row_origins[live]
    block_counts = layout.blocks.row_counts[live]
    block_pos = torch.searchsorted(
        layout.document_row_offsets.index_select(0, block_docs) + block_origins + block_counts,
        layout.document_row_offsets.index_select(0, documents) + root_complete,
        right=True,
    )
    return (
        exclusive_prefix_offsets(block_counts).index_select(0, block_pos)
        + root_complete - block_origins.index_select(0, block_pos)
    )


@triton.jit
def _find_haar_owner(document_offsets, owner_docs, origins, sizes_a, sizes_b, global_position, count, live, IS_PLANE: tl.constexpr, BLOCK: tl.constexpr):
    low = tl.zeros((BLOCK,), tl.int64)
    high = tl.full((BLOCK,), count, tl.int64)
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), 0) > 0:
        middle = (low + high) // 2
        owner = tl.load(owner_docs + middle, searching, other=0)
        size = tl.load(sizes_a + middle, searching, other=0)
        if IS_PLANE:
            size = size * tl.load(sizes_b + middle, searching, other=0)
        end = tl.load(document_offsets + owner, searching, other=0) + tl.load(origins + middle, searching, other=0) + size
        advance = end <= global_position
        low = tl.where(searching & advance, middle + 1, low)
        high = tl.where(searching & ~advance, middle, high)
        searching = live & (low < high)
    return low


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
    plane = _find_haar_owner(document_offsets, plane_documents, plane_origins, plane_heights, plane_widths, global_position, plane_count, live, True, BLOCK)
    local = position - tl.load(plane_origins + plane, live, other=0)
    width = tl.load(plane_widths + plane, live, other=1)
    tl.store(addresses + row * 4, tl.load(plane_rounds + plane, live, other=0), live)
    tl.store(addresses + row * 4 + 1, local // width, live)
    tl.store(addresses + row * 4 + 2, local % width, live)
    tl.store(addresses + row * 4 + 3, tl.load(plane_orientations + plane, live, other=0), live)
    block = _find_haar_owner(document_offsets, block_documents, block_origins, block_counts, block_counts, global_position, block_count, live, False, BLOCK)
    tl.store(stages + row, tl.load(block_stages + block, live, other=0), live)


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


def _haar_refinement_coordinates(
    axis_stage_counts: torch.Tensor,
    documents: torch.Tensor,
    addresses: torch.Tensor,
    stages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    occupied = torch.minimum(stages[:, None], axis_stage_counts.index_select(0, documents))
    dyadic = torch.bitwise_left_shift(torch.ones_like(occupied), occupied)
    return torch.bitwise_and(addresses[:, 1:3], dyadic - 1), dyadic


def _coalesce_haar_paths(layout: PackedCompactHaarTaskBasisLayout, paths: _HaarPath) -> _HaarClosure:
    """Reduce repeated canonical rows to their earliest activation rank."""

    global_positions = layout.document_row_offsets.index_select(0, paths.documents) + paths.complete_positions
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
    coords, dyadic = _haar_refinement_coordinates(layout.axis_stage_counts, documents, *rows)
    morton = dyadic_product_morton_ranks(coords, torch.minimum(layout.axis_refinement_extents.index_select(0, documents), dyadic))
    order = lexicographic_relation_order(torch.stack((documents, rows.refinement_stages, roots, morton), dim=1))
    return _HaarClosure(
        _HaarPath(*(f.index_select(0, order) for f in (documents, complete_positions, activations))),
        _HaarCoordinates._make(f.index_select(0, order) for f in rows),
        roots.index_select(0, order),
    )


def _mandatory_haar_paths(layout: PackedCompactHaarTaskBasisLayout, document_race_counts: torch.Tensor) -> _HaarPath:
    """Expand only the exact stage-zero row intervals."""

    mandatory = torch.nonzero(layout.blocks.refinement_stages.eq(0)).flatten()
    populations = layout.blocks.row_counts.index_select(0, mandatory) * layout.blocks.repeat_counts.index_select(0, mandatory)
    owners = torch.repeat_interleave(populations)
    blocks = mandatory.index_select(0, owners)
    positions = torch.arange(blocks.shape[0], dtype=torch.int64, device=blocks.device) - exclusive_prefix_offsets(populations).index_select(0, owners)
    widths = layout.blocks.row_counts.index_select(0, blocks)
    documents = layout.blocks.document_ids.index_select(0, blocks)
    complete_positions = (
        layout.blocks.complete_row_origins.index_select(0, blocks)
        + torch.div(positions, widths, rounding_mode="floor") * layout.blocks.repeat_strides.index_select(0, blocks)
        + torch.remainder(positions, widths)
    )
    return _HaarPath(documents, complete_positions, document_race_counts.index_select(0, documents))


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
    key = document * KEY_STRIDE + (tl.load(seed_addresses + owner * 4, live, other=0) - distance) * 4 + tl.load(seed_addresses + owner * 4 + 3, live, other=0)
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
    position = (
        tl.load(plane_origins + low, live, other=0)
        + (tl.load(seed_addresses + owner * 4 + 1, live, other=0) >> distance) * tl.load(plane_widths + low, live, other=0)
        + (tl.load(seed_addresses + owner * 4 + 2, live, other=0) >> distance)
    )
    tl.store(documents + row, document, live)
    tl.store(positions + row, position, live)
    tl.store(ranks + row, tl.load(seed_ranks + owner, live, other=0), live)


def _haar_closure(layout: PackedCompactHaarTaskBasisLayout, prefix: RacePrefix) -> _HaarClosure:
    """Expand exact ragged present paths and causally coalesce once."""

    mandatory = _mandatory_haar_paths(layout, prefix.document_offsets.diff())
    seeds = _HaarPath(
        torch.cat((prefix.document_ids, mandatory.documents)),
        torch.cat((prefix.complete_row_positions, mandatory.complete_positions)),
        torch.cat((prefix.race_ranks, mandatory.activation_ranks)),
    )
    seed_rows = _unrank_haar_coordinates(layout, seeds.documents, seeds.complete_positions)
    ancestor_offsets = exclusive_prefix_offsets(seed_rows.refinement_stages)
    ancestor_owners = packed_owner_ids(ancestor_offsets)
    count = ancestor_owners.shape[0]
    ancestors = _HaarPath._make(torch.empty_like(ancestor_owners) for _ in range(3))
    if count:
        _haar_ancestor_paths_kernel[(triton.cdiv(count, 256),)](
            ancestor_owners, ancestor_offsets, seeds.documents, seed_rows.addresses, seeds.activation_ranks,
            layout.plane_document_ids, layout.plane_basis_rounds, layout.plane_orientations,
            layout.plane_widths, layout.plane_complete_row_origins, *ancestors,
            count, layout.plane_document_ids.shape[0], KEY_STRIDE=_HAAR_PLANE_KEY_STRIDE, BLOCK=256,
        )
    return _coalesce_haar_paths(layout, _HaarPath._make(torch.cat(parts) for parts in zip(seeds, ancestors, strict=True)))


def select_compact_haar_task_basis_layout(
    layout: PackedCompactHaarTaskBasisLayout,
    prefix: RacePrefix,
    coefficient_row_budgets: torch.Tensor,
) -> TaskBasisLayoutSelection:
    """Budget one exact ragged actual-present Haar ancestor closure."""

    paths, coordinates, roots = _haar_closure(layout, prefix)
    retained = select_activation_rank_node_budget(
        prefix.document_offsets, prefix.race_ranks.shape[0], paths.documents, paths.activation_ranks,
        torch.ones_like(paths.activation_ranks), coordinates.refinement_stages.eq(0), coefficient_row_budgets,
    )
    positions = torch.nonzero(retained).flatten()
    documents = paths.documents.index_select(0, positions)
    complete_positions = paths.complete_positions.index_select(0, positions)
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
        complete_row_storage_positions=layout.document_row_offsets.index_select(0, documents) + complete_positions,
    )


def _haar_coefficient_domain(layout: PackedCompactHaarTaskBasisLayout, descriptor_width: int) -> DeclaredCoefficientDomain:
    """Declare roots, axes, refinement and synthesis without coefficient expansion."""

    device = layout.source_shapes.device
    document_count = layout.source_shapes.shape[0]
    axis_ordinals = torch.arange(HAAR_SUPPORT_AXIS_COUNT, dtype=torch.int64, device=device).repeat(document_count)
    zeros, ones = torch.zeros_like(axis_ordinals), torch.ones_like(axis_ordinals)
    axis_geometry = stacked_axis_records((
        axis_ordinals, layout.source_shapes.reshape(-1), layout.axis_refinement_extents.reshape(-1),
        zeros, ones, ones, ones, zeros, layout.axis_stage_counts.reshape(-1),
    ))
    geometry = packed_task_basis_geometry_layout(
        temporal_axis_counts=torch.full((document_count,), HAAR_TEMPORAL_AXIS_COUNT, dtype=torch.int64, device=device),
        axis_geometry=PackedGeometryPayloadRows(
            axis_geometry, torch.arange(0, document_count * HAAR_SUPPORT_AXIS_COUNT + 1, HAAR_SUPPORT_AXIS_COUNT, dtype=torch.int64, device=device),
        ),
        schedules=tuple(dyadic_product_schedule(layout.axis_refinement_extents[d], HAAR_TEMPORAL_AXIS_COUNT) for d in range(document_count)),
        refinement_stage_counts=layout.blocks.document_maximum_refinement_stages,
        source_geometry=PackedGeometryPayloadRows(
            torch.stack((torch.full_like(layout.level_counts, HAAR_SYNTHESIS_LEVEL_COUNT_RECORD), layout.level_counts), dim=1),
            torch.arange(document_count + 1, dtype=torch.int64, device=device),
        ),
        descriptor_width=descriptor_width,
    )
    root_blocks = layout.blocks.refinement_stages.eq(0)
    document_root_counts = torch.zeros(document_count, dtype=torch.int64, device=device).index_add(
        0, layout.blocks.document_ids[root_blocks],
        layout.blocks.row_counts[root_blocks] * layout.blocks.repeat_counts[root_blocks],
    )
    root_document_offsets = exclusive_prefix_offsets(document_root_counts)
    root_document_ids = torch.repeat_interleave(document_root_counts)
    roots = PackedCausalRootSpans(
        temporal_precedence_key_values=torch.empty(0, dtype=torch.int64, device=device),
        temporal_precedence_key_offsets=torch.zeros(root_document_ids.shape[0] + 1, dtype=torch.int64, device=device),
        source_root_ordinals=torch.arange(root_document_ids.shape[0], dtype=torch.int64, device=device) - root_document_offsets.index_select(0, root_document_ids),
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
    documents = torch.searchsorted(layout.document_row_offsets[1:], source_row_positions, right=True)
    complete_positions = source_row_positions - layout.document_row_offsets.index_select(0, documents)
    addresses, stages = _unrank_haar_coordinates(layout, documents, complete_positions)
    root_span_positions = _haar_row_roots(layout, documents, addresses, stages)
    refinement_coordinates, _ = _haar_refinement_coordinates(layout.axis_stage_counts, documents, addresses, stages)
    explicit = ExplicitCoefficientDocumentLayout(
        addresses=addresses,
        refinement_coordinate_values=refinement_coordinates.reshape(-1),
        refinement_coordinate_offsets=torch.arange(0, refinement_coordinates.numel() + 1, HAAR_SUPPORT_AXIS_COUNT, dtype=torch.int64, device=device),
        root_span_positions=root_span_positions,
        refinement_stages=stages,
        document_offsets=exclusive_prefix_offsets(torch.bincount(documents, minlength=document_count)),
        runtime_scalar_counts=layout.runtime_scalar_counts,
        address_column_counts=torch.full((document_count,), addresses.shape[1], dtype=torch.int64, device=device),
    )
    prepared = lower_declared_document_layout(explicit, *_haar_coefficient_domain(layout, descriptor_width))
    return complete_task_basis_document_layout(prepared, stages.eq(0).index_select(0, prepared.serialized_input_row_positions))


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
