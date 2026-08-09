"""Flat tensor ABI for adaptive coefficient-native analytic Haar analysis.

Logical image geometry is exact int64 metadata.  Raster regions, coefficient
planes, capacity masks, per-document result tuples, and source-specific
adapters are outside this boundary.  Every tensor field is an ordinary DLPack
producer and model-boundary lowering consists only of tensor views.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from .sparse_ordered_lookup import sparse_ordered_lookup


@dataclass(frozen=True, slots=True)
class PackedAnalyticFieldGeometry:
    """Packed source geometry and conservative analytic support components.

    ``image_sizes`` is int64 ``[D, 2]`` in ``(height, width)`` order.
    ``levels`` is int64 ``[D]``. ``support_bounds`` is int64 ``[S, 4]`` in
    exact pixel-edge ``(top, left, bottom, right)`` coordinates and is keyed by
    int64 ``support_document_ids[S]``.  No floating coordinate is admitted
    until the final point-evaluator operand. ``source_parameter_bytes`` is one
    uint8 slab with int64 document offsets. ``source_kind_ids`` defines how
    each span is decoded; heterogeneous modalities never share an implicit
    numeric parameter dtype.
    """

    image_sizes: torch.Tensor
    levels: torch.Tensor
    relative_epsilon: torch.Tensor
    support_document_ids: torch.Tensor
    support_bounds: torch.Tensor
    source_kind_ids: torch.Tensor
    source_parameter_bytes: torch.Tensor
    source_parameter_offsets: torch.Tensor
    maximum_scale_count: int
    maximum_spatial_bit_count: int
    channels: int
    cells_per_brick: int


@dataclass(frozen=True, slots=True)
class FixedTensorProductQuadrature:
    """One fixed unit-interval rule shared by every visited dyadic node."""

    abscissae: torch.Tensor
    weights: torch.Tensor


@dataclass(frozen=True, slots=True)
class AnalyticFieldPointBatch:
    """One packed evaluator operand spanning a complete adaptive frontier."""

    document_ids: torch.Tensor
    coordinates: torch.Tensor


@dataclass(frozen=True, slots=True)
class AnalyticDyadicRowBatch:
    """Exact physical-row regions presented to the variation operation."""

    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    bounds: torch.Tensor
    spans: torch.Tensor


AnalyticFieldEvaluator = Callable[[AnalyticFieldPointBatch], torch.Tensor]
AnalyticVariationBound = Callable[[AnalyticDyadicRowBatch], torch.Tensor]
AnalyticRMSOperation = Callable[[PackedAnalyticFieldGeometry], torch.Tensor]


@dataclass(frozen=True, slots=True)
class SparseHaarScaleView:
    """Validation-free views of one scale in a flat packed publication."""

    values: torch.Tensor
    document_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    document_offsets: torch.Tensor
    document_capacities: torch.Tensor


@dataclass(frozen=True, slots=True)
class PackedSparseHaarCoefficients:
    """One flat scale-major sparse coefficient tensor program.

    Row-leading fields have length K.  ``values`` has fixed physical width
    ``3 * channels * cells_per_brick``; approximation rows occupy its leading
    ``channels * cells_per_brick`` columns.  Remaining fields are O(D*S).
    Rows are ordered scale-major then document-major then Morton-ordinal.
    ``scale_offsets`` and ``scale_document_offsets`` contain global offsets
    into the same K-row storage. Source provenance remains a uint8 byte slab;
    a Dragon float parameter row may enter it through a zero-copy byte view,
    while text and layout descriptors retain their own kind-defined encoding.
    """

    values: torch.Tensor
    document_ids: torch.Tensor
    scale_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    scale_offsets: torch.Tensor
    scale_document_offsets: torch.Tensor
    scale_capacities: torch.Tensor
    document_scale_counts: torch.Tensor
    field_geometry: torch.Tensor
    document_rms: torch.Tensor
    ground_truth_scale_squared_sums: torch.Tensor
    ground_truth_scale_valid_counts: torch.Tensor
    log_relative_epsilon: torch.Tensor
    coefficient_layout_geometry: torch.Tensor
    source_kind_ids: torch.Tensor
    source_parameter_bytes: torch.Tensor
    source_parameter_offsets: torch.Tensor
    scale_ranges: tuple[tuple[int, int], ...]
    channels: int
    cells_per_brick: int

    def scale_view(self, scale: int) -> SparseHaarScaleView:
        """Lower one scale by narrowing existing storage, without repacking."""

        start, length = self.scale_ranges[scale]
        value_width = (
            self.channels * self.cells_per_brick
            if scale == 0
            else 3 * self.channels * self.cells_per_brick
        )
        return SparseHaarScaleView(
            values=self.values.narrow(0, start, length).narrow(
                1, 0, value_width
            ),
            document_ids=self.document_ids.narrow(0, start, length),
            ordinals=self.ordinals.narrow(0, start, length),
            valid_counts=self.valid_counts.narrow(0, start, length),
            significant=self.significant.narrow(0, start, length),
            successor_masks=self.successor_masks.narrow(0, start, length),
            document_offsets=self.scale_document_offsets[scale] - start,
            document_capacities=self.scale_capacities[:, scale],
        )

    def dlpack_tensors(self) -> tuple[torch.Tensor, ...]:
        """Expose the canonical tensor publication without copying or checks."""

        return (
            self.values,
            self.document_ids,
            self.scale_ids,
            self.ordinals,
            self.valid_counts,
            self.significant,
            self.successor_masks,
            self.scale_offsets,
            self.scale_document_offsets,
            self.scale_capacities,
            self.document_scale_counts,
            self.field_geometry,
            self.document_rms,
            self.ground_truth_scale_squared_sums,
            self.ground_truth_scale_valid_counts,
            self.log_relative_epsilon,
            self.coefficient_layout_geometry,
            self.source_kind_ids,
            self.source_parameter_bytes,
            self.source_parameter_offsets,
        )


def dyadic_scale_spans(
    levels: torch.Tensor,
    scale: int,
) -> torch.Tensor:
    """Return exact pixel-edge side lengths for one coefficient scale."""

    exponent = levels if scale <= 1 else levels - scale + 1
    return torch.ones_like(levels).bitwise_left_shift(exponent)


def dyadic_scale_shapes(
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    scale: int,
) -> torch.Tensor:
    """Return exact ceil-divided coefficient-cell geometry as int64."""

    spans = dyadic_scale_spans(levels, scale)
    return torch.div(
        image_sizes + spans[:, None] - 1,
        spans[:, None],
        rounding_mode="floor",
    )


def dyadic_scale_capacities(
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    scale: int,
    cells_per_brick: int,
) -> torch.Tensor:
    """Return Python-unbounded logical row capacities in int64 tensor form."""

    shapes = dyadic_scale_shapes(image_sizes, levels, scale)
    cell_counts = shapes[:, 0] * shapes[:, 1]
    return torch.div(
        cell_counts + cells_per_brick - 1,
        cells_per_brick,
        rounding_mode="floor",
    )


def fixed_gauss_legendre_two_point(
    reference: torch.Tensor,
) -> FixedTensorProductQuadrature:
    """Construct the fixed two-point Gauss-Legendre rule on ``[0, 1]``."""

    return FixedTensorProductQuadrature(
        abscissae=reference.new_tensor((
            0.21132486540518713,
            0.7886751345948129,
        )),
        weights=reference.new_tensor((0.5, 0.5)),
    )


@dataclass(slots=True)
class _Rows:
    documents: torch.Tensor
    ordinals: torch.Tensor
    values: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor


def _ordered_unique(
    documents: torch.Tensor,
    ordinals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    by_ordinal = torch.argsort(ordinals, stable=True)
    by_document = torch.argsort(
        documents.index_select(0, by_ordinal), stable=True
    )
    order = by_ordinal.index_select(0, by_document)
    documents = documents.index_select(0, order)
    ordinals = ordinals.index_select(0, order)
    starts = torch.ones_like(ordinals, dtype=torch.bool)
    starts[1:] = documents[1:].ne(documents[:-1]) | ordinals[1:].ne(
        ordinals[:-1]
    )
    return documents[starts], ordinals[starts]


def _morton_ranks(
    rows: torch.Tensor,
    columns: torch.Tensor,
    heights: torch.Tensor,
    widths: torch.Tensor,
    bit_count: int,
) -> torch.Tensor:
    ranks = torch.zeros_like(rows)
    for bit in reversed(range(bit_count)):
        half = 1 << bit
        shift = bit + 1
        row_base = rows.bitwise_right_shift(shift).bitwise_left_shift(shift)
        column_base = columns.bitwise_right_shift(shift).bitwise_left_shift(
            shift
        )
        upper = (heights - row_base).clamp(0, half)
        lower = (heights - row_base - half).clamp(0, half)
        left = (widths - column_base).clamp(0, half)
        right = (widths - column_base - half).clamp(0, half)
        child = (
            rows.bitwise_right_shift(bit).bitwise_and(1).bitwise_left_shift(1)
            | columns.bitwise_right_shift(bit).bitwise_and(1)
        )
        ranks += torch.where(child.gt(0), upper * left, 0)
        ranks += torch.where(child.gt(1), upper * right, 0)
        ranks += torch.where(child.gt(2), lower * left, 0)
    return ranks


def _morton_coordinates(
    ranks: torch.Tensor,
    heights: torch.Tensor,
    widths: torch.Tensor,
    bit_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    remaining = ranks.clone()
    rows = torch.zeros_like(ranks)
    columns = torch.zeros_like(ranks)
    for bit in reversed(range(bit_count)):
        half = 1 << bit
        upper = heights.clamp(0, half)
        lower = (heights - half).clamp(0, half)
        left = widths.clamp(0, half)
        right = (widths - half).clamp(0, half)
        after_first = remaining.ge(upper * left)
        remaining -= torch.where(after_first, upper * left, 0)
        after_second = after_first & remaining.ge(upper * right)
        remaining -= torch.where(after_second, upper * right, 0)
        after_third = after_second & remaining.ge(lower * left)
        remaining -= torch.where(after_third, lower * left, 0)
        child = (
            after_first.to(torch.int64)
            + after_second.to(torch.int64)
            + after_third.to(torch.int64)
        )
        down = child.ge(2)
        rightward = child.bitwise_and(1).bool()
        rows += down.to(torch.int64) * half
        columns += rightward.to(torch.int64) * half
        heights = torch.where(down, heights - half, heights.clamp_max(half))
        widths = torch.where(
            rightward, widths - half, widths.clamp_max(half)
        )
    return rows, columns


def _full_approximation_rows(
    geometry: PackedAnalyticFieldGeometry,
) -> tuple[torch.Tensor, torch.Tensor]:
    documents = torch.arange(
        geometry.image_sizes.shape[0], device=geometry.image_sizes.device
    )
    capacities = dyadic_scale_capacities(
        geometry.image_sizes,
        geometry.levels,
        0,
        geometry.cells_per_brick,
    )
    expanded = torch.repeat_interleave(documents, capacities)
    starts = capacities.cumsum(0) - capacities
    ordinals = torch.arange(expanded.shape[0], device=expanded.device)
    ordinals -= starts.index_select(0, expanded)
    return expanded, ordinals


def _support_detail_rows(
    geometry: PackedAnalyticFieldGeometry,
) -> tuple[torch.Tensor, torch.Tensor]:
    support = geometry.support_document_ids
    admitted = geometry.levels.index_select(0, support).ge(1)
    support = support[admitted]
    bounds = geometry.support_bounds[admitted]
    spans = dyadic_scale_spans(
        geometry.levels.index_select(0, support), 1
    )
    shapes = dyadic_scale_shapes(
        geometry.image_sizes.index_select(0, support),
        geometry.levels.index_select(0, support),
        1,
    )
    row_start = torch.div(bounds[:, 0], spans, rounding_mode="floor")
    row_stop = torch.div(
        bounds[:, 2] + spans - 1, spans, rounding_mode="floor"
    ).minimum(shapes[:, 0])
    column_start = torch.div(bounds[:, 1], spans, rounding_mode="floor")
    column_stop = torch.div(
        bounds[:, 3] + spans - 1, spans, rounding_mode="floor"
    ).minimum(shapes[:, 1])
    column_counts = (column_stop - column_start).clamp_min(0)
    counts = (row_stop - row_start).clamp_min(0) * column_counts
    support_rows = torch.repeat_interleave(
        torch.arange(support.shape[0], device=support.device), counts
    )
    offsets = counts.cumsum(0) - counts
    local = torch.arange(support_rows.shape[0], device=support.device)
    local -= offsets.index_select(0, support_rows)
    widths = column_counts.index_select(0, support_rows)
    rows = row_start.index_select(0, support_rows) + torch.div(
        local, widths, rounding_mode="floor"
    )
    columns = column_start.index_select(0, support_rows) + local.remainder(
        widths
    )
    ranks = _morton_ranks(
        rows,
        columns,
        shapes[:, 0].index_select(0, support_rows),
        shapes[:, 1].index_select(0, support_rows),
        geometry.maximum_spatial_bit_count,
    )
    return _ordered_unique(
        support.index_select(0, support_rows),
        torch.div(
            ranks, geometry.cells_per_brick, rounding_mode="floor"
        ),
    )


def _row_regions(
    geometry: PackedAnalyticFieldGeometry,
    documents: torch.Tensor,
    ordinals: torch.Tensor,
    scale: int,
) -> AnalyticDyadicRowBatch:
    levels = geometry.levels.index_select(0, documents)
    sizes = geometry.image_sizes.index_select(0, documents)
    spans = dyadic_scale_spans(levels, scale)
    shapes = dyadic_scale_shapes(sizes, levels, scale)
    cells = torch.arange(
        geometry.cells_per_brick, device=documents.device
    )
    ranks = ordinals[:, None] * geometry.cells_per_brick + cells
    valid = ranks.lt(shapes.prod(1)[:, None])
    rows, columns = _morton_coordinates(
        ranks.flatten(),
        shapes[:, 0, None].expand_as(ranks).flatten(),
        shapes[:, 1, None].expand_as(ranks).flatten(),
        geometry.maximum_spatial_bit_count,
    )
    rows, columns = rows.view_as(ranks), columns.view_as(ranks)
    maximum = torch.iinfo(torch.int64).max
    top = (rows * spans[:, None]).masked_fill(~valid, maximum)
    left = (columns * spans[:, None]).masked_fill(~valid, maximum)
    bottom = ((rows + 1) * spans[:, None]).minimum(sizes[:, 0, None])
    right = ((columns + 1) * spans[:, None]).minimum(sizes[:, 1, None])
    bounds = torch.stack((
        top.amin(1),
        left.amin(1),
        bottom.masked_fill(~valid, 0).amax(1),
        right.masked_fill(~valid, 0).amax(1),
    ), 1)
    return AnalyticDyadicRowBatch(
        document_ids=documents,
        scale_ids=torch.full_like(documents, scale),
        ordinals=ordinals,
        bounds=bounds,
        spans=spans,
    )


def _evaluate_rows(
    geometry: PackedAnalyticFieldGeometry,
    evaluate_points: AnalyticFieldEvaluator,
    quadrature: FixedTensorProductQuadrature,
    document_rms: torch.Tensor,
    documents: torch.Tensor,
    ordinals: torch.Tensor,
    scale: int,
) -> _Rows:
    levels = geometry.levels.index_select(0, documents)
    sizes = geometry.image_sizes.index_select(0, documents)
    spans = dyadic_scale_spans(levels, scale)
    shapes = dyadic_scale_shapes(sizes, levels, scale)
    cell_slots = torch.arange(
        geometry.cells_per_brick, device=documents.device
    )
    ranks = ordinals[:, None] * geometry.cells_per_brick + cell_slots
    valid = ranks.lt(shapes.prod(1)[:, None])
    rows, columns = _morton_coordinates(
        ranks.flatten(),
        shapes[:, 0, None].expand_as(ranks).flatten(),
        shapes[:, 1, None].expand_as(ranks).flatten(),
        geometry.maximum_spatial_bit_count,
    )
    rows, columns = rows.view_as(ranks), columns.view_as(ranks)
    quadrants = torch.tensor(
        ((0, 0), (0, 1), (1, 0), (1, 1)),
        device=documents.device,
    )
    qy, qx = torch.meshgrid(
        quadrature.abscissae, quadrature.abscissae, indexing="ij"
    )
    wy, wx = torch.meshgrid(
        quadrature.weights, quadrature.weights, indexing="ij"
    )
    qy, qx, weights = qy.flatten(), qx.flatten(), (wy * wx).flatten()
    half = spans.to(qy.dtype) * 0.5
    top = rows.to(qy.dtype) * spans[:, None].to(qy.dtype)
    left = columns.to(qx.dtype) * spans[:, None].to(qx.dtype)
    y = top[:, :, None, None] + (
        quadrants[:, 0].to(qy.dtype)[None, None, :, None]
        + qy[None, None, None]
    ) * half[:, None, None, None]
    x = left[:, :, None, None] + (
        quadrants[:, 1].to(qx.dtype)[None, None, :, None]
        + qx[None, None, None]
    ) * half[:, None, None, None]
    coordinates = torch.stack((
        (y / sizes[:, 0, None, None, None]).clamp(0, 1),
        (x / sizes[:, 1, None, None, None]).clamp(0, 1),
    ), -1)
    point_documents = documents[:, None, None, None].expand(
        coordinates.shape[:-1]
    )
    samples = evaluate_points(AnalyticFieldPointBatch(
        point_documents.flatten(), coordinates.reshape(-1, 2)
    )).reshape(*coordinates.shape[:-1], geometry.channels)
    inside = valid[:, :, None, None] & y.lt(
        sizes[:, 0, None, None, None]
    ) & x.lt(sizes[:, 1, None, None, None])
    integrals = (
        samples
        * inside[..., None].to(samples.dtype)
        * weights[None, None, None, :, None]
    ).sum(3) * spans.to(samples.dtype)[:, None, None, None].square().mul(0.25)
    ul, ur, ll, lr = integrals.unbind(2)
    width = 3 * geometry.channels * geometry.cells_per_brick
    if scale == 0:
        coefficients = (ul + ur + ll + lr) / spans[:, None, None]
        values = samples.new_zeros(documents.shape[0], width)
        values[:, : geometry.channels * geometry.cells_per_brick] = (
            coefficients.permute(0, 2, 1).reshape(documents.shape[0], -1)
        )
        per_cell = geometry.channels
    else:
        coefficients = torch.stack((
            ul - ur + ll - lr,
            ul + ur - ll - lr,
            ul - ur - ll + lr,
        ), 2) / spans[:, None, None, None]
        values = coefficients.permute(0, 2, 3, 1).reshape(
            documents.shape[0], width
        )
        per_cell = 3 * geometry.channels
    valid_cells = (shapes.prod(1) - ordinals * geometry.cells_per_brick).clamp(
        0, geometry.cells_per_brick
    )
    epsilon = document_rms.index_select(0, documents) * (
        geometry.relative_epsilon.index_select(0, documents)
    )
    return _Rows(
        documents,
        ordinals,
        values,
        (valid_cells * per_cell).to(torch.int32),
        values.abs().amax(1).gt(epsilon),
    )


def analyze_batched_analytic_sparse_haar(
    geometry: PackedAnalyticFieldGeometry,
    evaluate_points: AnalyticFieldEvaluator,
    bound_variation: AnalyticVariationBound,
    measure_rms: AnalyticRMSOperation,
    quadrature: FixedTensorProductQuadrature,
) -> PackedSparseHaarCoefficients:
    """Adaptively analyze one analytic batch into the flat sparse ABI."""

    document_rms = measure_rms(geometry)
    approximation_documents, approximation_ordinals = (
        _full_approximation_rows(geometry)
    )
    approximation = _evaluate_rows(
        geometry,
        evaluate_points,
        quadrature,
        document_rms,
        approximation_documents,
        approximation_ordinals,
        0,
    )
    details: list[_Rows] = []
    if geometry.maximum_scale_count > 1:
        documents, ordinals = _support_detail_rows(geometry)
        details.append(_evaluate_rows(
            geometry,
            evaluate_points,
            quadrature,
            document_rms,
            documents,
            ordinals,
            1,
        ))
    for scale in range(2, geometry.maximum_scale_count):
        parents = details[-1]
        slots = torch.arange(4, device=parents.ordinals.device)
        documents = parents.documents[:, None].expand(-1, 4).reshape(-1)
        ordinals = (parents.ordinals[:, None] * 4 + slots).reshape(-1)
        admitted_counts = torch.minimum(
            geometry.levels.index_select(0, documents) + 1,
            torch.full_like(documents, geometry.maximum_scale_count),
        )
        child_levels = geometry.levels.index_select(0, documents)
        safe_levels = child_levels.clamp_min(scale - 1)
        capacities = dyadic_scale_capacities(
            geometry.image_sizes.index_select(0, documents),
            safe_levels,
            scale,
            geometry.cells_per_brick,
        )
        admitted = admitted_counts.gt(scale) & ordinals.lt(capacities)
        documents, ordinals = documents[admitted], ordinals[admitted]
        regions = _row_regions(geometry, documents, ordinals, scale)
        bounds = bound_variation(regions)
        epsilon = document_rms.index_select(0, documents) * (
            geometry.relative_epsilon.index_select(0, documents)
        )
        selected = bounds.gt(epsilon)
        details.append(_evaluate_rows(
            geometry,
            evaluate_points,
            quadrature,
            document_rms,
            documents[selected],
            ordinals[selected],
            scale,
        ))

    retained_details: list[_Rows | None] = [None] * len(details)
    detail_masks: list[torch.Tensor | None] = [None] * len(details)
    child = None
    for detail_index in reversed(range(len(details))):
        rows = details[detail_index]
        if child is None:
            masks = torch.zeros_like(rows.ordinals, dtype=torch.uint8)
        else:
            parent_ordinals = child.ordinals.bitwise_right_shift(2)
            positions, matched = sparse_ordered_lookup(
                child.documents,
                parent_ordinals,
                rows.documents,
                rows.ordinals,
            )
            masks64 = torch.zeros_like(rows.ordinals)
            masks64.index_add_(
                0,
                positions[matched],
                torch.ones_like(child.ordinals[matched]).bitwise_left_shift(
                    child.ordinals[matched].bitwise_and(3)
                ),
            )
            masks = masks64.to(torch.uint8)
        keep = rows.significant | masks.ne(0)
        child = _Rows(
            rows.documents[keep],
            rows.ordinals[keep],
            rows.values[keep],
            rows.valid_counts[keep],
            rows.significant[keep],
        )
        retained_details[detail_index] = child
        detail_masks[detail_index] = masks[keep]

    if retained_details:
        first_detail = retained_details[0]
        positions, matched = sparse_ordered_lookup(
            first_detail.documents,
            first_detail.ordinals,
            approximation.documents,
            approximation.ordinals,
        )
        approximation_masks64 = torch.zeros_like(approximation.ordinals)
        approximation_masks64.index_add_(
            0, positions[matched], torch.ones_like(positions[matched])
        )
        approximation_masks = approximation_masks64.to(torch.uint8)
    else:
        approximation_masks = torch.zeros_like(
            approximation.ordinals, dtype=torch.uint8
        )

    rows_by_scale = (approximation, *tuple(retained_details))
    masks_by_scale = (approximation_masks, *tuple(detail_masks))
    row_counts = tuple(rows.ordinals.shape[0] for rows in rows_by_scale)
    scale_ranges = tuple(
        (sum(row_counts[:scale]), count)
        for scale, count in enumerate(row_counts)
    )
    values = torch.cat(tuple(rows.values for rows in rows_by_scale))
    document_ids = torch.cat(tuple(rows.documents for rows in rows_by_scale))
    ordinals = torch.cat(tuple(rows.ordinals for rows in rows_by_scale))
    valid_counts = torch.cat(tuple(rows.valid_counts for rows in rows_by_scale))
    significant = torch.cat(tuple(rows.significant for rows in rows_by_scale))
    successor_masks = torch.cat(tuple(masks_by_scale))
    scale_ids = torch.cat(tuple(
        torch.full_like(rows.documents, scale)
        for scale, rows in enumerate(rows_by_scale)
    ))
    scale_offsets = torch.tensor(
        tuple(start for start, _ in scale_ranges)
        + (sum(row_counts),),
        dtype=torch.int64,
        device=values.device,
    )
    document_count = geometry.image_sizes.shape[0]
    scale_document_offsets = []
    squared_sums = document_rms.new_zeros(
        document_count, geometry.maximum_scale_count
    )
    for scale, (rows, (start, _length)) in enumerate(zip(
        rows_by_scale, scale_ranges, strict=True
    )):
        counts = torch.bincount(rows.documents, minlength=document_count)
        scale_document_offsets.append(torch.cat((
            counts.new_tensor((start,)), start + counts.cumsum(0)
        )))
        squared_sums[:, scale].index_add_(
            0, rows.documents, rows.values.float().square().sum(1)
        )
    admitted_scale_counts = torch.minimum(
        geometry.levels + 1,
        torch.full_like(geometry.levels, geometry.maximum_scale_count),
    )
    capacities = []
    scalar_counts = []
    for scale in range(geometry.maximum_scale_count):
        active = admitted_scale_counts.gt(scale)
        safe_levels = geometry.levels.clamp_min(scale - 1)
        shapes = dyadic_scale_shapes(
            geometry.image_sizes, safe_levels, scale
        )
        scale_capacity = dyadic_scale_capacities(
            geometry.image_sizes,
            safe_levels,
            scale,
            geometry.cells_per_brick,
        )
        capacities.append(torch.where(active, scale_capacity, 0))
        per_cell = geometry.channels if scale == 0 else 3 * geometry.channels
        scalar_counts.append(torch.where(active, shapes.prod(1) * per_cell, 0))
    field_geometry = torch.stack((
        geometry.image_sizes[:, 0],
        geometry.image_sizes[:, 1],
        geometry.levels,
        torch.full_like(geometry.levels, geometry.cells_per_brick),
        admitted_scale_counts,
    ), 1)
    coefficient_layout_geometry = torch.stack((
        geometry.image_sizes[:, 0],
        geometry.image_sizes[:, 1],
        geometry.levels,
        torch.full_like(geometry.levels, geometry.cells_per_brick),
        torch.full_like(geometry.levels, geometry.channels),
    ), 1)
    return PackedSparseHaarCoefficients(
        values=values,
        document_ids=document_ids,
        scale_ids=scale_ids,
        ordinals=ordinals,
        valid_counts=valid_counts,
        significant=significant,
        successor_masks=successor_masks,
        scale_offsets=scale_offsets,
        scale_document_offsets=torch.stack(tuple(scale_document_offsets)),
        scale_capacities=torch.stack(tuple(capacities), 1),
        document_scale_counts=admitted_scale_counts,
        field_geometry=field_geometry,
        document_rms=document_rms,
        ground_truth_scale_squared_sums=squared_sums,
        ground_truth_scale_valid_counts=torch.stack(tuple(scalar_counts), 1),
        log_relative_epsilon=geometry.relative_epsilon.log(),
        coefficient_layout_geometry=coefficient_layout_geometry,
        source_kind_ids=geometry.source_kind_ids,
        source_parameter_bytes=geometry.source_parameter_bytes,
        source_parameter_offsets=geometry.source_parameter_offsets,
        scale_ranges=scale_ranges,
        channels=geometry.channels,
        cells_per_brick=geometry.cells_per_brick,
    )


__all__ = [
    "AnalyticDyadicRowBatch",
    "AnalyticFieldEvaluator",
    "AnalyticFieldPointBatch",
    "AnalyticRMSOperation",
    "AnalyticVariationBound",
    "FixedTensorProductQuadrature",
    "PackedAnalyticFieldGeometry",
    "PackedSparseHaarCoefficients",
    "SparseHaarScaleView",
    "analyze_batched_analytic_sparse_haar",
    "dyadic_scale_capacities",
    "dyadic_scale_shapes",
    "dyadic_scale_spans",
    "fixed_gauss_legendre_two_point",
]
