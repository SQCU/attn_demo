"""Packed separable Haar analysis for spectral-tokenizer data sources."""

from typing import NamedTuple

import torch

from .sampled_fields import PackedSampledFields
from .source_sampling import exclusive_prefix_offsets, packed_owner_ids


INVERSE_SQRT2 = 2.0 ** -0.5


class HaarPopulationBandStatistics(NamedTuple):
    """Complete scalar count and squared mass by coarse-to-fine band."""

    sum_squares: torch.Tensor
    scalar_counts: torch.Tensor


class PackedRequestedHaarRasterSupport(NamedTuple):
    """One deduplicated packed raster support for requested Haar rows."""

    raster_positions: torch.Tensor
    raster_document_ids: torch.Tensor
    support_raster_positions: torch.Tensor
    support_row_ids: torch.Tensor
    support_weights: torch.Tensor
    support_offsets: torch.Tensor
    requested_row_inverse: torch.Tensor


def butterfly_fold(
    even: torch.Tensor,
    odd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One unitary Haar butterfly: paired operands to smooth and detail."""

    return (even + odd) * INVERSE_SQRT2, (even - odd) * INVERSE_SQRT2


def butterfly_unfold(
    smooth: torch.Tensor,
    detail: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert one unitary Haar butterfly into its paired operands."""

    return (
        (smooth + detail) * INVERSE_SQRT2,
        (smooth - detail) * INVERSE_SQRT2,
    )


def requested_haar_raster_support(
    addresses: torch.Tensor,
    *,
    raster_height: int,
    raster_width: int,
    levels: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compile unique requested Haar rows into one raster-support relation.

    ``addresses`` uses the source-authored
    ``(basis_round, row, column, orientation)`` relation. The returned tensors
    are, respectively, flattened raster positions, unique-row owner IDs,
    orthonormal basis weights, unique-row offsets, and the inverse mapping from
    supplied request rows to unique request rows. All relation construction
    remains on the address device. Duplicate requests therefore share both
    source reads and coefficient reduction while retaining their input order.
    """

    requested = addresses.to(torch.int64)
    unique_addresses, requested_row_inverse = torch.unique(
        requested,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    basis_rounds = unique_addresses[:, 0]
    analysis_depths = torch.where(
        basis_rounds.eq(0),
        torch.full_like(basis_rounds, levels),
        levels - basis_rounds + 1,
    )
    support_extents = torch.bitwise_left_shift(
        torch.ones_like(analysis_depths),
        analysis_depths,
    )
    row_starts = unique_addresses[:, 1] * support_extents
    column_starts = unique_addresses[:, 2] * support_extents
    row_counts = torch.minimum(
        support_extents,
        raster_height - row_starts,
    )
    column_counts = torch.minimum(
        support_extents,
        raster_width - column_starts,
    )
    support_counts = row_counts * column_counts
    support_offsets = torch.cat(
        (
            support_counts.new_zeros(1),
            support_counts.cumsum(0),
        )
    )
    support_row_ids = torch.repeat_interleave(
        torch.arange(
            unique_addresses.shape[0],
            dtype=torch.int64,
            device=unique_addresses.device,
        ),
        support_counts,
    )
    support_ordinals = (
        torch.arange(
            support_offsets[-1],
            dtype=torch.int64,
            device=unique_addresses.device,
        )
        - support_offsets.index_select(0, support_row_ids)
    )
    row_extents = support_extents.index_select(0, support_row_ids)
    live_column_counts = column_counts.index_select(0, support_row_ids)
    local_rows = torch.div(
        support_ordinals,
        live_column_counts,
        rounding_mode="floor",
    )
    local_columns = support_ordinals.remainder(live_column_counts)
    row_addresses = unique_addresses.index_select(0, support_row_ids)
    raster_rows = row_addresses[:, 1] * row_extents + local_rows
    raster_columns = row_addresses[:, 2] * row_extents + local_columns
    raster_positions = raster_rows * raster_width + raster_columns

    support_weights = requested_haar_point_weights(
        row_addresses,
        raster_rows,
        raster_columns,
        raster_height=raster_height,
        raster_width=raster_width,
        levels=levels,
    )
    return (
        raster_positions,
        support_row_ids,
        support_weights,
        support_offsets,
        requested_row_inverse,
    )


def requested_packed_haar_raster_support(
    addresses: torch.Tensor,
    document_ids: torch.Tensor,
    raster_shapes: torch.Tensor,
    level_counts: torch.Tensor,
) -> PackedRequestedHaarRasterSupport:
    """Compile one packed union for heterogeneous requested Haar supports.

    Requested coefficient identity includes its document foreign key. Raster
    positions are deduplicated in one packed global namespace, then projected
    back to document-local ordinals for a single document-aware source read.
    Duplicate requested rows still share analysis and retain caller order.
    """

    requested = addresses.to(torch.int64)
    documents = document_ids.to(dtype=torch.int64, device=requested.device)
    shapes = raster_shapes.to(dtype=torch.int64, device=requested.device)
    levels = level_counts.to(dtype=torch.int64, device=requested.device)
    unique_requests, requested_row_inverse = torch.unique(
        torch.cat((documents[:, None], requested), dim=1),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    unique_documents = unique_requests[:, 0]
    unique_addresses = unique_requests[:, 1:]
    row_shapes = shapes.index_select(0, unique_documents)
    row_levels = levels.index_select(0, unique_documents)
    basis_rounds = unique_addresses[:, 0]
    analysis_depths = torch.where(
        basis_rounds.eq(0),
        row_levels,
        row_levels - basis_rounds + 1,
    )
    support_extents = torch.bitwise_left_shift(
        torch.ones_like(analysis_depths), analysis_depths
    )
    row_starts = unique_addresses[:, 1] * support_extents
    column_starts = unique_addresses[:, 2] * support_extents
    row_counts = torch.minimum(
        support_extents, row_shapes[:, 0] - row_starts
    )
    column_counts = torch.minimum(
        support_extents, row_shapes[:, 1] - column_starts
    )
    support_offsets = exclusive_prefix_offsets(row_counts * column_counts)
    support_row_ids = packed_owner_ids(support_offsets)
    support_ordinals = (
        torch.arange(
            int(support_offsets[-1].to(device="cpu")),
            dtype=torch.int64,
            device=requested.device,
        )
        - support_offsets.index_select(0, support_row_ids)
    )
    live_column_counts = column_counts.index_select(0, support_row_ids)
    local_rows = torch.div(
        support_ordinals, live_column_counts, rounding_mode="floor"
    )
    local_columns = torch.remainder(support_ordinals, live_column_counts)
    support_addresses = unique_addresses.index_select(0, support_row_ids)
    support_documents = unique_documents.index_select(0, support_row_ids)
    support_extents = support_extents.index_select(0, support_row_ids)
    raster_rows = support_addresses[:, 1] * support_extents + local_rows
    raster_columns = (
        support_addresses[:, 2] * support_extents + local_columns
    )
    support_shapes = shapes.index_select(0, support_documents)
    support_levels = levels.index_select(0, support_documents)
    raster_positions = (
        raster_rows * support_shapes[:, 1] + raster_columns
    )
    raster_offsets = exclusive_prefix_offsets(shapes.prod(1))
    global_raster_positions = (
        raster_offsets.index_select(0, support_documents) + raster_positions
    )
    unique_global_positions, support_raster_positions = torch.unique(
        global_raster_positions,
        sorted=True,
        return_inverse=True,
    )
    raster_document_ids = torch.searchsorted(
        raster_offsets[1:], unique_global_positions, right=True
    )
    return PackedRequestedHaarRasterSupport(
        raster_positions=(
            unique_global_positions
            - raster_offsets.index_select(0, raster_document_ids)
        ),
        raster_document_ids=raster_document_ids,
        support_raster_positions=support_raster_positions,
        support_row_ids=support_row_ids,
        support_weights=requested_haar_point_weights(
            support_addresses,
            raster_rows,
            raster_columns,
            raster_height=support_shapes[:, 0],
            raster_width=support_shapes[:, 1],
            levels=support_levels,
        ),
        support_offsets=support_offsets,
        requested_row_inverse=requested_row_inverse,
    )


def analyze_requested_haar_support(
    sampled_support_values: torch.Tensor,
    support_row_ids: torch.Tensor,
    support_weights: torch.Tensor,
    support_offsets: torch.Tensor,
    requested_row_inverse: torch.Tensor,
) -> torch.Tensor:
    """Reduce one sampled support relation into requested Haar coefficients."""

    unique_values = torch.zeros(
        (support_offsets.shape[0] - 1, sampled_support_values.shape[1]),
        dtype=sampled_support_values.dtype,
        device=sampled_support_values.device,
    ).index_add(
        0,
        support_row_ids,
        sampled_support_values * support_weights[:, None].to(
            sampled_support_values.dtype
        ),
    )
    return unique_values.index_select(0, requested_row_inverse)


def _selected_packed_haar_detail_values(
    approximation_values: torch.Tensor,
    approximation_offsets: torch.Tensor,
    approximation_shapes: torch.Tensor,
    document_ids: torch.Tensor,
    addresses: torch.Tensor,
) -> torch.Tensor:
    """Evaluate selected detail nodes across one ragged approximation pack."""

    rows = addresses[:, 1].to(torch.int64)
    columns = addresses[:, 2].to(torch.int64)
    orientations = addresses[:, 3].to(torch.int64)
    shapes = approximation_shapes.index_select(0, document_ids)
    heights = shapes[:, 0]
    widths = shapes[:, 1]
    document_bases = approximation_offsets.index_select(0, document_ids)
    row_detail = torch.bitwise_and(orientations, 2).ne(0)
    column_detail = torch.bitwise_and(orientations, 1).ne(0)
    row_bases = rows * 2
    column_bases = columns * 2
    row_paired = row_bases + 1 < heights
    column_paired = column_bases + 1 < widths
    values = approximation_values.new_zeros(
        (addresses.shape[0], approximation_values.shape[1])
    )
    for row_child in range(2):
        raster_rows = row_bases + row_child
        live_rows = raster_rows.lt(heights)
        row_weights = torch.where(
            row_paired,
            approximation_values.new_full(rows.shape, INVERSE_SQRT2),
            approximation_values.new_ones(rows.shape),
        )
        if row_child:
            row_weights = torch.where(
                row_detail,
                -row_weights,
                row_weights,
            )
        for column_child in range(2):
            raster_columns = column_bases + column_child
            live = live_rows & raster_columns.lt(widths)
            column_weights = torch.where(
                column_paired,
                approximation_values.new_full(columns.shape, INVERSE_SQRT2),
                approximation_values.new_ones(columns.shape),
            )
            if column_child:
                column_weights = torch.where(
                    column_detail,
                    -column_weights,
                    column_weights,
                )
            positions = torch.nonzero(live).flatten()
            values.index_add_(
                0,
                positions,
                approximation_values.index_select(
                    0,
                    (
                        document_bases
                        + raster_rows * widths
                        + raster_columns
                    ).index_select(0, positions),
                )
                * (
                    row_weights.index_select(0, positions)
                    * column_weights.index_select(0, positions)
                )[:, None],
            )
    return values


def _packed_haar_low_low(
    approximation_values: torch.Tensor,
    approximation_offsets: torch.Tensor,
    approximation_shapes: torch.Tensor,
    active_documents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance every active ragged document by one low/low Haar fold."""

    next_shapes = torch.where(
        active_documents[:, None],
        torch.div(
            approximation_shapes + 1,
            2,
            rounding_mode="floor",
        ),
        approximation_shapes,
    )
    next_offsets = exclusive_prefix_offsets(next_shapes.prod(1))
    next_documents = packed_owner_ids(next_offsets)
    next_local_positions = (
        torch.arange(
            next_offsets[-1],
            dtype=torch.int64,
            device=next_offsets.device,
        )
        - next_offsets.index_select(0, next_documents)
    )
    next_widths = next_shapes[:, 1].index_select(0, next_documents)
    next_rows = torch.div(
        next_local_positions,
        next_widths,
        rounding_mode="floor",
    )
    next_columns = next_local_positions.remainder(next_widths)
    active = active_documents.index_select(0, next_documents)
    shapes = approximation_shapes.index_select(0, next_documents)
    heights = shapes[:, 0]
    widths = shapes[:, 1]
    document_bases = approximation_offsets.index_select(0, next_documents)
    row_bases = torch.where(active, next_rows * 2, next_rows)
    column_bases = torch.where(active, next_columns * 2, next_columns)
    row_paired = row_bases + 1 < heights
    column_paired = column_bases + 1 < widths
    next_values = approximation_values.new_zeros(
        (next_local_positions.shape[0], approximation_values.shape[1])
    )
    for row_child in range(2):
        source_rows = row_bases + row_child
        row_live = source_rows.lt(heights)
        if row_child:
            row_live &= active
        row_weights = torch.where(
            active & row_paired,
            approximation_values.new_full(source_rows.shape, INVERSE_SQRT2),
            approximation_values.new_ones(source_rows.shape),
        )
        for column_child in range(2):
            source_columns = column_bases + column_child
            column_live = source_columns.lt(widths)
            if column_child:
                column_live &= active
            live = row_live & column_live
            positions = torch.nonzero(live).flatten()
            column_weights = torch.where(
                active & column_paired,
                approximation_values.new_full(
                    source_columns.shape,
                    INVERSE_SQRT2,
                ),
                approximation_values.new_ones(source_columns.shape),
            )
            next_values.index_add_(
                0,
                positions,
                approximation_values.index_select(
                    0,
                    (
                        document_bases
                        + source_rows * widths
                        + source_columns
                    ).index_select(0, positions),
                )
                * (
                    row_weights.index_select(0, positions)
                    * column_weights.index_select(0, positions)
                )[:, None],
            )
    return next_values, next_offsets, next_shapes


def analyze_requested_haar_sampled_fields(
    sampled_fields: PackedSampledFields,
    addresses: torch.Tensor,
    document_ids: torch.Tensor,
    level_counts: torch.Tensor,
) -> torch.Tensor:
    """Analyze a selected row relation over one ragged sampled-field pack.

    Native sampled fields necessarily contribute to their approximation roots.
    This reduction constructs only their packed low/low pyramids and the
    requested detail butterflies. It never pads, shape-buckets, splits the
    carrier into singleton transforms, or materializes rejected detail rows.
    """

    geometry = sampled_fields.geometry
    device = sampled_fields.values.device
    request_documents = document_ids.to(dtype=torch.int64, device=device)
    requested = addresses.to(dtype=torch.int64, device=device)
    match requested.shape[0]:
        case 0:
            return sampled_fields.values.new_zeros(
                (0, sampled_fields.values.shape[1])
            )
    requested_keys = torch.cat((request_documents[:, None], requested), dim=1)
    unique_keys, request_inverse = torch.unique(
        requested_keys,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    unique_documents = unique_keys[:, 0]
    unique_addresses = unique_keys[:, 1:]
    levels = level_counts.to(dtype=torch.int64, device=device)
    unique_values = sampled_fields.values.new_zeros(
        (unique_addresses.shape[0], sampled_fields.values.shape[1])
    )
    approximation_values = sampled_fields.values
    approximation_offsets = geometry.document_offsets
    approximation_shapes = geometry.domain_extents
    maximum_level_count = int(levels.max().to(device="cpu"))
    for analysis_step in range(maximum_level_count):
        document_levels = levels.index_select(0, unique_documents)
        basis_rounds = document_levels - analysis_step
        positions = torch.nonzero(
            unique_addresses[:, 0].eq(basis_rounds)
            & basis_rounds.gt(0)
        ).flatten()
        match positions.shape[0]:
            case 0:
                pass
            case _:
                unique_values.index_copy_(
                    0,
                    positions,
                    _selected_packed_haar_detail_values(
                        approximation_values,
                        approximation_offsets,
                        approximation_shapes,
                        unique_documents.index_select(0, positions),
                        unique_addresses.index_select(0, positions),
                    ),
                )
        (
            approximation_values,
            approximation_offsets,
            approximation_shapes,
        ) = _packed_haar_low_low(
            approximation_values,
            approximation_offsets,
            approximation_shapes,
            levels.gt(analysis_step),
        )
    root_positions = torch.nonzero(unique_addresses[:, 0].eq(0)).flatten()
    match root_positions.shape[0]:
        case 0:
            pass
        case _:
            roots = unique_addresses.index_select(0, root_positions)
            root_documents = unique_documents.index_select(0, root_positions)
            root_widths = approximation_shapes[:, 1].index_select(
                0, root_documents
            )
            unique_values.index_copy_(
                0,
                root_positions,
                approximation_values.index_select(
                    0,
                    approximation_offsets.index_select(0, root_documents)
                    + roots[:, 1] * root_widths
                    + roots[:, 2],
                ),
            )
    return unique_values.index_select(0, request_inverse)


def haar_population_band_statistics(
    sampled_fields: PackedSampledFields,
    level_counts: torch.Tensor,
) -> HaarPopulationBandStatistics:
    """Measure every complete Haar band by unitary packed energy telescoping."""

    values = sampled_fields.values
    geometry = sampled_fields.geometry
    levels = level_counts.to(dtype=torch.int64, device=values.device)
    maximum_level_count = int(levels.max().to(device="cpu"))
    sum_squares = torch.zeros(
        maximum_level_count + 1,
        dtype=torch.float64,
        device=values.device,
    )
    scalar_counts = torch.zeros(
        maximum_level_count + 1,
        dtype=torch.int64,
        device=values.device,
    )
    approximation_values = values
    approximation_offsets = geometry.document_offsets
    approximation_shapes = geometry.domain_extents
    runtime_scalar_counts = geometry.runtime_scalar_counts.to(
        dtype=torch.int64,
        device=values.device,
    )
    for analysis_step in range(maximum_level_count):
        active = levels.gt(analysis_step)
        before_documents = packed_owner_ids(approximation_offsets)
        before_energy = sum_squares.new_zeros(levels.shape[0]).index_add(
            0,
            before_documents,
            approximation_values.to(torch.float64).square().sum(1),
        )
        before_counts = approximation_offsets.diff() * runtime_scalar_counts
        (
            next_values,
            next_offsets,
            next_shapes,
        ) = _packed_haar_low_low(
            approximation_values,
            approximation_offsets,
            approximation_shapes,
            active,
        )
        after_documents = packed_owner_ids(next_offsets)
        after_energy = sum_squares.new_zeros(levels.shape[0]).index_add(
            0,
            after_documents,
            next_values.to(torch.float64).square().sum(1),
        )
        after_counts = next_offsets.diff() * runtime_scalar_counts
        bands = levels[active] - analysis_step
        sum_squares.index_add_(
            0,
            bands,
            (before_energy - after_energy)[active],
        )
        scalar_counts.index_add_(
            0,
            bands,
            (before_counts - after_counts)[active],
        )
        approximation_values = next_values
        approximation_offsets = next_offsets
        approximation_shapes = next_shapes
    root_documents = packed_owner_ids(approximation_offsets)
    sum_squares[0] = sum_squares.new_zeros(levels.shape[0]).index_add(
        0,
        root_documents,
        approximation_values.to(torch.float64).square().sum(1),
    ).sum()
    scalar_counts[0] = (
        approximation_offsets.diff() * runtime_scalar_counts
    ).sum()
    return HaarPopulationBandStatistics(sum_squares, scalar_counts)


def requested_haar_point_weights(
    addresses: torch.Tensor,
    raster_rows: torch.Tensor,
    raster_columns: torch.Tensor,
    *,
    raster_height: int | torch.Tensor,
    raster_width: int | torch.Tensor,
    levels: int | torch.Tensor,
) -> torch.Tensor:
    """Evaluate aligned explicit Haar address/point incidences.

    Unlike :func:`requested_haar_raster_support`, this operation never expands
    a coefficient's rectangular raster support.  The caller supplies only the
    point/address incidences it needs.  This is the shared unary-tail weight
    owner for analytic sparse sources as well as sampled-raster support.
    """

    requested = addresses.to(torch.int64)
    basis_rounds = requested[:, 0]
    level_values = torch.as_tensor(
        levels, dtype=torch.int64, device=requested.device
    ).expand_as(basis_rounds)
    raster_heights = torch.as_tensor(
        raster_height, dtype=torch.int64, device=requested.device
    ).expand_as(basis_rounds)
    raster_widths = torch.as_tensor(
        raster_width, dtype=torch.int64, device=requested.device
    ).expand_as(basis_rounds)
    analysis_depths = torch.where(
        basis_rounds.eq(0),
        level_values,
        level_values - basis_rounds + 1,
    )
    orientations = requested[:, 3]
    row_weights = _requested_haar_axis_weights(
        raster_rows.to(torch.int64),
        axis_extent=raster_heights,
        analysis_depths=analysis_depths,
        detail=torch.bitwise_and(orientations, 2).ne(0),
        levels=level_values,
    )
    column_weights = _requested_haar_axis_weights(
        raster_columns.to(torch.int64),
        axis_extent=raster_widths,
        analysis_depths=analysis_depths,
        detail=torch.bitwise_and(orientations, 1).ne(0),
        levels=level_values,
    )
    support_extents = torch.bitwise_left_shift(
        torch.ones_like(analysis_depths),
        analysis_depths,
    )
    row_starts = requested[:, 1] * support_extents
    column_starts = requested[:, 2] * support_extents
    in_support = (
        raster_rows.to(torch.int64).ge(row_starts)
        & raster_rows.to(torch.int64).lt(
            torch.minimum(
                row_starts + support_extents,
                raster_heights,
            )
        )
        & raster_columns.to(torch.int64).ge(column_starts)
        & raster_columns.to(torch.int64).lt(
            torch.minimum(
                column_starts + support_extents,
                raster_widths,
            )
        )
    )
    return torch.where(
        in_support,
        row_weights * column_weights,
        row_weights.new_zeros(()),
    )


def _haar_approximation_prefix_weight_sums(
    depths: torch.Tensor,
    leaf_counts: torch.Tensor,
    prefix_counts: torch.Tensor,
    levels: int,
) -> torch.Tensor:
    """Prefix sums of unary-tail approximation nodes without leaf expansion."""

    remaining_depths = depths.to(torch.int64).clone()
    remaining_leaves = leaf_counts.to(torch.int64).clone()
    remaining_prefix = prefix_counts.to(torch.int64).clone()
    multiplier = torch.ones_like(remaining_prefix, dtype=torch.float32)
    accumulated = torch.zeros_like(multiplier)
    for _ in range(levels):
        active = remaining_depths.gt(0)
        half_extents = torch.bitwise_left_shift(
            torch.ones_like(remaining_depths),
            (remaining_depths - 1).clamp_min(0),
        )
        paired = remaining_leaves.gt(half_extents)
        enters_right = remaining_prefix.gt(half_extents)
        right = active & paired & enters_right
        accumulated = accumulated + torch.where(
            right,
            multiplier
            * INVERSE_SQRT2
            * torch.sqrt(half_extents.to(torch.float32)),
            torch.zeros_like(accumulated),
        )
        remaining_prefix = torch.where(
            right, remaining_prefix - half_extents, remaining_prefix
        )
        remaining_leaves = torch.where(
            right, remaining_leaves - half_extents, remaining_leaves
        )
        remaining_leaves = torch.where(
            active & paired & ~right, half_extents, remaining_leaves
        )
        multiplier = torch.where(
            active & paired,
            multiplier * INVERSE_SQRT2,
            multiplier,
        )
        remaining_depths = torch.where(
            active, remaining_depths - 1, remaining_depths
        )
    return accumulated + multiplier * remaining_prefix.to(torch.float32)


def _haar_detail_prefix_weight_sums(
    depths: torch.Tensor,
    leaf_counts: torch.Tensor,
    prefix_counts: torch.Tensor,
    levels: int,
) -> torch.Tensor:
    half_extents = torch.bitwise_left_shift(
        torch.ones_like(depths), (depths - 1).clamp_min(0)
    )
    left_counts = torch.minimum(prefix_counts, half_extents)
    right_counts = (prefix_counts - half_extents).clamp_min(0)
    right_leaf_counts = (leaf_counts - half_extents).clamp_min(0)
    right_sums = _haar_approximation_prefix_weight_sums(
        (depths - 1).clamp_min(0),
        right_leaf_counts,
        right_counts,
        levels,
    )
    return INVERSE_SQRT2 * (
        left_counts.to(torch.float32)
        * torch.rsqrt(half_extents.to(torch.float32))
        - right_sums
    )


def _requested_haar_axis_interval_weight_sums(
    addresses: torch.Tensor,
    interval_starts: torch.Tensor,
    interval_stops: torch.Tensor,
    *,
    address_column: int,
    detail_mask: int,
    axis_extent: int | torch.Tensor,
    levels: int | torch.Tensor,
) -> torch.Tensor:
    basis_rounds = addresses[:, 0].to(torch.int64)
    extent_values = torch.as_tensor(
        axis_extent,
        dtype=torch.int64,
        device=addresses.device,
    ).expand_as(basis_rounds)
    level_values = torch.as_tensor(
        levels,
        dtype=torch.int64,
        device=addresses.device,
    ).expand_as(basis_rounds)
    depths = torch.where(
        basis_rounds.eq(0),
        level_values,
        level_values - basis_rounds + 1,
    )
    spans = torch.bitwise_left_shift(torch.ones_like(depths), depths)
    node_starts = addresses[:, address_column].to(torch.int64) * spans
    leaf_counts = (extent_values - node_starts).clamp_min(0)
    leaf_counts = torch.minimum(leaf_counts, spans)
    local_starts = (interval_starts.to(torch.int64) - node_starts).clamp_min(0)
    local_stops = (interval_stops.to(torch.int64) - node_starts).clamp_min(0)
    local_starts = torch.minimum(local_starts, leaf_counts)
    local_stops = torch.minimum(local_stops, leaf_counts)
    maximum_level_count = (
        int(level_values.max().to(device="cpu"))
        if level_values.shape[0]
        else 0
    )
    approximation_starts = _haar_approximation_prefix_weight_sums(
        depths, leaf_counts, local_starts, maximum_level_count
    )
    approximation_stops = _haar_approximation_prefix_weight_sums(
        depths, leaf_counts, local_stops, maximum_level_count
    )

    detail_starts = _haar_detail_prefix_weight_sums(
        depths, leaf_counts, local_starts, maximum_level_count
    )
    detail_stops = _haar_detail_prefix_weight_sums(
        depths, leaf_counts, local_stops, maximum_level_count
    )
    detail = torch.bitwise_and(
        addresses[:, 3].to(torch.int64), detail_mask
    ).ne(0)
    return torch.where(
        detail,
        detail_stops - detail_starts,
        approximation_stops - approximation_starts,
    )


def requested_haar_rectangle_weights(
    addresses: torch.Tensor,
    row_starts: torch.Tensor,
    row_stops: torch.Tensor,
    column_starts: torch.Tensor,
    column_stops: torch.Tensor,
    *,
    raster_height: int | torch.Tensor,
    raster_width: int | torch.Tensor,
    levels: int | torch.Tensor,
) -> torch.Tensor:
    """Sum exact Haar weights over aligned half-open raster rectangles.

    The reduction follows unary odd-tail carries algebraically and never
    expands rectangle area. Each input row is one explicit address/rectangle
    incidence; rectangles outside that address's support contribute zero.
    """

    row_sums = _requested_haar_axis_interval_weight_sums(
        addresses,
        row_starts,
        row_stops,
        address_column=1,
        detail_mask=2,
        axis_extent=raster_height,
        levels=levels,
    )
    column_sums = _requested_haar_axis_interval_weight_sums(
        addresses,
        column_starts,
        column_stops,
        address_column=2,
        detail_mask=1,
        axis_extent=raster_width,
        levels=levels,
    )
    return row_sums * column_sums


def _requested_haar_axis_weights(
    sample_positions: torch.Tensor,
    *,
    axis_extent: int | torch.Tensor,
    analysis_depths: torch.Tensor,
    detail: torch.Tensor,
    levels: int | torch.Tensor,
) -> torch.Tensor:
    """Evaluate one-dimensional Haar path weights under unary tail carry."""

    weights = torch.ones(
        sample_positions.shape[0],
        dtype=torch.float32,
        device=sample_positions.device,
    )
    extent_values = torch.as_tensor(
        axis_extent,
        dtype=torch.int64,
        device=sample_positions.device,
    ).expand_as(sample_positions)
    level_values = torch.as_tensor(
        levels,
        dtype=torch.int64,
        device=sample_positions.device,
    ).expand_as(sample_positions)
    maximum_level_count = (
        int(level_values.max().to(device="cpu"))
        if level_values.shape[0]
        else 0
    )
    for level in range(maximum_level_count):
        stride = 1 << level
        preceding_extent = torch.div(
            extent_values + stride - 1,
            stride,
            rounding_mode="floor",
        )
        preceding_positions = torch.bitwise_right_shift(
            sample_positions,
            level,
        )
        unpaired_tail = preceding_positions.eq(preceding_extent - 1) & (
            torch.remainder(preceding_extent, 2).to(torch.bool)
        )
        weights = weights * torch.where(
            level_values.gt(level)
            & analysis_depths.gt(level)
            & ~unpaired_tail,
            torch.full_like(weights, INVERSE_SQRT2),
            torch.ones_like(weights),
        )
    top_child_positions = torch.bitwise_right_shift(
        sample_positions,
        (analysis_depths - 1).clamp_min(0),
    )
    return weights * torch.where(
        detail & torch.bitwise_and(top_child_positions, 1).ne(0),
        -torch.ones_like(weights),
        torch.ones_like(weights),
    )


__all__ = [
    "INVERSE_SQRT2",
    "analyze_requested_haar_sampled_fields",
    "haar_population_band_statistics",
    "HaarPopulationBandStatistics",
    "PackedRequestedHaarRasterSupport",
    "analyze_requested_haar_support",
    "butterfly_fold",
    "butterfly_unfold",
    "requested_haar_point_weights",
    "requested_packed_haar_raster_support",
    "requested_haar_rectangle_weights",
    "requested_haar_raster_support",
]
