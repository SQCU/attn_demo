"""Row-sparse multi-scale, multi-LOD coefficient documents.

The finest addressable coefficient grid is geometry, not storage. A document
contains only approximation rows and ancestor-closed detail rows. Every
detail row names its scale-local Morton row ordinal and carries the four-bit
mask of child rows at the next finer scale. Absence therefore consumes no
coefficient row and no validity-mask element.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from .analytic_sparse_haar import PackedSparseHaarCoefficients
from .coefficients import CoefficientLayout


@dataclass(slots=True)
class SparseCoefficientRows:
    """Occupied or routing-required rows from one coefficient scale.

    ``valid_counts`` replaces a dense boolean validity tensor. For complete
    dyadic rows it is identically the row width; only a terminal partial row
    can differ. ``significant`` is one row flag, not a mask over the dense
    address space. Ancestors retained solely to reach significant descendants
    have ``significant=False`` and a nonzero ``successor_masks`` value.
    """

    values: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    capacity: int

    @property
    def row_count(self) -> int:
        return self.values.shape[0]


@dataclass(slots=True)
class SparseMultiLODDocument:
    """One exact epsilon-support coefficient tree and its public geometry."""

    layout: CoefficientLayout
    scales: tuple[SparseCoefficientRows, ...]
    ground_truth_scale_squared_sums: torch.Tensor
    ground_truth_scale_valid_counts: torch.Tensor
    document_rms: torch.Tensor
    relative_epsilon: float
    source_parameters: object

    @property
    def row_count(self) -> int:
        return sum(scale.row_count for scale in self.scales)

@dataclass(slots=True)
class PackedSparseCoefficientScale:
    """One scale packed across unrelated ragged documents."""

    values: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    document_offsets: torch.Tensor
    document_capacities: torch.Tensor

    @property
    def row_count(self) -> int:
        return self.values.shape[0]

    @property
    def document_row_counts(self) -> torch.Tensor:
        """Device-resident ragged counts derived from canonical offsets."""

        return self.document_offsets.diff()


@dataclass(slots=True)
class SparseMultiLODBatch:
    """Tensor-geometry sparse coefficient views with no host document header."""

    scales: tuple[PackedSparseCoefficientScale, ...]
    document_rms: torch.Tensor
    ground_truth_scale_squared_sums: torch.Tensor
    ground_truth_scale_valid_counts: torch.Tensor
    relative_epsilon: torch.Tensor
    document_scale_capacities_tensor: torch.Tensor
    document_scale_counts_tensor: torch.Tensor
    field_geometry_values: torch.Tensor
    coefficient_layout_geometry: torch.Tensor
    log_relative_epsilon: torch.Tensor

    @property
    def document_count(self) -> int:
        return self.document_scale_counts_tensor.shape[0]

    @property
    def row_count(self) -> int:
        return sum(scale.row_count for scale in self.scales)

    def document_row_counts(self) -> torch.Tensor:
        return torch.stack(tuple(
            scale.document_row_counts for scale in self.scales
        )).sum(dim=0)

    def document_scale_row_counts(self) -> torch.Tensor:
        """Return ragged storage counts without a document-by-capacity mask."""

        return torch.stack(tuple(
            scale.document_row_counts
            for scale in self.scales
        )).transpose(0, 1)


def sparse_scale_statistics(
    scales: tuple[SparseCoefficientRows, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Measure each stored GT band without allocating its dense capacity."""

    squared_sums = []
    valid_counts = []
    for rows in scales:
        width = rows.values.shape[-1]
        valid = torch.arange(
            width,
            dtype=torch.int64,
            device=rows.values.device,
        )[None, :].lt(rows.valid_counts.to(torch.int64)[:, None])
        squared_sums.append(
            rows.values.float().square().masked_fill(~valid, 0.0).sum()
        )
        valid_counts.append(rows.valid_counts.to(torch.int64).sum())
    return torch.stack(tuple(squared_sums)), torch.stack(tuple(valid_counts))

@dataclass(slots=True)
class SparseCoefficientTokenLayout:
    """Canonical sampler-owned causal layout and scale normalization."""

    content_document_offsets: torch.Tensor
    scale_sequence_indices: tuple[torch.Tensor, ...]
    scale_input_scales: tuple[torch.Tensor, ...]
    document_scale_input_scales: torch.Tensor
    sequence_scale_ids: torch.Tensor
    sequence_ordinals: torch.Tensor


@dataclass(slots=True)
class SparseCoefficientTokenBatch:
    """One physical coefficient-tree row per DNN content token.

    Values remain scale-separated because approximation rows have width
    ``channels * cells_per_brick`` while every detail row has width
    ``3 * channels * cells_per_brick``. ``scale_sequence_indices`` maps those
    rows into one document-major, scale-major causal stream. Every leading
    dimension is bounded by retained row count ``K``.
    """

    scale_values: tuple[torch.Tensor, ...]
    scale_ordinals: tuple[torch.Tensor, ...]
    scale_successor_masks: tuple[torch.Tensor, ...]
    scale_significant: tuple[torch.Tensor, ...]
    scale_input_scales: tuple[torch.Tensor, ...]
    document_scale_input_scales: torch.Tensor
    scale_document_offsets: tuple[torch.Tensor, ...]
    content_document_offsets: torch.Tensor
    scale_sequence_indices: tuple[torch.Tensor, ...]
    sequence_index_base: int
    sequence_scale_ids: torch.Tensor
    sequence_ordinals: torch.Tensor
    document_scale_counts: torch.Tensor

    @property
    def row_count(self) -> int:
        return sum(values.shape[0] for values in self.scale_ordinals)


@dataclass(slots=True)
class SparseTreeRoute:
    """Exact breadth-first successor operands with no stored child addresses."""

    scale_successor_masks: tuple[torch.Tensor, ...]
    scale_document_offsets: tuple[torch.Tensor, ...]
    root_capacities: torch.Tensor


@dataclass(slots=True)
class SparseTreeExecution:
    """Expanded row addresses and packed causal sequence geometry."""

    scale_ordinals: tuple[torch.Tensor, ...]
    scale_document_offsets: tuple[torch.Tensor, ...]
    content_document_offsets: torch.Tensor
    scale_sequence_indices: tuple[torch.Tensor, ...]
    sequence_index_base: int
    sequence_scale_ids: torch.Tensor
    sequence_ordinals: torch.Tensor


class SparseTreeRouteSample(NamedTuple):
    """Executed mixed policy plus supervision at every visited operand."""

    route: SparseTreeRoute
    scale_ordinals: tuple[torch.Tensor, ...]
    successor_logits: torch.Tensor
    successor_targets: torch.Tensor


def sparse_row_valid_counts(
    layout: CoefficientLayout,
    scale: int,
    ordinals: torch.Tensor,
) -> torch.Tensor:
    """Derive sparse-row payload counts from geometry, never stored support.

    This applies equally to ground-truth rows and policy-selected ordinals that
    are absent from the epsilon tree. In particular, a predicted-only terminal
    row receives its true partial payload count instead of a full-width default.
    """

    if scale == 0:
        spatial_divisor = 1 << layout.levels
        values_per_cell = layout.channels
    else:
        spatial_divisor = 1 << (layout.levels - scale + 1)
        values_per_cell = 3 * layout.channels
    cell_count = (
        (layout.height // spatial_divisor)
        * (layout.width // spatial_divisor)
    )
    return (
        cell_count - ordinals * layout.cells_per_brick
    ).clamp(min=0, max=layout.cells_per_brick).mul(values_per_cell).to(
        torch.int32
    )


def _empty_rows(
    reference: SparseCoefficientRows,
) -> SparseCoefficientRows:
    return SparseCoefficientRows(
        values=reference.values[:0],
        ordinals=reference.ordinals[:0],
        valid_counts=reference.valid_counts[:0],
        significant=reference.significant[:0],
        successor_masks=reference.successor_masks[:0],
        capacity=0,
    )


def _coalesce_row_tensors(
    tensors: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Return a spanning view when ragged document rows share one storage."""

    first = next((tensor for tensor in tensors if tensor.shape[0]), None)
    if first is None:
        return tensors[0][:0]
    last = next(tensor for tensor in reversed(tensors) if tensor.shape[0])
    total_rows = sum(tensor.shape[0] for tensor in tensors)
    row_width = first.numel() // first.shape[0]
    can_span = (
        first.is_contiguous()
        and last.is_contiguous()
        and first.shape[1:] == last.shape[1:]
        and first.untyped_storage().data_ptr()
        == last.untyped_storage().data_ptr()
        and last.storage_offset()
        == first.storage_offset()
        + (total_rows - last.shape[0]) * row_width
    )
    if not can_span:
        return torch.cat(tensors)
    return torch.as_strided(
        first,
        size=(sum(tensor.shape[0] for tensor in tensors), *first.shape[1:]),
        stride=first.stride(),
        storage_offset=first.storage_offset(),
    )


def pack_sparse_multilod_documents(
    documents: tuple[SparseMultiLODDocument, ...],
) -> SparseMultiLODBatch:
    """Pack sparse rows without padding documents or scale capacities."""

    if not documents:
        raise ValueError("sparse packing requires at least one document")
    if any(not document.scales for document in documents):
        raise ValueError("every sparse document requires an approximation scale")
    scale_count = max(len(document.scales) for document in documents)
    reference_by_scale = []
    for scale in range(scale_count):
        reference_by_scale.append(
            next(
                document.scales[scale]
                for document in documents
                if scale < len(document.scales)
            )
        )
    packed_scales = []
    for scale in range(scale_count):
        rows = tuple(
            (
                document.scales[scale]
                if scale < len(document.scales)
                else _empty_rows(reference_by_scale[scale])
            )
            for document in documents
        )
        counts = torch.tensor(
            tuple(row.row_count for row in rows),
            dtype=torch.int64,
            device=rows[0].values.device,
        )
        packed_scales.append(
            PackedSparseCoefficientScale(
                values=_coalesce_row_tensors(tuple(
                    row.values for row in rows
                )),
                ordinals=_coalesce_row_tensors(tuple(
                    row.ordinals for row in rows
                )),
                valid_counts=_coalesce_row_tensors(tuple(
                    row.valid_counts for row in rows
                )),
                significant=_coalesce_row_tensors(tuple(
                    row.significant for row in rows
                )),
                successor_masks=_coalesce_row_tensors(tuple(
                    row.successor_masks for row in rows
                )),
                document_offsets=torch.cat(
                    (counts.new_zeros(1), counts.cumsum(0))
                ),
                document_capacities=torch.tensor(
                    tuple(row.capacity for row in rows),
                    dtype=torch.int64,
                    device=counts.device,
                ),
            )
        )
    squared_sum_rows = []
    valid_count_rows = []
    for document in documents:
        if (
            document.ground_truth_scale_squared_sums.shape[0]
            < len(document.scales)
            or document.ground_truth_scale_valid_counts.shape[0]
            < len(document.scales)
        ):
            raise ValueError(
                "ground-truth scale statistics must cover every admitted scale"
            )
        admitted = len(document.scales)
        squared = document.ground_truth_scale_squared_sums[:admitted]
        valid = document.ground_truth_scale_valid_counts[:admitted]
        if admitted < scale_count:
            squared = torch.cat((
                squared,
                squared.new_zeros(scale_count - admitted),
            ))
            valid = torch.cat((
                valid,
                valid.new_zeros(scale_count - admitted),
            ))
        squared_sum_rows.append(squared)
        valid_count_rows.append(valid)
    ground_truth_squared_sums = torch.stack(tuple(squared_sum_rows))
    ground_truth_valid_counts = torch.stack(tuple(valid_count_rows))
    device = ground_truth_squared_sums.device
    document_scale_counts = tuple(
        len(document.scales) for document in documents
    )
    document_scale_counts_tensor = torch.tensor(
        document_scale_counts,
        dtype=torch.int64,
        device=device,
    )
    relative_epsilon = torch.tensor(
        tuple(document.relative_epsilon for document in documents),
        dtype=torch.float32,
        device=device,
    )
    return SparseMultiLODBatch(
        scales=tuple(packed_scales),
        document_rms=torch.stack(
            tuple(document.document_rms for document in documents)
        ),
        ground_truth_scale_squared_sums=ground_truth_squared_sums,
        ground_truth_scale_valid_counts=ground_truth_valid_counts,
        relative_epsilon=relative_epsilon,
        document_scale_capacities_tensor=torch.tensor(
            tuple(tuple(
                document.scales[scale].capacity
                if scale < len(document.scales) else 0
                for scale in range(scale_count)
            ) for document in documents),
            dtype=torch.int64,
            device=device,
        ),
        document_scale_counts_tensor=document_scale_counts_tensor,
        field_geometry_values=torch.tensor(tuple(
            (
                document.layout.height,
                document.layout.width,
                document.layout.levels,
                document.layout.cells_per_brick,
                len(document.scales),
            )
            for document in documents
        ), dtype=torch.float32, device=device),
        coefficient_layout_geometry=torch.tensor(tuple(
            (
                document.layout.height,
                document.layout.width,
                document.layout.levels,
                document.layout.cells_per_brick,
                document.layout.channels,
            )
            for document in documents
        ), dtype=torch.int64, device=device),
        log_relative_epsilon=relative_epsilon.log(),
    )


def sparse_multilod_batch_from_packed_haar(
    coefficients: PackedSparseHaarCoefficients,
    *,
    maximum_scale_count: int,
) -> SparseMultiLODBatch:
    """Lower the flat analytic publication through scale-local tensor views.

    No coefficient row or geometry value is copied. The Python tuple has one
    entry per admitted scale, never one entry per document or logical row.
    """

    if maximum_scale_count <= 0:
        raise ValueError("sparse lowering requires an admitted scale")
    if maximum_scale_count > len(coefficients.scale_ranges):
        raise ValueError("sparse lowering exceeds the published scale program")
    scale_count = maximum_scale_count
    scales = tuple(
        PackedSparseCoefficientScale(
            values=view.values,
            ordinals=view.ordinals,
            valid_counts=view.valid_counts,
            significant=view.significant,
            successor_masks=view.successor_masks,
            document_offsets=view.document_offsets,
            document_capacities=view.document_capacities,
        )
        for view in (
            coefficients.scale_view(scale) for scale in range(scale_count)
        )
    )
    scale_counts = coefficients.document_scale_counts.clamp_max(scale_count)
    field_geometry = coefficients.field_geometry
    if scale_count != coefficients.scale_capacities.shape[1]:
        field_geometry = torch.cat(
            (field_geometry[:, :4], scale_counts[:, None]), dim=1
        )
    return SparseMultiLODBatch(
        scales=scales,
        document_rms=coefficients.document_rms,
        ground_truth_scale_squared_sums=(
            coefficients.ground_truth_scale_squared_sums[:, :scale_count]
        ),
        ground_truth_scale_valid_counts=(
            coefficients.ground_truth_scale_valid_counts[:, :scale_count]
        ),
        relative_epsilon=coefficients.log_relative_epsilon.exp(),
        document_scale_capacities_tensor=(
            coefficients.scale_capacities[:, :scale_count]
        ),
        document_scale_counts_tensor=scale_counts,
        field_geometry_values=field_geometry,
        coefficient_layout_geometry=coefficients.coefficient_layout_geometry,
        log_relative_epsilon=coefficients.log_relative_epsilon,
    )


def _sparse_sequence_layout(
    scale_document_offsets: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Map scale-major row storage to document-major causal positions."""

    counts_by_scale = torch.stack(
        tuple(offsets.diff().to(torch.int64) for offsets in scale_document_offsets)
    )
    document_counts = counts_by_scale.sum(dim=0)
    content_document_offsets = torch.cat(
        (document_counts.new_zeros(1), document_counts.cumsum(0))
    )
    scale_prefix_counts = counts_by_scale.cumsum(dim=0) - counts_by_scale
    document_count = document_counts.shape[0]
    document_range = torch.arange(
        document_count,
        dtype=torch.int64,
        device=document_counts.device,
    )
    scale_sequence_indices = []
    for scale, offsets in enumerate(scale_document_offsets):
        counts = counts_by_scale[scale]
        document_ids = torch.repeat_interleave(document_range, counts)
        local_ordinals = torch.arange(
            document_ids.shape[0],
            dtype=torch.int64,
            device=offsets.device,
        ) - torch.repeat_interleave(offsets[:-1], counts)
        scale_sequence_indices.append(
            content_document_offsets.index_select(0, document_ids)
            + scale_prefix_counts[scale].index_select(0, document_ids)
            + local_ordinals
        )
    return content_document_offsets, tuple(scale_sequence_indices)


def _reorder_scale_major(
    values: tuple[torch.Tensor, ...],
    scale_sequence_indices: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Reorder equally typed scale rows without padding or a dense mask."""

    scale_major = torch.cat(values)
    return scale_major.new_empty(scale_major.shape).index_copy(
        0,
        torch.cat(scale_sequence_indices),
        scale_major,
    )


def prepare_sparse_coefficient_tokens(
    coefficients: SparseMultiLODBatch,
    *,
    scale_normalization_fractional_bits: int,
    layout: SparseCoefficientTokenLayout | None = None,
) -> SparseCoefficientTokenBatch:
    """Frame physical rows without grouping or padding coefficient bricks."""

    device = coefficients.document_rms.device
    scale_offsets = tuple(
        scale.document_offsets for scale in coefficients.scales
    )
    if layout is None:
        scale_input_scales = []
        document_scale_input_scales = []
        for scale, rows in enumerate(coefficients.scales):
            counts = rows.document_offsets.diff().to(torch.int64)
            document_ids = torch.repeat_interleave(
                torch.arange(
                    coefficients.document_count,
                    dtype=torch.int64,
                    device=device,
                ),
                counts,
                output_size=rows.row_count,
            )
            square_sums = coefficients.ground_truth_scale_squared_sums[
                :, scale
            ]
            valid_sums = coefficients.ground_truth_scale_valid_counts[
                :, scale
            ].to(square_sums.dtype)
            reciprocal_rms = (
                square_sums / valid_sums.clamp_min(1.0)
            ).sqrt().clamp_min(
                torch.finfo(square_sums.dtype).tiny
            ).reciprocal()
            reciprocal_rms = torch.where(
                valid_sums.gt(0),
                reciprocal_rms,
                torch.ones_like(reciprocal_rms),
            )
            quantization = 1 << scale_normalization_fractional_bits
            reciprocal_rms = torch.exp2(
                torch.round(reciprocal_rms.log2() * quantization)
                / quantization
            )
            scale_input_scales.append(
                reciprocal_rms.index_select(0, document_ids)[:, None]
            )
            document_scale_input_scales.append(reciprocal_rms)
        content_document_offsets, scale_sequence_indices = (
            _sparse_sequence_layout(scale_offsets)
        )
        document_scale_input_scales_tensor = torch.stack(
            tuple(document_scale_input_scales), dim=1
        )
        scale_ids = tuple(
            torch.full(
                (rows.row_count,),
                scale,
                dtype=torch.int64,
                device=device,
            )
            for scale, rows in enumerate(coefficients.scales)
        )
        sequence_scale_ids = _reorder_scale_major(
            scale_ids, scale_sequence_indices
        )
        sequence_ordinals = _reorder_scale_major(
            tuple(scale.ordinals for scale in coefficients.scales),
            scale_sequence_indices,
        )
    else:
        content_document_offsets = layout.content_document_offsets
        scale_sequence_indices = layout.scale_sequence_indices
        scale_input_scales = list(layout.scale_input_scales)
        document_scale_input_scales_tensor = (
            layout.document_scale_input_scales
        )
        sequence_scale_ids = layout.sequence_scale_ids
        sequence_ordinals = layout.sequence_ordinals
    return SparseCoefficientTokenBatch(
        scale_values=tuple(scale.values for scale in coefficients.scales),
        scale_ordinals=tuple(scale.ordinals for scale in coefficients.scales),
        scale_successor_masks=tuple(
            scale.successor_masks for scale in coefficients.scales
        ),
        scale_significant=tuple(
            scale.significant for scale in coefficients.scales
        ),
        scale_input_scales=tuple(scale_input_scales),
        document_scale_input_scales=document_scale_input_scales_tensor,
        scale_document_offsets=scale_offsets,
        content_document_offsets=content_document_offsets,
        scale_sequence_indices=scale_sequence_indices,
        sequence_index_base=0,
        sequence_scale_ids=sequence_scale_ids,
        sequence_ordinals=sequence_ordinals,
        document_scale_counts=coefficients.document_scale_counts_tensor,
    )


def sparse_tree_route_from_coefficients(
    coefficients: SparseMultiLODBatch,
) -> SparseTreeRoute:
    """Discard stored addresses while retaining the exact causal tree program."""

    return SparseTreeRoute(
        scale_successor_masks=tuple(
            rows.successor_masks for rows in coefficients.scales
        ),
        scale_document_offsets=tuple(
            rows.document_offsets for rows in coefficients.scales
        ),
        root_capacities=coefficients.document_scale_capacities_tensor[:, 0],
    )


def expand_sparse_tree_route(
    route: SparseTreeRoute,
) -> tuple[torch.Tensor, ...]:
    """Recover every scale-local ordinal using work proportional to rows.

    Approximation roots are the compact coarsest brick range. Their low mask
    bit selects the corresponding first-detail brick. Every later mask uses
    the ordinary ordered four-child Morton law.
    """

    device = route.scale_successor_masks[0].device
    root_row_count = route.scale_successor_masks[0].shape[0]
    root_counts = route.root_capacities.to(torch.int64)
    root_documents = torch.repeat_interleave(
        torch.arange(
            root_counts.shape[0], dtype=torch.int64, device=device
        ),
        root_counts,
        output_size=root_row_count,
    )
    root_offsets = torch.cat((
        root_counts.new_zeros(1),
        root_counts.cumsum(0),
    ))
    ordinals = torch.arange(
        root_row_count, dtype=torch.int64, device=device
    ) - root_offsets[:-1].index_select(0, root_documents)
    expanded_by_scale = []
    for scale, masks in enumerate(route.scale_successor_masks):
        expanded_by_scale.append(ordinals)
        if scale + 1 == len(route.scale_successor_masks):
            continue
        if scale == 0:
            ordinals = ordinals[masks.bitwise_and(1).ne(0)]
        else:
            slots = torch.arange(4, dtype=torch.int64, device=device)
            live = (
                masks[:, None]
                .bitwise_and(torch.ones_like(slots)[None, :] << slots)
                .ne(0)
            )
            ordinals = (ordinals[:, None] * 4 + slots[None, :])[live]
    return tuple(expanded_by_scale)


def prepare_sparse_tree_execution(
    route: SparseTreeRoute,
) -> SparseTreeExecution:
    """Expand one exact route directly into a compact transformer layout."""

    scale_ordinals = expand_sparse_tree_route(route)
    device = scale_ordinals[0].device
    content_document_offsets, scale_sequence_indices = (
        _sparse_sequence_layout(route.scale_document_offsets)
    )
    scale_ids = tuple(
        torch.full(
            (ordinals.shape[0],),
            scale,
            dtype=torch.int64,
            device=device,
        )
        for scale, ordinals in enumerate(scale_ordinals)
    )
    return SparseTreeExecution(
        scale_ordinals=scale_ordinals,
        scale_document_offsets=route.scale_document_offsets,
        content_document_offsets=content_document_offsets,
        scale_sequence_indices=scale_sequence_indices,
        sequence_index_base=0,
        sequence_scale_ids=_reorder_scale_major(
            scale_ids,
            scale_sequence_indices,
        ),
        sequence_ordinals=_reorder_scale_major(
            scale_ordinals,
            scale_sequence_indices,
        ),
    )


__all__ = [
    "PackedSparseCoefficientScale",
    "SparseCoefficientRows",
    "SparseCoefficientTokenBatch",
    "SparseCoefficientTokenLayout",
    "SparseMultiLODBatch",
    "SparseMultiLODDocument",
    "SparseTreeRoute",
    "SparseTreeExecution",
    "expand_sparse_tree_route",
    "pack_sparse_multilod_documents",
    "prepare_sparse_coefficient_tokens",
    "prepare_sparse_tree_execution",
    "sparse_multilod_batch_from_packed_haar",
    "sparse_row_valid_counts",
    "sparse_tree_route_from_coefficients",
]
