"""Row-sparse multi-scale, multi-LOD coefficient documents.

The finest addressable coefficient grid is geometry, not storage. A document
contains only approximation rows and ancestor-closed detail rows. Every
detail row names its scale-local Morton row ordinal and carries the four-bit
mask of child rows at the next finer scale. Absence therefore consumes no
coefficient row and no validity-mask element.
"""

from dataclasses import dataclass, replace as dataclass_replace
from typing import NamedTuple

import torch

from .sparse_tree_compaction import stable_sparse_successor_capacity

from .coefficients import CoefficientLayout


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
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

@dataclass(frozen=True, slots=True)
class PackedSparseCoefficientScale:
    """One scale packed across unrelated ragged documents."""

    values: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    document_offsets: torch.Tensor
    document_row_counts: tuple[int, ...]
    document_capacities: tuple[int, ...]

    @property
    def row_count(self) -> int:
        return self.values.shape[0]


@dataclass(frozen=True, slots=True)
class SparseMultiLODBatch:
    """Packed sparse coefficient trees with no dense coefficient dimension."""

    scales: tuple[PackedSparseCoefficientScale, ...]
    layouts: tuple[CoefficientLayout, ...]
    document_rms: torch.Tensor
    ground_truth_scale_squared_sums: torch.Tensor
    ground_truth_scale_valid_counts: torch.Tensor
    relative_epsilon: float
    source_parameters: tuple[object, ...]
    document_scale_counts: tuple[int, ...]

    @property
    def document_count(self) -> int:
        return len(self.layouts)

    @property
    def row_count(self) -> int:
        return sum(scale.row_count for scale in self.scales)

    def document_row_counts(self) -> tuple[int, ...]:
        counts = [0] * self.document_count
        for scale in self.scales:
            for document, count in enumerate(scale.document_row_counts):
                counts[document] += count
        return tuple(counts)

    def document_scale_row_counts(self) -> tuple[tuple[int, ...], ...]:
        """Return ragged storage counts without a document-by-capacity mask."""

        scale_counts = tuple(
            scale.document_row_counts
            for scale in self.scales
        )
        return tuple(
            tuple(scale[document] for scale in scale_counts)
            for document in range(self.document_count)
        )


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

@dataclass(frozen=True, slots=True)
class SparseCoefficientTokenLayout:
    """Canonical sampler-owned causal layout and scale normalization."""

    content_document_offsets: torch.Tensor
    scale_sequence_indices: tuple[torch.Tensor, ...]
    scale_input_scales: tuple[torch.Tensor, ...]
    document_scale_input_scales: torch.Tensor
    sequence_scale_ids: torch.Tensor
    sequence_ordinals: torch.Tensor


@dataclass(frozen=True, slots=True)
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
    document_scale_counts: tuple[int, ...]

    @property
    def row_count(self) -> int:
        return sum(values.shape[0] for values in self.scale_ordinals)


@dataclass(frozen=True, slots=True)
class SparseTreeRoute:
    """Exact breadth-first successor operands with no stored child addresses."""

    scale_successor_masks: tuple[torch.Tensor, ...]
    scale_document_offsets: tuple[torch.Tensor, ...]
    root_capacities: torch.Tensor
    scale_active_row_counts: tuple[torch.Tensor, ...] = ()
    scale_overflow_counts: tuple[torch.Tensor, ...] = ()


@dataclass(frozen=True, slots=True)
class SparseTreeExecution:
    """Expanded row addresses and packed causal sequence geometry."""

    scale_ordinals: tuple[torch.Tensor, ...]
    scale_document_offsets: tuple[torch.Tensor, ...]
    content_document_offsets: torch.Tensor
    scale_sequence_indices: tuple[torch.Tensor, ...]
    sequence_index_base: int
    sequence_scale_ids: torch.Tensor
    sequence_ordinals: torch.Tensor
    scale_active_row_counts: tuple[torch.Tensor, ...] = ()
    sequence_active: torch.Tensor | None = None


class SparseTreeRouteSample(NamedTuple):
    """Executed mixed policy plus supervision at every visited operand."""

    route: SparseTreeRoute
    scale_ordinals: tuple[torch.Tensor, ...]
    successor_logits: torch.Tensor
    successor_targets: torch.Tensor
    successor_active: torch.Tensor


@dataclass(frozen=True, slots=True)
class SparseTreeTraversalState:
    """Model-independent breadth-first frontier over sparse geometry."""

    document_scale_capacities: torch.Tensor
    root_capacities: torch.Tensor
    scale: int
    scale_count: int
    ordinals: torch.Tensor
    document_ids: torch.Tensor
    document_row_counts: torch.Tensor
    row_count: torch.Tensor
    scale_row_capacities: tuple[int, ...]
    overflow_count: torch.Tensor


@dataclass(frozen=True, slots=True)
class SparseTreeTraversalScale:
    """One selected scale emitted by model-independent tree traversal."""

    scale: int
    ordinals: torch.Tensor
    successor_masks: torch.Tensor
    document_offsets: torch.Tensor
    active_row_count: torch.Tensor
    overflow_count: torch.Tensor


def begin_sparse_tree_traversal(
    document_scale_capacities: torch.Tensor,
    scale_row_capacities: tuple[int, ...] | None = None,
) -> SparseTreeTraversalState:
    """Open root rows using geometry alone, without a routing model."""

    capacities = document_scale_capacities.to(dtype=torch.int64)
    root_capacities = capacities[:, 0].contiguous()
    document_ids = torch.repeat_interleave(
        torch.arange(
            capacities.shape[0],
            dtype=torch.int64,
            device=capacities.device,
        ),
        root_capacities,
    )
    offsets = torch.cat((
        root_capacities.new_zeros(1),
        root_capacities.cumsum(0),
    ))
    ordinals = torch.arange(
        document_ids.shape[0],
        dtype=torch.int64,
        device=capacities.device,
    ) - offsets[:-1].index_select(0, document_ids)
    if scale_row_capacities is None:
        scale_row_capacities = (ordinals.shape[0],) + tuple(
            ordinals.shape[0] * (4 ** max(scale - 1, 0))
            for scale in range(1, capacities.shape[1])
        )
    if len(scale_row_capacities) != capacities.shape[1]:
        raise ValueError("one sparse route capacity is required per scale")
    if scale_row_capacities[0] != ordinals.shape[0]:
        raise ValueError("root route capacity must equal its geometry rows")
    return SparseTreeTraversalState(
        document_scale_capacities=capacities,
        root_capacities=root_capacities,
        scale=0,
        scale_count=capacities.shape[1],
        ordinals=ordinals,
        document_ids=document_ids,
        document_row_counts=root_capacities,
        row_count=root_capacities.sum().reshape(1),
        scale_row_capacities=scale_row_capacities,
        overflow_count=root_capacities.new_zeros(1),
    )


def advance_sparse_tree_traversal(
    state: SparseTreeTraversalState,
    masks: torch.Tensor,
) -> tuple[SparseTreeTraversalScale, SparseTreeTraversalState]:
    """Apply explicit successor masks without predicting or repairing them."""

    scale = state.scale
    active = torch.arange(
        state.ordinals.shape[0],
        dtype=torch.int64,
        device=state.ordinals.device,
    ).lt(state.row_count)
    offsets = torch.cat((
        state.document_row_counts.new_zeros(1),
        state.document_row_counts.cumsum(0),
    ))
    if scale + 1 == state.scale_count:
        masks = torch.zeros_like(masks)
    else:
        child_capacities = state.document_scale_capacities[
            :, scale + 1
        ].index_select(0, state.document_ids)
        if scale == 0:
            masks = masks.bitwise_and(1).bitwise_and(
                state.ordinals.lt(child_capacities).to(masks.dtype)
            )
        else:
            slots = torch.arange(
                4,
                dtype=torch.int64,
                device=state.ordinals.device,
            )
            child_ordinals = state.ordinals[:, None] * 4 + slots[None, :]
            geometry_mask = (
                child_ordinals.lt(child_capacities[:, None]).to(torch.int64)
                << slots[None, :]
            ).sum(dim=-1).to(masks.dtype)
            masks = masks.bitwise_and(geometry_mask)
    masks = torch.where(active, masks, torch.zeros_like(masks))
    if scale + 1 == state.scale_count:
        decoded = SparseTreeTraversalScale(
            scale=scale,
            ordinals=state.ordinals,
            successor_masks=masks,
            document_offsets=offsets,
            active_row_count=state.row_count,
            overflow_count=state.overflow_count.new_zeros(1),
        )
        return decoded, dataclass_replace(state, scale=scale + 1)
    if state.ordinals.is_cuda:
        (
            next_ordinals_capacity,
            next_document_ids_capacity,
            next_counts,
            next_row_count_device,
            overflow_count,
        ) = stable_sparse_successor_capacity(
            state.ordinals,
            state.document_ids,
            state.document_row_counts,
            state.row_count,
            masks,
            scale == 0,
            state.scale_row_capacities[scale + 1],
        )
        next_ordinals = next_ordinals_capacity
        next_document_ids = next_document_ids_capacity
    elif scale == 0:
        live = masks.bitwise_and(1).ne(0)
        live_indices = torch.where(live)[0]
        next_ordinals = state.ordinals.index_select(0, live_indices)
        next_document_ids = state.document_ids.index_select(0, live_indices)
        children_per_parent = live.to(torch.int64)
    else:
        slots = torch.arange(
            4,
            dtype=torch.int64,
            device=state.ordinals.device,
        )
        live = masks[:, None].bitwise_and(
            torch.ones_like(slots)[None, :] << slots
        ).ne(0)
        live_indices = torch.where(live.reshape(-1))[0]
        parent_indices = live_indices.bitwise_right_shift(2)
        next_ordinals = (
            state.ordinals.index_select(0, parent_indices) * 4
            + live_indices.bitwise_and(3)
        )
        next_document_ids = state.document_ids.index_select(0, parent_indices)
        children_per_parent = live.sum(dim=-1).to(torch.int64)
    if not state.ordinals.is_cuda:
        next_counts = torch.zeros_like(state.document_row_counts).index_add(
            0,
            state.document_ids,
            children_per_parent,
        )
        next_row_count_device = next_counts.sum().reshape(1)
        overflow_count = next_row_count_device.new_zeros(1)
    decoded = SparseTreeTraversalScale(
        scale=scale,
        ordinals=state.ordinals,
        successor_masks=masks,
        document_offsets=offsets,
        active_row_count=state.row_count,
        overflow_count=overflow_count,
    )
    return decoded, dataclass_replace(
        state,
        scale=scale + 1,
        ordinals=next_ordinals,
        document_ids=next_document_ids,
        document_row_counts=next_counts,
        row_count=next_row_count_device,
        overflow_count=overflow_count,
    )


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
                document_row_counts=tuple(
                    row.row_count for row in rows
                ),
                document_capacities=tuple(row.capacity for row in rows),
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
    return SparseMultiLODBatch(
        scales=tuple(packed_scales),
        layouts=tuple(document.layout for document in documents),
        document_rms=torch.stack(
            tuple(document.document_rms for document in documents)
        ),
        ground_truth_scale_squared_sums=ground_truth_squared_sums,
        ground_truth_scale_valid_counts=ground_truth_valid_counts,
        relative_epsilon=documents[0].relative_epsilon,
        source_parameters=tuple(
            document.source_parameters for document in documents
        ),
        document_scale_counts=tuple(
            len(document.scales) for document in documents
        ),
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
        document_scale_counts=coefficients.document_scale_counts,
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
        root_capacities=torch.tensor(
            coefficients.scales[0].document_capacities,
            dtype=torch.int64,
            device=coefficients.scales[0].values.device,
        ),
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
    "SparseTreeTraversalScale",
    "SparseTreeTraversalState",
    "advance_sparse_tree_traversal",
    "begin_sparse_tree_traversal",
    "expand_sparse_tree_route",
    "pack_sparse_multilod_documents",
    "prepare_sparse_coefficient_tokens",
    "prepare_sparse_tree_execution",
    "sparse_row_valid_counts",
    "sparse_tree_route_from_coefficients",
]
