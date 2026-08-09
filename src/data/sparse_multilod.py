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
        return torch.stack(tuple(
            scale.document_row_counts for scale in self.scales
        )).transpose(0, 1)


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
    """One physical coefficient-tree row per DNN content token."""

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
    "SparseCoefficientTokenBatch",
    "SparseCoefficientTokenLayout",
    "SparseMultiLODBatch",
    "SparseTreeRoute",
    "SparseTreeExecution",
    "expand_sparse_tree_route",
    "prepare_sparse_coefficient_tokens",
    "prepare_sparse_tree_execution",
    "sparse_multilod_batch_from_packed_haar",
    "sparse_tree_route_from_coefficients",
]
