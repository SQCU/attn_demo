"""Event-sparse multi-scale, multi-LOD coefficient documents.

The finest addressable coefficient grid is geometry, not storage. A document
contains only approximation rows and ancestor-closed detail events. Every
detail event names its scale-local Morton row ordinal and carries the four-bit
mask of child events at the next finer scale. Absence therefore consumes no
coefficient row and no validity-mask element.
"""

from dataclasses import dataclass

import torch

from .coefficients import CoefficientLayout


@dataclass(frozen=True, slots=True)
class SparseCoefficientRows:
    """Occupied or routing-required rows from one coefficient scale.

    ``valid_counts`` replaces a dense boolean validity tensor. For complete
    dyadic rows it is identically the row width; only a terminal partial row
    can differ. ``significant`` is one event flag, not a mask over the dense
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
    def event_count(self) -> int:
        return self.values.shape[0]


@dataclass(frozen=True, slots=True)
class SparseMultiLODDocument:
    """One exact epsilon-support coefficient tree and its public geometry."""

    layout: CoefficientLayout
    scales: tuple[SparseCoefficientRows, ...]
    document_rms: torch.Tensor
    relative_epsilon: float
    source_parameters: object

    @property
    def event_count(self) -> int:
        return sum(scale.event_count for scale in self.scales)

    @property
    def dense_capacity(self) -> int:
        return sum(scale.capacity for scale in self.scales)


@dataclass(frozen=True, slots=True)
class PackedSparseCoefficientScale:
    """One scale packed across unrelated ragged documents."""

    values: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    document_offsets: torch.Tensor
    document_capacities: tuple[int, ...]

    @property
    def event_count(self) -> int:
        return self.values.shape[0]


@dataclass(frozen=True, slots=True)
class SparseMultiLODBatch:
    """Packed sparse coefficient trees with no dense coefficient dimension."""

    scales: tuple[PackedSparseCoefficientScale, ...]
    layouts: tuple[CoefficientLayout, ...]
    document_rms: torch.Tensor
    relative_epsilon: float
    source_parameters: tuple[object, ...]

    @property
    def document_count(self) -> int:
        return len(self.layouts)

    @property
    def event_count(self) -> int:
        return sum(scale.event_count for scale in self.scales)

    @property
    def dense_capacity(self) -> int:
        return sum(
            sum(scale.document_capacities) for scale in self.scales
        )

    def document_event_counts(self) -> tuple[int, ...]:
        counts = [0] * self.document_count
        for scale in self.scales:
            for document, count in enumerate(
                scale.document_offsets.diff().tolist()
            ):
                counts[document] += int(count)
        return tuple(counts)

    def document_dense_capacities(self) -> tuple[int, ...]:
        return tuple(
            sum(scale.document_capacities[document] for scale in self.scales)
            for document in range(self.document_count)
        )

    def document_scale_event_counts(self) -> tuple[tuple[int, ...], ...]:
        """Return ragged storage counts without a document-by-capacity mask."""

        scale_counts = tuple(
            tuple(int(value) for value in scale.document_offsets.diff())
            for scale in self.scales
        )
        return tuple(
            tuple(scale[document] for scale in scale_counts)
            for document in range(self.document_count)
        )

    def document_scale_capacities(self) -> tuple[tuple[int, ...], ...]:
        """Return geometry-only scale capacities as Python integers."""

        return tuple(
            tuple(
                scale.document_capacities[document]
                for scale in self.scales
            )
            for document in range(self.document_count)
        )


@dataclass(frozen=True, slots=True)
class PackedSparseEmbeddingScale:
    """Occupied model rows assembled from fixed physical Morton bricks.

    ``brick_masks`` has one bounded bit field per emitted embedding row. It is
    not a mask over coefficients or over the scale address space.
    """

    values: torch.Tensor
    ordinals: torch.Tensor
    brick_masks: torch.Tensor
    document_offsets: torch.Tensor
    cells_per_patch: int
    bricks_per_patch: int


@dataclass(frozen=True, slots=True)
class SparseEmbeddingBatch:
    """Model-width rows whose leading dimension remains event sparse."""

    scales: tuple[PackedSparseEmbeddingScale, ...]
    document_count: int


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


def pack_sparse_multilod_documents(
    documents: tuple[SparseMultiLODDocument, ...],
) -> SparseMultiLODBatch:
    """Pack sparse events without padding documents or scale capacities."""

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
            tuple(row.event_count for row in rows),
            dtype=torch.int64,
            device=rows[0].values.device,
        )
        packed_scales.append(
            PackedSparseCoefficientScale(
                values=torch.cat(tuple(row.values for row in rows)),
                ordinals=torch.cat(tuple(row.ordinals for row in rows)),
                valid_counts=torch.cat(
                    tuple(row.valid_counts for row in rows)
                ),
                significant=torch.cat(
                    tuple(row.significant for row in rows)
                ),
                successor_masks=torch.cat(
                    tuple(row.successor_masks for row in rows)
                ),
                document_offsets=torch.cat(
                    (counts.new_zeros(1), counts.cumsum(0))
                ),
                document_capacities=tuple(row.capacity for row in rows),
            )
        )
    return SparseMultiLODBatch(
        scales=tuple(packed_scales),
        layouts=tuple(document.layout for document in documents),
        document_rms=torch.stack(
            tuple(document.document_rms for document in documents)
        ),
        relative_epsilon=documents[0].relative_epsilon,
        source_parameters=tuple(
            document.source_parameters for document in documents
        ),
    )


def _cells_for_scale(cells_per_patch: tuple[int, ...], scale: int) -> int:
    return cells_per_patch[min(scale, len(cells_per_patch) - 1)]


def pack_sparse_embedding_rows(
    coefficients: SparseMultiLODBatch,
    *,
    cells_per_patch: tuple[int, ...],
) -> SparseEmbeddingBatch:
    """Coalesce occupied physical bricks into occupied model rows only.

    Fine scales beyond the configured tuple reuse its last row width, matching
    scale-type weight sharing. Grouping can add bounded zero slots inside an
    emitted model row, but it never emits an unoccupied row or scans a scale's
    dense capacity.
    """

    physical_cells = coefficients.layouts[0].cells_per_brick
    packed = []
    for scale, rows in enumerate(coefficients.scales):
        patch_cells = _cells_for_scale(cells_per_patch, scale)
        if patch_cells % physical_cells:
            raise ValueError(
                "cells_per_patch must be divisible by physical Morton brick "
                "width"
            )
        bricks_per_patch = patch_cells // physical_cells
        if bricks_per_patch > 63:
            raise ValueError(
                "one sparse embedding row supports at most 63 physical "
                "brick slots"
            )
        document_values = []
        document_ordinals = []
        document_masks = []
        document_counts = []
        for document in range(coefficients.document_count):
            start = int(rows.document_offsets[document])
            stop = int(rows.document_offsets[document + 1])
            source_values = rows.values[start:stop]
            source_ordinals = rows.ordinals[start:stop]
            embedding_ordinals, inverse = torch.unique_consecutive(
                source_ordinals // bricks_per_patch,
                return_inverse=True,
            )
            orientation_count = 1 if scale == 0 else 3
            channels = coefficients.layouts[document].channels
            values = source_values.new_zeros(
                embedding_ordinals.shape[0],
                orientation_count,
                channels,
                patch_cells,
            )
            brick_slots = source_ordinals % bricks_per_patch
            destination_base = torch.arange(
                orientation_count * channels * patch_cells,
                dtype=torch.int64,
                device=source_values.device,
            ).reshape(
                orientation_count,
                channels,
                patch_cells,
            )[:, :, :physical_cells].reshape(-1)
            destination = (
                inverse[:, None]
                * (orientation_count * channels * patch_cells)
                + destination_base[None, :]
                + brick_slots[:, None] * physical_cells
            )
            values.view(-1).index_copy_(
                0,
                destination.reshape(-1),
                source_values.reshape(-1),
            )
            masks = torch.zeros(
                embedding_ordinals.shape[0],
                dtype=torch.int64,
                device=source_values.device,
            ).index_add(
                0,
                inverse,
                torch.ones_like(brick_slots) << brick_slots,
            )
            document_values.append(values.reshape(values.shape[0], -1))
            document_ordinals.append(embedding_ordinals)
            document_masks.append(masks)
            document_counts.append(embedding_ordinals.shape[0])
        counts = torch.tensor(
            document_counts,
            dtype=torch.int64,
            device=rows.values.device,
        )
        packed.append(
            PackedSparseEmbeddingScale(
                values=torch.cat(tuple(document_values)),
                ordinals=torch.cat(tuple(document_ordinals)),
                brick_masks=torch.cat(tuple(document_masks)),
                document_offsets=torch.cat(
                    (counts.new_zeros(1), counts.cumsum(0))
                ),
                cells_per_patch=patch_cells,
                bricks_per_patch=bricks_per_patch,
            )
        )
    return SparseEmbeddingBatch(
        scales=tuple(packed),
        document_count=coefficients.document_count,
    )


def implicit_negative_children(
    rows: SparseCoefficientRows,
    *,
    child_capacity: int,
) -> torch.Tensor:
    """Enumerate absent child slots only for visited sparse parents.

    The result is bounded by four times the event count. It never scans or
    masks the unvisited portion of ``child_capacity``.
    """

    return implicit_negative_child_ordinals(
        rows.ordinals,
        rows.successor_masks,
        child_capacity=child_capacity,
    )


def implicit_negative_child_ordinals(
    parent_ordinals: torch.Tensor,
    successor_masks: torch.Tensor,
    *,
    child_capacity: int,
) -> torch.Tensor:
    """Enumerate absent children from packed sparse parent fields."""

    child_slots = torch.arange(
        4,
        dtype=torch.int64,
        device=parent_ordinals.device,
    )
    child_ordinals = parent_ordinals[:, None] * 4 + child_slots[None, :]
    absent = (
        successor_masks[:, None]
        & (torch.ones_like(child_slots)[None, :] << child_slots)
    ).eq(0) & child_ordinals.lt(child_capacity)
    return child_ordinals[absent]


__all__ = [
    "PackedSparseEmbeddingScale",
    "PackedSparseCoefficientScale",
    "SparseCoefficientRows",
    "SparseMultiLODBatch",
    "SparseMultiLODDocument",
    "SparseEmbeddingBatch",
    "implicit_negative_child_ordinals",
    "implicit_negative_children",
    "pack_sparse_multilod_documents",
    "pack_sparse_embedding_rows",
]
