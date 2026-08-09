"""Batched sparse coefficient topology with no dense spatial operand.

Procedural sources publish sorted Morton-cell coefficient tiles directly.  The
analyzer groups those cells into physical rows and closes the epsilon-support
tree using only retained row addresses.  Image geometry and dense scale
capacity remain Python integers; neither is ever used as a tensor extent.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch

from .coefficients import CoefficientLayout
from .sparse_multilod import SparseCoefficientRows, SparseMultiLODDocument


@dataclass(frozen=True, slots=True)
class SparseCoefficientQuery:
    """One bounded request for source-owned coefficient cells at one scale."""

    document_index: int
    scale: int
    height: int
    width: int
    channels: int
    values_per_cell: int
    cell_count: int
    maximum_tile_cells: int


@dataclass(frozen=True, slots=True)
class SparseCoefficientTile:
    """Sorted unique Morton cell ranks and their coefficient vectors."""

    document_index: int
    scale: int
    morton_ranks: torch.Tensor
    values: torch.Tensor


SparseCoefficientOracle = Callable[
    [tuple[SparseCoefficientQuery, ...]],
    Iterable[SparseCoefficientTile],
]


@dataclass(slots=True)
class _ScaleCandidates:
    values: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    capacity: int
    cell_count: int
    values_per_cell: int


def _scale_geometry(
    layout: CoefficientLayout,
    scale: int,
) -> tuple[int, int, int]:
    divisor = (
        1 << layout.levels
        if scale == 0
        else 1 << (layout.levels - scale + 1)
    )
    height = -(-layout.height // divisor)
    width = -(-layout.width // divisor)
    return height, width, height * width


def _empty_cells(
    reference: torch.Tensor,
    values_per_cell: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(0, dtype=torch.int64, device=reference.device),
        reference.new_empty(0, values_per_cell),
    )


def _collect_batch_cells(
    oracle: SparseCoefficientOracle,
    queries: tuple[SparseCoefficientQuery, ...],
    references: tuple[torch.Tensor, ...],
) -> dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]]:
    """Consume one source batch with one final copy per document and scale."""

    query_by_key = {
        (query.document_index, query.scale): query for query in queries
    }
    rank_tiles = {key: [] for key in query_by_key}
    value_tiles = {key: [] for key in query_by_key}
    for tile in oracle(queries):
        key = (tile.document_index, tile.scale)
        query = query_by_key.get(key)
        if query is None:
            raise ValueError("sparse coefficient oracle returned an unknown query")
        reference = references[tile.document_index]
        ranks = tile.morton_ranks
        values = tile.values
        if ranks.ndim != 1 or values.shape != (
            ranks.shape[0],
            query.values_per_cell,
        ):
            raise ValueError("sparse coefficient oracle returned invalid geometry")
        if ranks.dtype != torch.int64 or ranks.device != reference.device:
            raise ValueError("sparse coefficient ranks must be device-local int64")
        if values.device != reference.device or values.dtype != reference.dtype:
            raise ValueError("sparse coefficient values disagree with the reference")
        if ranks.shape[0] > query.maximum_tile_cells:
            raise MemoryError("sparse coefficient oracle exceeded its tile bound")
        rank_tiles[key].append(ranks)
        value_tiles[key].append(values)
    collected = {}
    for key, query in query_by_key.items():
        ranks = rank_tiles[key]
        values = value_tiles[key]
        if not ranks:
            collected[key] = _empty_cells(
                references[query.document_index],
                query.values_per_cell,
            )
        else:
            collected[key] = (
                ranks[0] if len(ranks) == 1 else torch.cat(ranks),
                values[0] if len(values) == 1 else torch.cat(values),
            )
    return collected


def _pack_scale_candidates(
    ranks: torch.Tensor,
    values: torch.Tensor,
    *,
    layout: CoefficientLayout,
    scale: int,
    cell_count: int,
    absolute_epsilon: torch.Tensor,
) -> _ScaleCandidates:
    cells_per_row = layout.cells_per_brick
    values_per_cell = values.shape[1]
    capacity = -(-cell_count // cells_per_row)
    row_width = cells_per_row * values_per_cell
    if not ranks.shape[0]:
        return _ScaleCandidates(
            values=values.new_empty(0, row_width),
            ordinals=ranks,
            valid_counts=torch.empty(
                0, dtype=torch.int32, device=ranks.device
            ),
            significant=torch.empty(
                0, dtype=torch.bool, device=ranks.device
            ),
            capacity=capacity,
            cell_count=cell_count,
            values_per_cell=values_per_cell,
        )

    cell_rows = torch.div(ranks, cells_per_row, rounding_mode="floor")
    row_starts = torch.ones_like(cell_rows, dtype=torch.bool)
    row_starts[1:] = cell_rows[1:].ne(cell_rows[:-1])
    ordinals = cell_rows[row_starts]
    row_indices = row_starts.cumsum(0).sub(1)
    cells = ranks.remainder(cells_per_row)
    if scale == 0:
        packed = values.new_zeros(
            ordinals.shape[0], layout.channels, cells_per_row
        )
        packed[row_indices, :, cells] = values
    else:
        packed = values.new_zeros(
            ordinals.shape[0], 3, layout.channels, cells_per_row
        )
        packed[row_indices, :, :, cells] = values.reshape(
            values.shape[0], 3, layout.channels
        )
    valid_cells = (
        cell_count - ordinals * cells_per_row
    ).clamp(min=0, max=cells_per_row)
    return _ScaleCandidates(
        values=packed.reshape(ordinals.shape[0], -1),
        ordinals=ordinals,
        valid_counts=(valid_cells * values_per_cell).to(torch.int32),
        significant=packed.abs().flatten(1).amax(1).gt(absolute_epsilon),
        capacity=capacity,
        cell_count=cell_count,
        values_per_cell=values_per_cell,
    )


def _deduplicate_monotonic(values: torch.Tensor) -> torch.Tensor:
    if values.shape[0] < 2:
        return values
    starts = torch.ones_like(values, dtype=torch.bool)
    starts[1:] = values[1:].ne(values[:-1])
    return values[starts]


def _sorted_union(
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """Merge two sorted unique vectors without concat/sort/unique compaction."""

    if not left.shape[0]:
        return right
    if not right.shape[0]:
        return left
    positions = torch.searchsorted(left, right)
    clamped = positions.clamp(max=left.shape[0] - 1)
    missing = right[left.index_select(0, clamped).ne(right)]
    if not missing.shape[0]:
        return left
    result = left.new_empty(left.shape[0] + missing.shape[0])
    left_positions = (
        torch.arange(left.shape[0], device=left.device)
        + torch.searchsorted(missing, left)
    )
    missing_positions = (
        torch.arange(missing.shape[0], device=left.device)
        + torch.searchsorted(left, missing)
    )
    result.index_copy_(0, left_positions, left)
    result.index_copy_(0, missing_positions, missing)
    return result


def _successor_masks(
    retained: torch.Tensor,
    child_ordinals: torch.Tensor | None,
    *,
    approximation: bool,
) -> torch.Tensor:
    masks = torch.zeros(
        retained.shape[0], dtype=torch.int64, device=retained.device
    )
    if child_ordinals is None or not child_ordinals.shape[0]:
        return masks.to(torch.uint8)
    parents = (
        child_ordinals
        if approximation
        else child_ordinals.bitwise_right_shift(2)
    )
    bits = (
        torch.ones_like(child_ordinals)
        if approximation
        else torch.ones_like(child_ordinals).bitwise_left_shift(
            child_ordinals.bitwise_and(3)
        )
    )
    positions = torch.searchsorted(retained, parents)
    masks.index_add_(0, positions, bits)
    return masks.to(torch.uint8)


def _retain_scale_rows(
    candidate: _ScaleCandidates,
    child_ordinals: torch.Tensor | None,
    *,
    approximation: bool,
) -> SparseCoefficientRows:
    direct = candidate.ordinals[candidate.significant]
    required = (
        candidate.ordinals.new_empty(0)
        if child_ordinals is None
        else (
            child_ordinals
            if approximation
            else _deduplicate_monotonic(
                child_ordinals.bitwise_right_shift(2)
            )
        )
    )
    retained = _sorted_union(direct, required)
    values = candidate.values.new_zeros(
        retained.shape[0], candidate.values.shape[1]
    )
    valid_counts = (
        candidate.cell_count
        - retained * (candidate.values.shape[1] // candidate.values_per_cell)
    ).clamp(
        min=0,
        max=(candidate.values.shape[1] // candidate.values_per_cell),
    ).mul(candidate.values_per_cell).to(torch.int32)
    significant = torch.zeros(
        retained.shape[0], dtype=torch.bool, device=retained.device
    )
    if candidate.ordinals.shape[0] and retained.shape[0]:
        positions = torch.searchsorted(candidate.ordinals, retained)
        clamped = positions.clamp(max=candidate.ordinals.shape[0] - 1)
        matched = candidate.ordinals.index_select(0, clamped).eq(retained)
        sources = clamped[matched]
        values[matched] = candidate.values.index_select(0, sources)
        valid_counts[matched] = candidate.valid_counts.index_select(0, sources)
        significant[matched] = candidate.significant.index_select(0, sources)
    return SparseCoefficientRows(
        values=values,
        ordinals=retained,
        valid_counts=valid_counts,
        significant=significant,
        successor_masks=_successor_masks(
            retained,
            child_ordinals,
            approximation=approximation,
        ),
        capacity=candidate.capacity,
    )


def _document_from_collected_cells(
    collected: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]],
    *,
    document_index: int,
    layout: CoefficientLayout,
    relative_epsilon: float,
    reference: torch.Tensor,
    source_parameters: object,
) -> SparseMultiLODDocument:
    scale_cells = []
    squared_sums = []
    valid_scalar_counts = []
    for scale in range(layout.levels + 1):
        _height, _width, cell_count = _scale_geometry(layout, scale)
        values_per_cell = layout.channels if scale == 0 else 3 * layout.channels
        ranks, values = collected[(document_index, scale)]
        scale_cells.append((ranks, values, cell_count))
        squared_sums.append(values.float().square().sum())
        valid_scalar_counts.append(cell_count * values_per_cell)

    energy = torch.stack(squared_sums).sum()
    document_rms = (
        energy / (layout.height * layout.width * layout.channels)
    ).sqrt()
    absolute_epsilon = document_rms * relative_epsilon
    candidates = tuple(
        _pack_scale_candidates(
            ranks,
            values,
            layout=layout,
            scale=scale,
            cell_count=cell_count,
            absolute_epsilon=absolute_epsilon,
        )
        for scale, (ranks, values, cell_count) in enumerate(scale_cells)
    )
    retained: list[SparseCoefficientRows | None] = [None] * len(candidates)
    child_ordinals = None
    for scale in reversed(range(1, len(candidates))):
        rows = _retain_scale_rows(
            candidates[scale],
            child_ordinals,
            approximation=False,
        )
        retained[scale] = rows
        child_ordinals = rows.ordinals
    retained[0] = _retain_scale_rows(
        candidates[0],
        child_ordinals,
        approximation=True,
    )
    return SparseMultiLODDocument(
        layout=layout,
        scales=tuple(retained),
        ground_truth_scale_squared_sums=torch.stack(squared_sums),
        ground_truth_scale_valid_counts=torch.tensor(
            valid_scalar_counts,
            dtype=torch.int64,
            device=reference.device,
        ),
        document_rms=document_rms,
        relative_epsilon=relative_epsilon,
        source_parameters=source_parameters,
    )


def analyze_sparse_topological_coefficient_batch(
    oracle: SparseCoefficientOracle,
    *,
    layouts: tuple[CoefficientLayout, ...],
    relative_epsilons: tuple[float, ...],
    maximum_tile_cells: int,
    references: tuple[torch.Tensor, ...],
    source_parameters: tuple[object, ...] | None = None,
) -> tuple[SparseMultiLODDocument, ...]:
    """Build a document batch from one source-owned coefficient publication.

    The oracle publishes only explicit nonzero coefficient cells. Missing cells
    are exact zeros. One call receives every document/scale query and may batch
    source evaluation accordingly. Dense capacities remain Python geometry.
    """

    document_count = len(layouts)
    if (
        not document_count
        or len(relative_epsilons) != document_count
        or len(references) != document_count
    ):
        raise ValueError("sparse topological batch operands disagree")
    parameters = (
        (None,) * document_count
        if source_parameters is None
        else source_parameters
    )
    if len(parameters) != document_count:
        raise ValueError("sparse topological source parameters disagree")
    if any(layout.transform != "haar" for layout in layouts):
        raise ValueError("sparse topological coefficients currently require Haar")
    if any(reference.shape != () for reference in references):
        raise ValueError("sparse coefficient reference must be a scalar tensor")
    if maximum_tile_cells <= 0:
        raise ValueError("sparse coefficient tile bound must be positive")

    queries = tuple(
        SparseCoefficientQuery(
            document_index=document_index,
            scale=scale,
            height=_scale_geometry(layout, scale)[0],
            width=_scale_geometry(layout, scale)[1],
            channels=layout.channels,
            values_per_cell=(
                layout.channels if scale == 0 else 3 * layout.channels
            ),
            cell_count=_scale_geometry(layout, scale)[2],
            maximum_tile_cells=maximum_tile_cells,
        )
        for document_index, layout in enumerate(layouts)
        for scale in range(layout.levels + 1)
    )
    collected = _collect_batch_cells(oracle, queries, references)
    return tuple(
        _document_from_collected_cells(
            collected,
            document_index=document_index,
            layout=layout,
            relative_epsilon=relative_epsilons[document_index],
            reference=references[document_index],
            source_parameters=parameters[document_index],
        )
        for document_index, layout in enumerate(layouts)
    )


def analyze_sparse_topological_coefficients(
    oracle: SparseCoefficientOracle,
    *,
    layout: CoefficientLayout,
    relative_epsilon: float,
    maximum_tile_cells: int,
    reference: torch.Tensor,
    source_parameters: object = None,
) -> SparseMultiLODDocument:
    """Single-document convenience over the same batched coefficient ABI."""

    return analyze_sparse_topological_coefficient_batch(
        oracle,
        layouts=(layout,),
        relative_epsilons=(relative_epsilon,),
        maximum_tile_cells=maximum_tile_cells,
        references=(reference,),
        source_parameters=(source_parameters,),
    )[0]


__all__ = [
    "SparseCoefficientOracle",
    "SparseCoefficientQuery",
    "SparseCoefficientTile",
    "analyze_sparse_topological_coefficient_batch",
    "analyze_sparse_topological_coefficients",
]
