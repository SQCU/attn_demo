"""Indexed Morton-tree coefficient storage and bounded frontier loading."""

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
import json
import math
from pathlib import Path
from typing import NamedTuple

import torch

from .coefficients import CoefficientLayout
from .sparse_ordered_lookup import sparse_ordered_lookup
from .sparse_multilod import (
    PackedSparseCoefficientScale,
    SparseCoefficientRows,
    SparseMultiLODBatch,
    SparseMultiLODDocument,
    sparse_row_valid_counts,
)


SPARSE_COEFFICIENT_STORE_FORMAT = "attn_demo_sparse_haar_tree_v5"


@dataclass(slots=True)
class SparseCoefficientPageDirectory:
    """Small Morton range index for one bounded sparse row page."""

    first_ordinal: int
    last_ordinal: int
    row_start: int
    row_count: int


@dataclass(slots=True)
class SparseCoefficientScaleDirectory:
    """One scale's sparse record extent and raw-array locations."""

    row_count: int
    capacity: int
    value_width: int
    squared_sum: float
    valid_scalar_count: int
    ordinals_path: Path
    valid_counts_path: Path
    significant_path: Path
    successor_masks_path: Path
    values_path: Path
    pages: tuple[SparseCoefficientPageDirectory, ...]


@dataclass(slots=True)
class SparseCoefficientStoreHeader:
    """Self-describing geometry whose size grows only with scale count."""

    layout: CoefficientLayout
    document_rms: float
    relative_epsilon: float
    scales: tuple[SparseCoefficientScaleDirectory, ...]
    source_parameters: object


class _MappedSparseCoefficientScale(NamedTuple):
    """Read-only views over one stored sparse scale, never its capacity."""

    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    values: torch.Tensor


def _layout_mapping(layout: CoefficientLayout) -> dict[str, object]:
    return {
        "height": layout.height,
        "width": layout.width,
        "channels": layout.channels,
        "levels": layout.levels,
        "cells_per_brick": layout.cells_per_brick,
        "transform": layout.transform,
    }


def _layout_from_mapping(values: Mapping[str, object]) -> CoefficientLayout:
    return CoefficientLayout(
        height=int(values["height"]),
        width=int(values["width"]),
        channels=int(values["channels"]),
        levels=int(values["levels"]),
        cells_per_brick=int(values["cells_per_brick"]),
        transform=str(values["transform"]),
    )


class SparseCoefficientStoreWriter:
    """Append sparse scale records without ever allocating their capacities."""

    def __init__(
        self,
        destination: Path,
        *,
        layout: CoefficientLayout,
        document_rms: float,
        relative_epsilon: float,
        source_parameters: object = None,
        maximum_page_rows: int = 1024,
    ) -> None:
        destination.mkdir(parents=True, exist_ok=False)
        self.destination = destination
        self.layout = layout
        self.document_rms = document_rms
        self.relative_epsilon = relative_epsilon
        self.source_parameters = source_parameters
        self.maximum_page_rows = maximum_page_rows
        self._scale_counts = [0] * (layout.levels + 1)
        self._scale_capacities = [0] * (layout.levels + 1)
        self._scale_widths = [0] * (layout.levels + 1)
        self._scale_squared_sums = [0.0] * (layout.levels + 1)
        self._scale_valid_scalar_counts = [0] * (layout.levels + 1)
        self._scale_pages: list[list[SparseCoefficientPageDirectory]] = [
            [] for _ in range(layout.levels + 1)
        ]

    def _path(self, scale: int, field: str) -> Path:
        return self.destination / f"scale_{scale:03d}.{field}"

    @staticmethod
    def _append(path: Path, values: torch.Tensor) -> None:
        with path.open("ab") as output:
            values.detach().cpu().contiguous().numpy().tofile(output)

    def append_scale_rows(
        self,
        scale: int,
        rows: SparseCoefficientRows,
    ) -> None:
        """Append one Morton-ordered sparse page for a single scale."""

        if rows.row_count > self.maximum_page_rows:
            for start in range(0, rows.row_count, self.maximum_page_rows):
                stop = min(start + self.maximum_page_rows, rows.row_count)
                self.append_scale_rows(
                    scale,
                    SparseCoefficientRows(
                        values=rows.values[start:stop],
                        ordinals=rows.ordinals[start:stop],
                        valid_counts=rows.valid_counts[start:stop],
                        significant=rows.significant[start:stop],
                        successor_masks=rows.successor_masks[start:stop],
                        capacity=rows.capacity,
                    )
                )
            return

        row_start = self._scale_counts[scale]
        self._append(self._path(scale, "ord.i64"), rows.ordinals.to(torch.int64))
        self._append(
            self._path(scale, "valid.i32"),
            rows.valid_counts.to(torch.int32),
        )
        self._append(
            self._path(scale, "significant.u8"),
            rows.significant.to(torch.uint8),
        )
        self._append(
            self._path(scale, "successor.u8"),
            rows.successor_masks.to(torch.uint8),
        )
        self._append(
            self._path(scale, "values.f32"),
            rows.values.to(torch.float32),
        )
        self._scale_counts[scale] += rows.row_count
        self._scale_capacities[scale] = rows.capacity
        self._scale_widths[scale] = rows.values.shape[-1]
        valid = torch.arange(
            rows.values.shape[-1],
            dtype=torch.int64,
            device=rows.values.device,
        )[None, :].lt(rows.valid_counts.to(torch.int64)[:, None])
        self._scale_squared_sums[scale] += float(
            rows.values.float().square().masked_fill(~valid, 0.0).sum()
        )
        self._scale_valid_scalar_counts[scale] += int(
            rows.valid_counts.to(torch.int64).sum()
        )
        if rows.row_count:
            self._scale_pages[scale].append(
                SparseCoefficientPageDirectory(
                    first_ordinal=int(rows.ordinals[0]),
                    last_ordinal=int(rows.ordinals[-1]),
                    row_start=row_start,
                    row_count=rows.row_count,
                )
            )

    def finalize(self) -> Path:
        """Publish the small scale directory after all pages are durable."""

        self._rewrite_successor_masks()
        manifest = {
            "format": SPARSE_COEFFICIENT_STORE_FORMAT,
            "layout": _layout_mapping(self.layout),
            "document_rms": self.document_rms,
            "relative_epsilon": self.relative_epsilon,
            "source_parameters": _jsonable(self.source_parameters),
            "scales": [
                {
                    "row_count": count,
                    "capacity": self._scale_capacities[scale],
                    "value_width": self._scale_widths[scale],
                    "squared_sum": self._scale_squared_sums[scale],
                    "valid_scalar_count": (
                        self._scale_valid_scalar_counts[scale]
                    ),
                    "ordinals": f"scale_{scale:03d}.ord.i64",
                    "valid_counts": f"scale_{scale:03d}.valid.i32",
                    "significant": f"scale_{scale:03d}.significant.u8",
                    "successor_masks": f"scale_{scale:03d}.successor.u8",
                    "values": f"scale_{scale:03d}.values.f32",
                    "pages": [
                        asdict(page) for page in self._scale_pages[scale]
                    ],
                }
                for scale, count in enumerate(self._scale_counts)
            ],
        }
        pending = self.destination / "manifest.json.pending"
        pending.write_text(json.dumps(manifest, sort_keys=True))
        manifest_path = self.destination / "manifest.json"
        pending.replace(manifest_path)
        return manifest_path

    def set_scale_statistics(
        self,
        squared_sums: torch.Tensor,
        valid_scalar_counts: torch.Tensor,
    ) -> None:
        """Publish full streamed-band statistics independently of retention."""

        if squared_sums.numel() != len(self._scale_counts):
            raise ValueError("scale statistics do not match store geometry")
        self._scale_squared_sums = [
            float(value) for value in squared_sums.tolist()
        ]
        self._scale_valid_scalar_counts = [
            int(value) for value in valid_scalar_counts.tolist()
        ]

    def _rewrite_successor_masks(self) -> None:
        """Relink adjacent sparse pages independently of traversal timing."""

        for page in self._scale_pages[self.layout.levels]:
            _write_range(
                self._path(self.layout.levels, "successor.u8"),
                torch.zeros(page.row_count, dtype=torch.uint8),
                start=page.row_start,
            )
        for parent_scale in reversed(range(self.layout.levels)):
            child_pages = self._scale_pages[parent_scale + 1]
            child_page_lasts = tuple(page.last_ordinal for page in child_pages)
            for parent_page in self._scale_pages[parent_scale]:
                parent_ordinals = _read_range(
                    self._path(parent_scale, "ord.i64"),
                    dtype=torch.int64,
                    start=parent_page.row_start,
                    count=parent_page.row_count,
                )
                masks = torch.zeros(parent_page.row_count, dtype=torch.int64)
                child_begin = (
                    parent_page.first_ordinal
                    if parent_scale == 0
                    else parent_page.first_ordinal * 4
                )
                child_end = (
                    parent_page.last_ordinal + 1
                    if parent_scale == 0
                    else (parent_page.last_ordinal + 1) * 4
                )
                child_page_index = bisect_left(child_page_lasts, child_begin)
                while (
                    child_page_index < len(child_pages)
                    and child_pages[child_page_index].first_ordinal < child_end
                ):
                    child_page = child_pages[child_page_index]
                    child_ordinals = _read_range(
                        self._path(parent_scale + 1, "ord.i64"),
                        dtype=torch.int64,
                        start=child_page.row_start,
                        count=child_page.row_count,
                    )
                    selected = child_ordinals.ge(child_begin) & child_ordinals.lt(
                        child_end
                    )
                    children = child_ordinals[selected]
                    if parent_scale == 0:
                        parents = children
                        bits = torch.ones_like(children)
                    else:
                        parents = children.bitwise_right_shift(2)
                        slots = children.bitwise_and(3)
                        bits = torch.ones_like(slots) << slots
                    positions = torch.searchsorted(parent_ordinals, parents)
                    matched = positions.lt(parent_ordinals.shape[0])
                    clamped = positions.clamp(
                        max=max(parent_ordinals.shape[0] - 1, 0)
                    )
                    matched &= parent_ordinals.index_select(0, clamped).eq(
                        parents
                    )
                    masks.index_add_(0, clamped[matched], bits[matched])
                    child_page_index += 1
                _write_range(
                    self._path(parent_scale, "successor.u8"),
                    masks.to(torch.uint8),
                    start=parent_page.row_start,
                )


def write_sparse_coefficient_document(
    document: SparseMultiLODDocument,
    destination: Path,
    *,
    source_parameters: object = None,
) -> Path:
    """Write an existing sparse document without densifying any scale."""

    writer = SparseCoefficientStoreWriter(
        destination,
        layout=document.layout,
        document_rms=float(document.document_rms),
        relative_epsilon=document.relative_epsilon,
        source_parameters=(
            document.source_parameters
            if source_parameters is None
            else source_parameters
        ),
    )
    for scale, rows in enumerate(document.scales):
        writer.append_scale_rows(scale, rows)
    return writer.finalize()


def _jsonable(value: object) -> object:
    """Preserve small source provenance without imposing a source schema."""

    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(item) for item in value]
    return repr(value)


def open_sparse_coefficient_store(
    manifest_path: Path,
) -> SparseCoefficientStoreHeader:
    """Open only the scale directory; coefficient arrays remain unmapped."""

    values = json.loads(manifest_path.read_text())
    if values.get("format") != SPARSE_COEFFICIENT_STORE_FORMAT:
        raise ValueError(
            "sparse coefficient store format does not retain independent "
            "ground-truth scale statistics; regenerate the source"
        )
    root = manifest_path.parent
    scales = tuple(
        SparseCoefficientScaleDirectory(
            row_count=int(scale["row_count"]),
            capacity=int(scale["capacity"]),
            value_width=int(scale["value_width"]),
            squared_sum=float(scale["squared_sum"]),
            valid_scalar_count=int(scale["valid_scalar_count"]),
            ordinals_path=root / str(scale["ordinals"]),
            valid_counts_path=root / str(scale["valid_counts"]),
            significant_path=root / str(scale["significant"]),
            successor_masks_path=root / str(scale["successor_masks"]),
            values_path=root / str(scale["values"]),
            pages=tuple(
                SparseCoefficientPageDirectory(
                    first_ordinal=int(page["first_ordinal"]),
                    last_ordinal=int(page["last_ordinal"]),
                    row_start=int(page["row_start"]),
                    row_count=int(page["row_count"]),
                )
                for page in scale["pages"]
            ),
        )
        for scale in values["scales"]
    )
    return SparseCoefficientStoreHeader(
        layout=_layout_from_mapping(values["layout"]),
        document_rms=float(values["document_rms"]),
        relative_epsilon=float(values["relative_epsilon"]),
        scales=scales,
        source_parameters=values["source_parameters"],
    )


def _read_range(
    path: Path,
    *,
    dtype: torch.dtype,
    start: int,
    count: int,
) -> torch.Tensor:
    if count == 0:
        return torch.empty(0, dtype=dtype)
    item_size = torch.empty((), dtype=dtype).element_size()
    with path.open("rb") as source:
        source.seek(start * item_size)
        payload = bytearray(source.read(count * item_size))
    return torch.frombuffer(payload, dtype=dtype).clone()


def _write_range(path: Path, values: torch.Tensor, *, start: int) -> None:
    payload = values.detach().cpu().contiguous().numpy().tobytes()
    item_size = values.element_size()
    with path.open("r+b") as destination:
        destination.seek(start * item_size)
        destination.write(payload)


def _map_sparse_file(
    path: Path,
    *,
    dtype: torch.dtype,
    size: int,
) -> torch.Tensor:
    if size == 0:
        return torch.empty(0, dtype=dtype)
    return torch.from_file(
        str(path),
        shared=False,
        size=size,
        dtype=dtype,
    )


def map_sparse_coefficient_document(
    header: SparseCoefficientStoreHeader,
) -> SparseMultiLODDocument:
    """Borrow one persistent sparse archive as ordinary tensor views."""

    scales = tuple(
        SparseCoefficientRows(
            values=mapped.values,
            ordinals=mapped.ordinals,
            valid_counts=mapped.valid_counts,
            significant=mapped.significant,
            successor_masks=mapped.successor_masks,
            capacity=directory.capacity,
        )
        for directory, mapped in (
            (
                directory,
                _MappedSparseCoefficientScale(
                    ordinals=_map_sparse_file(
                        directory.ordinals_path,
                        dtype=torch.int64,
                        size=directory.row_count,
                    ),
                    valid_counts=_map_sparse_file(
                        directory.valid_counts_path,
                        dtype=torch.int32,
                        size=directory.row_count,
                    ),
                    significant=_map_sparse_file(
                        directory.significant_path,
                        dtype=torch.uint8,
                        size=directory.row_count,
                    ),
                    successor_masks=_map_sparse_file(
                        directory.successor_masks_path,
                        dtype=torch.uint8,
                        size=directory.row_count,
                    ),
                    values=_map_sparse_file(
                        directory.values_path,
                        dtype=torch.float32,
                        size=directory.row_count * directory.value_width,
                    ).reshape(directory.row_count, directory.value_width),
                ),
            )
            for directory in header.scales
        )
    )
    return SparseMultiLODDocument(
        layout=header.layout,
        scales=scales,
        ground_truth_scale_squared_sums=torch.tensor(
            tuple(scale.squared_sum for scale in header.scales),
            dtype=torch.float32,
        ),
        ground_truth_scale_valid_counts=torch.tensor(
            tuple(scale.valid_scalar_count for scale in header.scales),
            dtype=torch.int64,
        ),
        document_rms=torch.tensor(header.document_rms),
        relative_epsilon=header.relative_epsilon,
        source_parameters=header.source_parameters,
    )


@dataclass(slots=True)
class _SparseResidentCoefficientScale:
    """One coalesced device scale with explicit ragged document offsets."""

    values: torch.Tensor
    document_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    document_offsets: tuple[int, ...]
    document_capacities: tuple[int, ...]
    document_offsets_tensor: torch.Tensor
    document_capacities_tensor: torch.Tensor

    @property
    def row_count(self) -> int:
        return self.ordinals.shape[0]

    def document_rows(
        self,
        document: int,
    ) -> SparseCoefficientRows:
        start, stop = self.document_offsets[document : document + 2]
        return SparseCoefficientRows(
            values=self.values[start:stop],
            ordinals=self.ordinals[start:stop],
            valid_counts=self.valid_counts[start:stop],
            significant=self.significant[start:stop],
            successor_masks=self.successor_masks[start:stop],
            capacity=self.document_capacities[document],
        )


class PackedResidentPolicyRows(NamedTuple):
    """One device-packed frontier with global document identifiers."""

    values: torch.Tensor
    document_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    document_row_counts: torch.Tensor
    document_offsets: torch.Tensor


class _SparseCoefficientBatchTensorMetadata(NamedTuple):
    document_rms: torch.Tensor
    ground_truth_scale_squared_sums: torch.Tensor
    ground_truth_scale_valid_counts: torch.Tensor
    scale_cell_counts: torch.Tensor
    scale_values_per_cell: torch.Tensor
    cells_per_brick: torch.Tensor
    scale_capacities: torch.Tensor
    document_scale_counts: torch.Tensor
    field_geometry_values: torch.Tensor
    coefficient_layout_geometry: torch.Tensor
    log_relative_epsilon: torch.Tensor


class SparseResidentCoefficientBatch:
    """Scale-coalesced O(K) source rows shared by resident document cursors."""

    def __init__(
        self,
        headers: tuple[SparseCoefficientStoreHeader, ...],
        scales: tuple[_SparseResidentCoefficientScale, ...],
        metadata: _SparseCoefficientBatchTensorMetadata,
    ) -> None:
        self.headers = headers
        self.scales = scales
        self.document_scale_counts = tuple(
            len(header.scales) for header in headers
        )
        self.layouts = tuple(header.layout for header in headers)
        self.source_parameters = tuple(
            header.source_parameters for header in headers
        )
        self.document_rms = metadata.document_rms
        self.ground_truth_scale_squared_sums = (
            metadata.ground_truth_scale_squared_sums
        )
        self.ground_truth_scale_valid_counts = (
            metadata.ground_truth_scale_valid_counts
        )
        self.scale_cell_counts = metadata.scale_cell_counts
        self.scale_values_per_cell = metadata.scale_values_per_cell
        self.cells_per_brick = metadata.cells_per_brick
        self.scale_capacities = metadata.scale_capacities
        self.document_scale_counts_tensor = metadata.document_scale_counts
        self.field_geometry_values = metadata.field_geometry_values
        self.coefficient_layout_geometry = (
            metadata.coefficient_layout_geometry
        )
        self.log_relative_epsilon = metadata.log_relative_epsilon
        self._packed_ground_truth_scales = tuple(
            PackedSparseCoefficientScale(
                values=rows.values,
                ordinals=rows.ordinals,
                valid_counts=rows.valid_counts,
                significant=rows.significant,
                successor_masks=rows.successor_masks,
                document_offsets=rows.document_offsets_tensor,
                document_capacities=rows.document_capacities,
            )
            for rows in scales
        )
        self._ground_truth_batches: dict[int, SparseMultiLODBatch] = {}

    def ground_truth_batch(
        self,
        *,
        maximum_scale_count: int,
    ) -> SparseMultiLODBatch:
        """Expose resident corpus rows as the O(K) training target."""

        if maximum_scale_count <= 0:
            raise ValueError("ground-truth batches require an admitted scale")
        if not self.scales:
            raise ValueError("resident coefficient batches require source rows")
        scale_count = min(maximum_scale_count, len(self.scales))
        if scale_count in self._ground_truth_batches:
            return self._ground_truth_batches[scale_count]
        field_geometry_values = self.field_geometry_values
        document_scale_counts_tensor = self.document_scale_counts_tensor
        if scale_count != len(self.scales):
            field_geometry_values = field_geometry_values.clone()
            field_geometry_values[:, 4] = field_geometry_values[
                :, 4
            ].clamp_max(scale_count)
            document_scale_counts_tensor = (
                document_scale_counts_tensor.clamp_max(scale_count)
            )
        batch = SparseMultiLODBatch(
            scales=self._packed_ground_truth_scales[:scale_count],
            layouts=self.layouts,
            document_rms=self.document_rms,
            ground_truth_scale_squared_sums=(
                self.ground_truth_scale_squared_sums[:, :scale_count]
            ),
            ground_truth_scale_valid_counts=(
                self.ground_truth_scale_valid_counts[:, :scale_count]
            ),
            relative_epsilon=self.log_relative_epsilon.exp(),
            source_parameters=self.source_parameters,
            document_scale_counts=tuple(
                min(scale_count, count)
                for count in self.document_scale_counts
            ),
            document_scale_capacities_tensor=(
                self.scale_capacities[:, :scale_count]
            ),
            document_scale_counts_tensor=document_scale_counts_tensor,
            field_geometry_values=field_geometry_values,
            coefficient_layout_geometry=self.coefficient_layout_geometry,
            log_relative_epsilon=self.log_relative_epsilon,
        )
        self._ground_truth_batches[scale_count] = batch
        return batch

    def gather_packed_policy(
        self,
        scale: int,
        ordinals: torch.Tensor,
        document_ids: torch.Tensor,
        documents: Sequence[int],
        document_row_counts: Sequence[int],
    ) -> tuple[SparseCoefficientRows, ...]:
        """Resolve one document-tagged sparse request with one scale lookup."""

        source = self.scales[scale]
        requested = ordinals.to(
            device=source.ordinals.device,
            dtype=torch.int64,
        ).contiguous()
        request_documents = document_ids.to(
            device=source.ordinals.device,
            dtype=torch.int64,
        ).contiguous()
        valid_parts = []
        start = 0
        for document, count in zip(
            documents,
            document_row_counts,
            strict=True,
        ):
            stop = start + count
            local = requested[start:stop]
            valid_parts.append(sparse_row_valid_counts(
                self.headers[document].layout,
                scale,
                local,
            ))
            start = stop
        valid_counts = torch.cat(tuple(valid_parts))
        clamped, matched = sparse_ordered_lookup(
            request_documents,
            requested,
            source.document_ids,
            source.ordinals,
        )
        values = source.values.new_zeros(
            requested.shape[0],
            source.values.shape[-1],
        )
        significant = torch.zeros(
            requested.shape[0],
            dtype=torch.bool,
            device=requested.device,
        )
        successor_masks = torch.zeros(
            requested.shape[0],
            dtype=torch.uint8,
            device=requested.device,
        )
        if source.row_count:
            values = torch.where(
                matched[:, None],
                source.values.index_select(0, clamped),
                values,
            )
            valid_counts = torch.where(
                matched,
                source.valid_counts.index_select(0, clamped),
                valid_counts,
            )
            significant = torch.where(
                matched,
                source.significant.index_select(0, clamped),
                significant,
            )
            successor_masks = torch.where(
                matched,
                source.successor_masks.index_select(0, clamped),
                successor_masks,
            )
        rows = []
        start = 0
        for document, count in zip(
            documents,
            document_row_counts,
            strict=True,
        ):
            stop = start + count
            rows.append(SparseCoefficientRows(
                values=values[start:stop],
                ordinals=requested[start:stop],
                valid_counts=valid_counts[start:stop],
                significant=significant[start:stop],
                successor_masks=successor_masks[start:stop],
                capacity=self.headers[document].scales[scale].capacity,
            ))
            start = stop
        return tuple(rows)

    def gather_packed_policy_rows(
        self,
        scale: int,
        ordinals: torch.Tensor,
        document_ids: torch.Tensor,
    ) -> PackedResidentPolicyRows:
        """Resolve a packed frontier without constructing document objects."""

        source = self.scales[scale]
        requested = ordinals.to(
            device=source.ordinals.device,
            dtype=torch.int64,
        ).contiguous()
        request_documents = document_ids.to(
            device=source.ordinals.device,
            dtype=torch.int64,
        ).contiguous()
        cell_counts = self.scale_cell_counts[:, scale].index_select(
            0, request_documents
        )
        cells_per_brick = self.cells_per_brick.index_select(
            0, request_documents
        )
        values_per_cell = self.scale_values_per_cell[:, scale].index_select(
            0, request_documents
        )
        valid_counts = (
            cell_counts - requested * cells_per_brick
        ).clamp(min=0).minimum(cells_per_brick).mul(
            values_per_cell
        ).to(torch.int32)
        clamped, matched = sparse_ordered_lookup(
            request_documents,
            requested,
            source.document_ids,
            source.ordinals,
        )
        values = source.values.new_zeros(
            requested.shape[0], source.values.shape[-1]
        )
        significant = torch.zeros(
            requested.shape[0], dtype=torch.bool, device=requested.device
        )
        successor_masks = torch.zeros(
            requested.shape[0], dtype=torch.uint8, device=requested.device
        )
        if source.row_count:
            values = torch.where(
                matched[:, None],
                source.values.index_select(0, clamped),
                values,
            )
            valid_counts = torch.where(
                matched,
                source.valid_counts.index_select(0, clamped),
                valid_counts,
            )
            significant = torch.where(
                matched,
                source.significant.index_select(0, clamped),
                significant,
            )
            successor_masks = torch.where(
                matched,
                source.successor_masks.index_select(0, clamped),
                successor_masks,
            )
        document_count = len(self.headers)
        counts = torch.bincount(
            request_documents, minlength=document_count
        )
        return PackedResidentPolicyRows(
            values=values,
            document_ids=request_documents,
            ordinals=requested,
            valid_counts=valid_counts,
            significant=significant,
            successor_masks=successor_masks,
            document_row_counts=counts,
            document_offsets=torch.cat((
                counts.new_zeros(1), counts.cumsum(0)
            )),
        )


class _SparsePackedCoefficientHostScale(NamedTuple):
    values: torch.Tensor
    document_ids: torch.Tensor
    ordinals: torch.Tensor
    valid_counts: torch.Tensor
    significant: torch.Tensor
    successor_masks: torch.Tensor
    document_offsets_tensor: torch.Tensor
    document_capacities_tensor: torch.Tensor
    document_offsets: tuple[int, ...]
    document_capacities: tuple[int, ...]


class _TensorArenaSlice(NamedTuple):
    arena: int
    start: int
    length: int
    shape: tuple[int, ...]


class _SparsePackedCoefficientArenaScale(NamedTuple):
    values: _TensorArenaSlice
    document_ids: _TensorArenaSlice
    ordinals: _TensorArenaSlice
    valid_counts: _TensorArenaSlice
    significant: _TensorArenaSlice
    successor_masks: _TensorArenaSlice
    document_offsets_tensor: _TensorArenaSlice
    document_capacities_tensor: _TensorArenaSlice


class _SparseCoefficientBatchArenaMetadata(NamedTuple):
    document_rms: _TensorArenaSlice
    ground_truth_scale_squared_sums: _TensorArenaSlice
    ground_truth_scale_valid_counts: _TensorArenaSlice
    scale_cell_counts: _TensorArenaSlice
    scale_values_per_cell: _TensorArenaSlice
    cells_per_brick: _TensorArenaSlice
    scale_capacities: _TensorArenaSlice
    document_scale_counts: _TensorArenaSlice
    field_geometry_values: _TensorArenaSlice
    coefficient_layout_geometry: _TensorArenaSlice
    log_relative_epsilon: _TensorArenaSlice


_HOST_ARENA_FIELDS = (
    ("values",),
    (
        "document_ids",
        "ordinals",
        "document_offsets_tensor",
        "document_capacities_tensor",
    ),
    ("valid_counts",),
    ("significant", "successor_masks"),
)
_HOST_ARENA_METADATA_FIELDS = (
    (
        "document_rms",
        "ground_truth_scale_squared_sums",
        "field_geometry_values",
        "log_relative_epsilon",
    ),
    (
        "ground_truth_scale_valid_counts",
        "scale_cell_counts",
        "scale_values_per_cell",
        "cells_per_brick",
        "scale_capacities",
        "document_scale_counts",
        "coefficient_layout_geometry",
    ),
    (),
    (),
)


def _coefficient_batch_tensor_metadata(
    headers: tuple[SparseCoefficientStoreHeader, ...],
    maximum_scale_count: int,
) -> _SparseCoefficientBatchTensorMetadata:
    return _SparseCoefficientBatchTensorMetadata(
        document_rms=torch.tensor(
            tuple(header.document_rms for header in headers),
            dtype=torch.float32,
        ),
        ground_truth_scale_squared_sums=torch.tensor(
            tuple(tuple(
                header.scales[scale].squared_sum
                if scale < len(header.scales)
                else 0.0
                for scale in range(maximum_scale_count)
            ) for header in headers),
            dtype=torch.float32,
        ),
        ground_truth_scale_valid_counts=torch.tensor(
            tuple(tuple(
                header.scales[scale].valid_scalar_count
                if scale < len(header.scales)
                else 0
                for scale in range(maximum_scale_count)
            ) for header in headers),
            dtype=torch.int64,
        ),
        scale_cell_counts=torch.tensor(tuple(tuple(
            (
                header.layout.height
                // (1 << (
                    header.layout.levels
                    if scale == 0
                    else header.layout.levels - scale + 1
                ))
            )
            * (
                header.layout.width
                // (1 << (
                    header.layout.levels
                    if scale == 0
                    else header.layout.levels - scale + 1
                ))
            )
            if scale < len(header.scales)
            else 0
            for scale in range(maximum_scale_count)
        ) for header in headers), dtype=torch.int64),
        scale_values_per_cell=torch.tensor(tuple(tuple(
            (
                header.layout.channels
                if scale == 0
                else 3 * header.layout.channels
            )
            if scale < len(header.scales)
            else 0
            for scale in range(maximum_scale_count)
        ) for header in headers), dtype=torch.int64),
        cells_per_brick=torch.tensor(
            tuple(header.layout.cells_per_brick for header in headers),
            dtype=torch.int64,
        ),
        scale_capacities=torch.tensor(tuple(tuple(
            header.scales[scale].capacity
            if scale < len(header.scales)
            else 0
            for scale in range(maximum_scale_count)
        ) for header in headers), dtype=torch.int64),
        document_scale_counts=torch.tensor(
            tuple(len(header.scales) for header in headers),
            dtype=torch.int64,
        ),
        field_geometry_values=torch.tensor(tuple(
            (
                header.layout.height,
                header.layout.width,
                header.layout.levels,
                header.layout.cells_per_brick,
                len(header.scales),
            )
            for header in headers
        ), dtype=torch.float32),
        coefficient_layout_geometry=torch.tensor(tuple(
            (
                header.layout.height,
                header.layout.width,
                header.layout.levels,
                header.layout.cells_per_brick,
                header.layout.channels,
            )
            for header in headers
        ), dtype=torch.int64),
        log_relative_epsilon=torch.tensor(
            tuple(math.log(header.relative_epsilon) for header in headers),
            dtype=torch.float32,
        ),
    )


class SparsePackedCoefficientHostBatch:
    """CPU-coalesced O(K) sparse documents ready for one resident transfer."""

    def __init__(
        self,
        headers: tuple[SparseCoefficientStoreHeader, ...],
        scales: tuple[_SparsePackedCoefficientHostScale, ...],
        *,
        arena_storage: tuple[torch.Tensor, ...] = (),
        arena_layouts: tuple[
            _SparsePackedCoefficientArenaScale, ...
        ] = (),
        metadata: _SparseCoefficientBatchTensorMetadata | None = None,
        arena_metadata_layout: (
            _SparseCoefficientBatchArenaMetadata | None
        ) = None,
    ) -> None:
        self.headers = headers
        self.scales = scales
        self.metadata = (
            _coefficient_batch_tensor_metadata(headers, len(scales))
            if metadata is None
            else metadata
        )
        self._arena_storage = arena_storage
        self._arena_layouts = arena_layouts
        self._arena_metadata_layout = arena_metadata_layout

    @staticmethod
    def _views_from_arenas(
        arenas: tuple[torch.Tensor, ...],
        layouts: tuple[_SparsePackedCoefficientArenaScale, ...],
        structural_scales: tuple[_SparsePackedCoefficientHostScale, ...],
    ) -> tuple[_SparsePackedCoefficientHostScale, ...]:
        def view(segment: _TensorArenaSlice) -> torch.Tensor:
            return arenas[segment.arena].narrow(
                0, segment.start, segment.length
            ).view(segment.shape)

        return tuple(
            _SparsePackedCoefficientHostScale(
                values=view(layout.values),
                document_ids=view(layout.document_ids),
                ordinals=view(layout.ordinals),
                valid_counts=view(layout.valid_counts),
                significant=view(layout.significant),
                successor_masks=view(layout.successor_masks),
                document_offsets_tensor=view(
                    layout.document_offsets_tensor
                ),
                document_capacities_tensor=view(
                    layout.document_capacities_tensor
                ),
                document_offsets=structural.document_offsets,
                document_capacities=structural.document_capacities,
            )
            for layout, structural in zip(
                layouts, structural_scales, strict=True
            )
        )

    @staticmethod
    def _metadata_views_from_arenas(
        arenas: tuple[torch.Tensor, ...],
        layout: _SparseCoefficientBatchArenaMetadata,
    ) -> _SparseCoefficientBatchTensorMetadata:
        def view(segment: _TensorArenaSlice) -> torch.Tensor:
            return arenas[segment.arena].narrow(
                0, segment.start, segment.length
            ).view(segment.shape)

        return _SparseCoefficientBatchTensorMetadata(*(
            view(segment) for segment in layout
        ))

    @property
    def storage_bytes(self) -> int:
        """Physical sparse payload bytes transferred to one resident device."""

        if self._arena_storage:
            return sum(
                arena.numel() * arena.element_size()
                for arena in self._arena_storage
            )
        scale_bytes = sum(
            tensor.numel() * tensor.element_size()
            for scale in self.scales
            for tensor in scale[:8]
        )
        return scale_bytes + sum(
            tensor.numel() * tensor.element_size()
            for tensor in self.metadata
        )

    def pin_memory(self) -> "SparsePackedCoefficientHostBatch":
        """Copy packed fields into page-locked storage for asynchronous H2D."""

        if not self.scales:
            return self
        if self._arena_storage and all(
            arena.is_pinned() for arena in self._arena_storage
        ):
            return self
        layouts: list[dict[str, _TensorArenaSlice]] = [
            {} for _ in self.scales
        ]
        metadata_layout: dict[str, _TensorArenaSlice] = {}
        arenas = []
        for arena_index, (fields, metadata_fields) in enumerate(zip(
            _HOST_ARENA_FIELDS,
            _HOST_ARENA_METADATA_FIELDS,
            strict=True,
        )):
            references = tuple(
                getattr(scale, field)
                for scale in self.scales
                for field in fields
            ) + tuple(
                getattr(self.metadata, field) for field in metadata_fields
            )
            total = sum(tensor.numel() for tensor in references)
            arena = torch.empty(
                total,
                dtype=references[0].dtype,
                pin_memory=True,
            )
            start = 0
            for scale_index, scale in enumerate(self.scales):
                for field in fields:
                    source = getattr(scale, field)
                    length = source.numel()
                    arena.narrow(0, start, length).copy_(
                        source.reshape(-1)
                    )
                    layouts[scale_index][field] = _TensorArenaSlice(
                        arena=arena_index,
                        start=start,
                        length=length,
                        shape=tuple(source.shape),
                    )
                    start += length
            for field in metadata_fields:
                source = getattr(self.metadata, field)
                length = source.numel()
                arena.narrow(0, start, length).copy_(source.reshape(-1))
                metadata_layout[field] = _TensorArenaSlice(
                    arena=arena_index,
                    start=start,
                    length=length,
                    shape=tuple(source.shape),
                )
                start += length
            arenas.append(arena)
        arena_storage = tuple(arenas)
        arena_layouts = tuple(
            _SparsePackedCoefficientArenaScale(**layout)
            for layout in layouts
        )
        arena_metadata_layout = _SparseCoefficientBatchArenaMetadata(
            **metadata_layout
        )
        return SparsePackedCoefficientHostBatch(
            self.headers,
            self._views_from_arenas(
                arena_storage, arena_layouts, self.scales
            ),
            arena_storage=arena_storage,
            arena_layouts=arena_layouts,
            metadata=self._metadata_views_from_arenas(
                arena_storage, arena_metadata_layout
            ),
            arena_metadata_layout=arena_metadata_layout,
        )

    def resident_batch(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> SparseResidentCoefficientBatch:
        """Transfer one coalesced tensor batch without cursor objects."""

        target = torch.device(device)
        if self._arena_storage:
            resident_arenas = tuple(
                arena.to(target, non_blocking=non_blocking)
                for arena in self._arena_storage
            )
            transfer_scales = self._views_from_arenas(
                resident_arenas, self._arena_layouts, self.scales
            )
            resident_metadata = self._metadata_views_from_arenas(
                resident_arenas,
                self._arena_metadata_layout,
            )
        elif target.type == "cpu":
            resident_arenas = ()
            transfer_scales = self.scales
            resident_metadata = self.metadata
        elif all(
            tensor.is_pinned()
            for scale in self.scales
            for tensor in scale[:8]
        ) and all(tensor.is_pinned() for tensor in self.metadata):
            # Direct source preparation owns these final pinned tensors.  The
            # trainer borrows their ordinary tensor views and performs the one
            # asynchronous device transfer; it does not rebuild a second
            # packing arena merely to satisfy a private transfer wrapper.
            resident_arenas = ()
            transfer_scales = self.scales
            resident_metadata = _SparseCoefficientBatchTensorMetadata(*(
                tensor.to(target, non_blocking=non_blocking)
                for tensor in self.metadata
            ))
        else:
            raise RuntimeError(
                "CUDA resident transfer requires one pinned sparse arena; "
                "call pin_memory() before resident_batch()"
            )
        resident_scales = tuple(
            _SparseResidentCoefficientScale(
                values=values.to(target, non_blocking=non_blocking),
                document_ids=document_ids.to(
                    target, non_blocking=non_blocking
                ),
                ordinals=ordinals.to(target, non_blocking=non_blocking),
                valid_counts=valid_counts.to(
                    target, non_blocking=non_blocking
                ),
                significant=significant.to(
                    device=target,
                    dtype=torch.bool,
                    non_blocking=non_blocking,
                ),
                successor_masks=successor_masks.to(
                    target, non_blocking=non_blocking
                ),
                document_offsets=offsets,
                document_capacities=capacities,
                document_offsets_tensor=offsets_tensor.to(
                    target, non_blocking=non_blocking
                ),
                document_capacities_tensor=capacities_tensor.to(
                    target, non_blocking=non_blocking
                ),
            )
            for (
                values,
                document_ids,
                ordinals,
                valid_counts,
                significant,
                successor_masks,
                offsets_tensor,
                capacities_tensor,
                offsets,
                capacities,
            ) in transfer_scales
        )
        resident = SparseResidentCoefficientBatch(
            self.headers,
            resident_scales,
            resident_metadata,
        )
        resident._arena_storage = resident_arenas
        return resident


def _pin_tensor(value: torch.Tensor) -> torch.Tensor:
    """Publish one final host tensor suitable for an asynchronous handoff."""

    return value if value.is_pinned() else value.pin_memory()


def pack_sparse_coefficient_documents(
    documents: Sequence[SparseMultiLODDocument],
    *,
    pin_memory: bool,
) -> SparsePackedCoefficientHostBatch:
    """Pack in-memory sparse documents directly into transfer-owned tensors.

    This is the online-source counterpart to the persistent archive cursor
    loader. It performs the one internal collector-to-publication write into
    final scale-coalesced pinned slabs, then never recreates those slabs. It
    never creates a filesystem store and never serializes a tensor through
    multiprocessing. Each published field is an ordinary PyTorch tensor (and
    therefore an ordinary DLPack producer) whose storage remains owned by the
    returned batch until the consumer's asynchronous copy event completes.
    Geometry remains O(documents * scales); row storage remains O(retained
    coefficients), and device submission count is O(scales * fields), not
    O(documents * scales * fields).
    """

    if not documents:
        return SparsePackedCoefficientHostBatch((), ())
    headers = []
    maximum_scale_count = max(len(document.scales) for document in documents)
    for document in documents:
        scale_directories = tuple(
            SparseCoefficientScaleDirectory(
                row_count=rows.row_count,
                capacity=rows.capacity,
                value_width=rows.values.shape[-1],
                squared_sum=float(
                    document.ground_truth_scale_squared_sums[scale]
                ),
                valid_scalar_count=int(
                    document.ground_truth_scale_valid_counts[scale]
                ),
                # Online documents have no backing path.  These members are
                # cold archive metadata and are never consulted by a resident
                # tensor batch.
                ordinals_path=Path(),
                valid_counts_path=Path(),
                significant_path=Path(),
                successor_masks_path=Path(),
                values_path=Path(),
                pages=(),
            )
            for scale, rows in enumerate(document.scales)
        )
        headers.append(SparseCoefficientStoreHeader(
            layout=document.layout,
            document_rms=float(document.document_rms),
            relative_epsilon=document.relative_epsilon,
            scales=scale_directories,
            source_parameters=document.source_parameters,
        ))

    packed_scales = []
    for scale in range(maximum_scale_count):
        reference = next(
            document.scales[scale]
            for document in documents
            if scale < len(document.scales)
        )
        rows_by_document = tuple(
            document.scales[scale]
            if scale < len(document.scales)
            else SparseCoefficientRows(
                values=reference.values[:0],
                ordinals=reference.ordinals[:0],
                valid_counts=reference.valid_counts[:0],
                significant=reference.significant[:0],
                successor_masks=reference.successor_masks[:0],
                capacity=0,
            )
            for document in documents
        )
        counts = tuple(
            rows.row_count for rows in rows_by_document
        )
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        capacities = tuple(rows.capacity for rows in rows_by_document)
        total_rows = offsets[-1]

        def concatenate(field: str, dtype: torch.dtype) -> torch.Tensor:
            sources = tuple(getattr(rows, field) for rows in rows_by_document)
            shape = (total_rows, *sources[0].shape[1:])
            output = torch.empty(
                shape,
                dtype=dtype,
                pin_memory=pin_memory,
            )
            return torch.cat(sources, dim=0, out=output)

        document_ids = torch.empty(
            total_rows,
            dtype=torch.int64,
            pin_memory=pin_memory,
        )
        for document, (start, stop) in enumerate(zip(
            offsets[:-1],
            offsets[1:],
            strict=True,
        )):
            document_ids[start:stop].fill_(document)
        packed_scales.append(_SparsePackedCoefficientHostScale(
            values=concatenate("values", reference.values.dtype),
            document_ids=document_ids,
            ordinals=concatenate("ordinals", torch.int64),
            valid_counts=concatenate("valid_counts", torch.int32),
            significant=concatenate("significant", torch.bool),
            successor_masks=concatenate("successor_masks", torch.uint8),
            document_offsets_tensor=torch.tensor(
                offsets,
                dtype=torch.int64,
                pin_memory=pin_memory,
            ),
            document_capacities_tensor=torch.tensor(
                capacities,
                dtype=torch.int64,
                pin_memory=pin_memory,
            ),
            document_offsets=tuple(offsets),
            document_capacities=capacities,
        ))

    header_tuple = tuple(headers)
    metadata = _coefficient_batch_tensor_metadata(
        header_tuple,
        maximum_scale_count,
    )
    if pin_memory:
        metadata = _SparseCoefficientBatchTensorMetadata(*tuple(
            _pin_tensor(tensor) for tensor in metadata
        ))
    return SparsePackedCoefficientHostBatch(
        header_tuple,
        tuple(packed_scales),
        metadata=metadata,
    )


__all__ = [
    "SPARSE_COEFFICIENT_STORE_FORMAT",
    "SparseResidentCoefficientBatch",
    "SparsePackedCoefficientHostBatch",
    "SparseCoefficientPageDirectory",
    "SparseCoefficientScaleDirectory",
    "SparseCoefficientStoreHeader",
    "SparseCoefficientStoreWriter",
    "pack_sparse_coefficient_documents",
    "map_sparse_coefficient_document",
    "open_sparse_coefficient_store",
    "write_sparse_coefficient_document",
]
