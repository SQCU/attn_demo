"""Indexed Morton-tree coefficient storage and bounded frontier loading."""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
import json
from pathlib import Path
import shutil
from typing import NamedTuple

import torch

from .coefficients import CoefficientLayout
from .sparse_multilod import (
    SparseCoefficientRows,
    SparseMultiLODDocument,
    sparse_row_valid_counts,
)


SPARSE_COEFFICIENT_STORE_FORMAT = "attn_demo_sparse_haar_tree_v3"


@dataclass(frozen=True, slots=True)
class SparseCoefficientPageDirectory:
    """Small Morton range index for one bounded sparse row page."""

    first_ordinal: int
    last_ordinal: int
    row_start: int
    row_count: int


@dataclass(frozen=True, slots=True)
class SparseCoefficientScaleDirectory:
    """One scale's sparse record extent and raw-array locations."""

    row_count: int
    capacity: int
    value_width: int
    ordinals_path: Path
    valid_counts_path: Path
    significant_path: Path
    successor_masks_path: Path
    values_path: Path
    pages: tuple[SparseCoefficientPageDirectory, ...]


@dataclass(frozen=True, slots=True)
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
    root = manifest_path.parent
    scales = tuple(
        SparseCoefficientScaleDirectory(
            row_count=int(scale["row_count"]),
            capacity=int(scale["capacity"]),
            value_width=int(scale["value_width"]),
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


class SparseCoefficientCursor:
    """Load only sampled Morton rows and their one-level GT labels."""

    def __init__(
        self,
        header: SparseCoefficientStoreHeader,
        *,
        temporary_directory: Path | None = None,
    ) -> None:
        self.header = header
        self._temporary_directory = temporary_directory
        self._mapped_scales: dict[int, _MappedSparseCoefficientScale] = {}

    def close(self) -> None:
        """Release this cursor's exact ephemeral store, once, if it owns one."""

        self._mapped_scales.clear()
        directory = self._temporary_directory
        if directory is None:
            return
        self._temporary_directory = None
        shutil.rmtree(directory)

    @staticmethod
    def _map_file(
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

    def _mapped_scale(self, scale: int) -> _MappedSparseCoefficientScale:
        mapped = self._mapped_scales.get(scale)
        if mapped is not None:
            return mapped
        directory = self.header.scales[scale]
        count = directory.row_count
        width = directory.value_width
        mapped = _MappedSparseCoefficientScale(
            ordinals=self._map_file(
                directory.ordinals_path,
                dtype=torch.int64,
                size=count,
            ),
            valid_counts=self._map_file(
                directory.valid_counts_path,
                dtype=torch.int32,
                size=count,
            ),
            significant=self._map_file(
                directory.significant_path,
                dtype=torch.uint8,
                size=count,
            ),
            successor_masks=self._map_file(
                directory.successor_masks_path,
                dtype=torch.uint8,
                size=count,
            ),
            values=self._map_file(
                directory.values_path,
                dtype=torch.float32,
                size=count * width,
            ).reshape(count, width),
        )
        self._mapped_scales[scale] = mapped
        return mapped

    def gather_ground_truth(
        self,
        scale: int,
        ordinals: torch.Tensor,
        *,
        device: torch.device | str,
    ) -> SparseCoefficientRows:
        """Gather rows known to exist in the ground-truth sparse tree."""

        return self._gather(
            scale,
            ordinals,
            device=device,
            synthesize_policy_zeros=False,
        )

    def gather_policy(
        self,
        scale: int,
        ordinals: torch.Tensor,
        *,
        device: torch.device | str,
    ) -> SparseCoefficientRows:
        """Gather an executed policy frontier, including explicit zero misses.

        Missing ordinals have this meaning only after the routing policy chose
        geometrically valid edges absent from the ground-truth epsilon tree.
        Keeping this operation separate from ``gather_ground_truth`` prevents
        malformed GT addresses or damaged stores from becoming zero-valued
        training rows.
        """

        return self._gather(
            scale,
            ordinals,
            device=device,
            synthesize_policy_zeros=True,
        )

    def _gather(
        self,
        scale: int,
        ordinals: torch.Tensor,
        *,
        device: torch.device | str,
        synthesize_policy_zeros: bool,
    ) -> SparseCoefficientRows:
        """Implement strict GT lookup or explicitly named policy execution."""

        requested = ordinals.detach().to(device="cpu", dtype=torch.int64)
        directory = self.header.scales[scale]
        mapped = self._mapped_scale(scale)
        positions = torch.searchsorted(mapped.ordinals, requested)
        clamped = positions.clamp(max=max(directory.row_count - 1, 0))
        matched = positions.lt(directory.row_count)
        if directory.row_count:
            matched &= mapped.ordinals.index_select(0, clamped).eq(requested)
        if not synthesize_policy_zeros and not bool(matched.all()):
            missing = requested[~matched]
            raise KeyError(
                f"ground-truth scale {scale} does not contain requested "
                f"ordinals {missing[:8].tolist()}"
            )
        destinations = matched.nonzero().flatten()
        file_positions = clamped.index_select(0, destinations)
        width = directory.value_width
        values = torch.zeros(requested.shape[0], width, dtype=torch.float32)
        valid_counts = sparse_row_valid_counts(
            self.header.layout,
            scale,
            requested,
        )
        significant = torch.zeros(requested.shape[0], dtype=torch.bool)
        successor_masks = torch.zeros(requested.shape[0], dtype=torch.uint8)
        values[destinations] = mapped.values.index_select(0, file_positions)
        valid_counts[destinations] = mapped.valid_counts.index_select(
            0,
            file_positions,
        )
        significant[destinations] = mapped.significant.index_select(
            0,
            file_positions,
        ).to(torch.bool)
        successor_masks[destinations] = mapped.successor_masks.index_select(
            0,
            file_positions,
        )
        return SparseCoefficientRows(
            values=values.to(device),
            ordinals=requested.to(device),
            valid_counts=valid_counts.to(device),
            significant=significant.to(device),
            successor_masks=successor_masks.to(device),
            capacity=self.header.scales[scale].capacity,
        )

    def roots(self, *, device: torch.device | str) -> SparseCoefficientRows:
        """Load the compact approximation forest and its first GT edge bits."""

        directory = self.header.scales[0]
        ordinals = _read_range(
            directory.ordinals_path,
            dtype=torch.int64,
            start=0,
            count=directory.row_count,
        )
        return self.gather_ground_truth(0, ordinals, device=device)

    def ground_truth_successor_masks(
        self,
        scale: int,
        *,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Read one compact O(stored rows) GT route field, without values."""

        directory = self.header.scales[scale]
        masks = self._map_file(
            directory.successor_masks_path,
            dtype=torch.uint8,
            size=directory.row_count,
        )
        return masks.to(device)

__all__ = [
    "SPARSE_COEFFICIENT_STORE_FORMAT",
    "SparseCoefficientCursor",
    "SparseCoefficientPageDirectory",
    "SparseCoefficientScaleDirectory",
    "SparseCoefficientStoreHeader",
    "SparseCoefficientStoreWriter",
    "open_sparse_coefficient_store",
    "write_sparse_coefficient_document",
]
