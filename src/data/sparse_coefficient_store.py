"""Indexed Morton-tree coefficient storage and bounded frontier loading."""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
import json
from pathlib import Path
from typing import NamedTuple

import torch

from .coefficients import CoefficientLayout
from .sparse_multilod import (
    SparseCoefficientRows,
    SparseMultiLODDocument,
)


SPARSE_COEFFICIENT_STORE_FORMAT = "attn_demo_sparse_haar_tree_v2"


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

    event_count: int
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


class SparseFrontierStep(NamedTuple):
    """Exactly one observed frontier and its sampled successor expansion."""

    scale: int
    input_rows: SparseCoefficientRows
    target_successor_masks: torch.Tensor
    sampled_successor_masks: torch.Tensor
    successor_rows: SparseCoefficientRows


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

        if rows.event_count > self.maximum_page_rows:
            for start in range(0, rows.event_count, self.maximum_page_rows):
                stop = min(start + self.maximum_page_rows, rows.event_count)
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
        self._scale_counts[scale] += rows.event_count
        self._scale_capacities[scale] = rows.capacity
        self._scale_widths[scale] = rows.values.shape[-1]
        if rows.event_count:
            self._scale_pages[scale].append(
                SparseCoefficientPageDirectory(
                    first_ordinal=int(rows.ordinals[0]),
                    last_ordinal=int(rows.ordinals[-1]),
                    row_start=row_start,
                    row_count=rows.event_count,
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
                    "event_count": count,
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
            event_count=int(scale["event_count"]),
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


def _read_selected(
    path: Path,
    *,
    dtype: torch.dtype,
    positions: list[int],
    width: int = 1,
) -> torch.Tensor:
    if not positions:
        return torch.empty(0, width, dtype=dtype)
    parts = []
    run_start = positions[0]
    run_stop = run_start + 1
    for position in (*positions[1:], None):
        if position is not None and position == run_stop:
            run_stop += 1
            continue
        parts.append(
            _read_range(
                path,
                dtype=dtype,
                start=run_start * width,
                count=(run_stop - run_start) * width,
            ).reshape(run_stop - run_start, width)
        )
        if position is not None:
            run_start = position
            run_stop = position + 1
    return torch.cat(tuple(parts), dim=0)


def _child_ordinals(
    parent_scale: int,
    parent_ordinals: torch.Tensor,
    successor_masks: torch.Tensor,
    child_capacity: int,
) -> torch.Tensor:
    if parent_scale == 0:
        requested = parent_ordinals[successor_masks.bitwise_and(1).ne(0)]
        return requested[requested.lt(child_capacity)]
    slots = torch.arange(4, dtype=torch.int64, device=parent_ordinals.device)
    live = (
        successor_masks[:, None]
        .bitwise_and(torch.ones_like(slots)[None, :] << slots)
        .ne(0)
    )
    requested = (parent_ordinals[:, None] * 4 + slots[None, :])[live]
    return requested[requested.lt(child_capacity)]


class SparseCoefficientCursor:
    """Load only sampled Morton events and their one-level GT labels."""

    def __init__(self, header: SparseCoefficientStoreHeader) -> None:
        self.header = header
        self._mapped_scales: set[int] = set()

    def gather(
        self,
        scale: int,
        ordinals: torch.Tensor,
        *,
        device: torch.device | str,
    ) -> SparseCoefficientRows:
        """Gather requested events, synthesizing bounded zero false positives."""

        requested = ordinals.detach().to(device="cpu", dtype=torch.int64)
        directory = self.header.scales[scale]
        self._mapped_scales.add(scale)
        page_lasts = tuple(page.last_ordinal for page in directory.pages)
        requests_by_page: dict[int, list[int]] = {}
        for request_index, ordinal in enumerate(requested.tolist()):
            page_index = bisect_left(page_lasts, ordinal)
            if (
                page_index < len(directory.pages)
                and directory.pages[page_index].first_ordinal <= ordinal
            ):
                requests_by_page.setdefault(page_index, []).append(request_index)

        matches: list[tuple[int, int]] = []
        for page_index, request_indices in requests_by_page.items():
            page = directory.pages[page_index]
            page_ordinals = _read_range(
                directory.ordinals_path,
                dtype=torch.int64,
                start=page.row_start,
                count=page.row_count,
            )
            page_requests = requested[request_indices]
            positions = torch.searchsorted(page_ordinals, page_requests)
            clamped = positions.clamp(max=max(page.row_count - 1, 0))
            matched = positions.lt(page.row_count) & page_ordinals.index_select(
                0,
                clamped,
            ).eq(page_requests)
            matches.extend(
                (
                    request_indices[local_index],
                    page.row_start + int(clamped[local_index]),
                )
                for local_index in matched.nonzero().flatten().tolist()
            )
        matches.sort(key=lambda match: match[1])
        destinations = [match[0] for match in matches]
        file_positions = [match[1] for match in matches]
        width = directory.value_width
        values = torch.zeros(requested.shape[0], width, dtype=torch.float32)
        valid_counts = torch.full(
            (requested.shape[0],),
            width,
            dtype=torch.int32,
        )
        significant = torch.zeros(requested.shape[0], dtype=torch.bool)
        successor_masks = torch.zeros(requested.shape[0], dtype=torch.uint8)
        values[destinations] = _read_selected(
            directory.values_path,
            dtype=torch.float32,
            positions=file_positions,
            width=width,
        )
        valid_counts[destinations] = _read_selected(
            directory.valid_counts_path,
            dtype=torch.int32,
            positions=file_positions,
        ).flatten()
        significant[destinations] = _read_selected(
            directory.significant_path,
            dtype=torch.uint8,
            positions=file_positions,
        ).flatten().to(torch.bool)
        successor_masks[destinations] = _read_selected(
            directory.successor_masks_path,
            dtype=torch.uint8,
            positions=file_positions,
        ).flatten()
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
            count=directory.event_count,
        )
        return self.gather(0, ordinals, device=device)

    def advance(
        self,
        parent_scale: int,
        input_rows: SparseCoefficientRows,
        sampled_successor_masks: torch.Tensor,
        *,
        device: torch.device | str,
    ) -> SparseFrontierStep:
        """Reveal values at sampled edges and GT masks only one level beyond."""

        requested = _child_ordinals(
            parent_scale,
            input_rows.ordinals,
            sampled_successor_masks,
            self.header.scales[parent_scale + 1].capacity,
        )
        successor_rows = self.gather(
            parent_scale + 1,
            requested,
            device=device,
        )
        return SparseFrontierStep(
            scale=parent_scale,
            input_rows=input_rows,
            target_successor_masks=input_rows.successor_masks,
            sampled_successor_masks=sampled_successor_masks,
            successor_rows=successor_rows,
        )

    def exact_prefix(
        self,
        scale_count: int,
        *,
        device: torch.device | str,
    ) -> tuple[SparseCoefficientRows, ...]:
        """Load a short GT prefix without opening any deeper coefficient scale."""

        rows = self.roots(device=device)
        prefix = [rows]
        for parent_scale in range(scale_count - 1):
            step = self.advance(
                parent_scale,
                rows,
                rows.successor_masks,
                device=device,
            )
            rows = step.successor_rows
            prefix.append(rows)
        return tuple(prefix)


class SparseDocumentCursor(SparseCoefficientCursor):
    """Apply the same +1 frontier law to a procedural in-memory sparse tree."""

    def __init__(self, document: SparseMultiLODDocument) -> None:
        scales = tuple(
            SparseCoefficientScaleDirectory(
                event_count=rows.event_count,
                capacity=rows.capacity,
                value_width=rows.values.shape[-1],
                ordinals_path=Path(),
                valid_counts_path=Path(),
                significant_path=Path(),
                successor_masks_path=Path(),
                values_path=Path(),
                pages=(),
            )
            for rows in document.scales
        )
        super().__init__(
            SparseCoefficientStoreHeader(
                layout=document.layout,
                document_rms=float(document.document_rms),
                relative_epsilon=document.relative_epsilon,
                scales=scales,
                source_parameters=document.source_parameters,
            )
        )
        self.document = document
        self._mapped_scales = set()

    def gather(
        self,
        scale: int,
        ordinals: torch.Tensor,
        *,
        device: torch.device | str,
    ) -> SparseCoefficientRows:
        source = self.document.scales[scale]
        self._mapped_scales.add(scale)
        requested = ordinals.detach().to(
            device=source.ordinals.device,
            dtype=torch.int64,
        )
        positions = torch.searchsorted(source.ordinals, requested)
        clamped = positions.clamp(max=max(source.event_count - 1, 0))
        matched = (
            positions.lt(source.event_count)
            & source.ordinals.index_select(0, clamped).eq(requested)
        ) if source.event_count else torch.zeros_like(requested, dtype=torch.bool)
        matched_sources = clamped[matched]
        width = source.values.shape[-1]
        values = source.values.new_zeros(requested.shape[0], width)
        valid_counts = torch.full(
            (requested.shape[0],),
            width,
            dtype=torch.int32,
            device=requested.device,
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
        values[matched] = source.values.index_select(0, matched_sources)
        valid_counts[matched] = source.valid_counts.index_select(
            0,
            matched_sources,
        )
        significant[matched] = source.significant.index_select(
            0,
            matched_sources,
        )
        successor_masks[matched] = source.successor_masks.index_select(
            0,
            matched_sources,
        )
        return SparseCoefficientRows(
            values=values.to(device),
            ordinals=requested.to(device),
            valid_counts=valid_counts.to(device),
            significant=significant.to(device),
            successor_masks=successor_masks.to(device),
            capacity=source.capacity,
        )

    def roots(self, *, device: torch.device | str) -> SparseCoefficientRows:
        return self.gather(0, self.document.scales[0].ordinals, device=device)


__all__ = [
    "SPARSE_COEFFICIENT_STORE_FORMAT",
    "SparseCoefficientCursor",
    "SparseCoefficientPageDirectory",
    "SparseCoefficientScaleDirectory",
    "SparseCoefficientStoreHeader",
    "SparseCoefficientStoreWriter",
    "SparseDocumentCursor",
    "SparseFrontierStep",
    "open_sparse_coefficient_store",
    "write_sparse_coefficient_document",
]
