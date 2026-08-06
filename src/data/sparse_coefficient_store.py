"""Indexed Morton-tree coefficient storage and bounded frontier loading."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import NamedTuple

import torch

from .coefficients import CoefficientLayout
from .sparse_multilod import (
    SparseCoefficientRows,
    SparseMultiLODDocument,
)


SPARSE_COEFFICIENT_STORE_FORMAT = "attn_demo_sparse_haar_tree_v1"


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


@dataclass(frozen=True, slots=True)
class SparseCoefficientStoreHeader:
    """Self-describing geometry whose size grows only with scale count."""

    layout: CoefficientLayout
    document_rms: float
    relative_epsilon: float
    scales: tuple[SparseCoefficientScaleDirectory, ...]
    source_parameters: Mapping[str, object] | None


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
        source_parameters: Mapping[str, object] | None = None,
    ) -> None:
        destination.mkdir(parents=True, exist_ok=False)
        self.destination = destination
        self.layout = layout
        self.document_rms = document_rms
        self.relative_epsilon = relative_epsilon
        self.source_parameters = source_parameters
        self._scale_counts = [0] * (layout.levels + 1)
        self._scale_capacities = [0] * (layout.levels + 1)
        self._scale_widths = [0] * (layout.levels + 1)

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

    def finalize(self) -> Path:
        """Publish the small scale directory after all pages are durable."""

        manifest = {
            "format": SPARSE_COEFFICIENT_STORE_FORMAT,
            "layout": _layout_mapping(self.layout),
            "document_rms": self.document_rms,
            "relative_epsilon": self.relative_epsilon,
            "source_parameters": self.source_parameters,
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
                }
                for scale, count in enumerate(self._scale_counts)
            ],
        }
        pending = self.destination / "manifest.json.pending"
        pending.write_text(json.dumps(manifest, sort_keys=True))
        manifest_path = self.destination / "manifest.json"
        pending.replace(manifest_path)
        return manifest_path


def write_sparse_coefficient_document(
    document: SparseMultiLODDocument,
    destination: Path,
    *,
    source_parameters: Mapping[str, object] | None = None,
) -> Path:
    """Write an existing sparse document without densifying any scale."""

    writer = SparseCoefficientStoreWriter(
        destination,
        layout=document.layout,
        document_rms=float(document.document_rms),
        relative_epsilon=document.relative_epsilon,
        source_parameters=source_parameters,
    )
    for scale, rows in enumerate(document.scales):
        writer.append_scale_rows(scale, rows)
    return writer.finalize()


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


def _mapped_tensor(
    path: Path,
    *,
    dtype: torch.dtype,
    size: int,
) -> torch.Tensor:
    return (
        torch.empty(0, dtype=dtype)
        if size == 0
        else torch.from_file(str(path), shared=False, size=size, dtype=dtype)
    )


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
        self._mapped_scales: dict[int, SparseCoefficientRows] = {}

    def _map_scale(self, scale: int) -> SparseCoefficientRows:
        if scale not in self._mapped_scales:
            directory = self.header.scales[scale]
            count = directory.event_count
            width = directory.value_width
            self._mapped_scales[scale] = SparseCoefficientRows(
                values=_mapped_tensor(
                    directory.values_path,
                    dtype=torch.float32,
                    size=count * width,
                ).reshape(count, width),
                ordinals=_mapped_tensor(
                    directory.ordinals_path,
                    dtype=torch.int64,
                    size=count,
                ),
                valid_counts=_mapped_tensor(
                    directory.valid_counts_path,
                    dtype=torch.int32,
                    size=count,
                ),
                significant=_mapped_tensor(
                    directory.significant_path,
                    dtype=torch.uint8,
                    size=count,
                ).to(torch.bool),
                successor_masks=_mapped_tensor(
                    directory.successor_masks_path,
                    dtype=torch.uint8,
                    size=count,
                ),
                capacity=directory.capacity,
            )
        return self._mapped_scales[scale]

    def gather(
        self,
        scale: int,
        ordinals: torch.Tensor,
        *,
        device: torch.device | str,
    ) -> SparseCoefficientRows:
        """Gather requested events, synthesizing bounded zero false positives."""

        requested = ordinals.detach().to(device="cpu", dtype=torch.int64)
        source = self._map_scale(scale)
        positions = torch.searchsorted(source.ordinals, requested)
        clamped = positions.clamp(max=max(source.event_count - 1, 0))
        matched = (
            positions.lt(source.event_count)
            & source.ordinals.index_select(0, clamped).eq(requested)
        ) if source.event_count else torch.zeros_like(requested, dtype=torch.bool)
        matched_sources = clamped[matched]
        width = self.header.scales[scale].value_width
        values = torch.zeros(requested.shape[0], width, dtype=torch.float32)
        valid_counts = torch.full(
            (requested.shape[0],),
            width,
            dtype=torch.int32,
        )
        significant = torch.zeros(requested.shape[0], dtype=torch.bool)
        successor_masks = torch.zeros(requested.shape[0], dtype=torch.uint8)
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
            capacity=self.header.scales[scale].capacity,
        )

    def roots(self, *, device: torch.device | str) -> SparseCoefficientRows:
        """Load the compact approximation forest and its first GT edge bits."""

        source = self._map_scale(0)
        return self.gather(0, source.ordinals, device=device)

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
        self._mapped_scales = {
            scale: rows for scale, rows in enumerate(document.scales)
        }

    def gather(
        self,
        scale: int,
        ordinals: torch.Tensor,
        *,
        device: torch.device | str,
    ) -> SparseCoefficientRows:
        source = self.document.scales[scale]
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


__all__ = [
    "SPARSE_COEFFICIENT_STORE_FORMAT",
    "SparseCoefficientCursor",
    "SparseCoefficientScaleDirectory",
    "SparseCoefficientStoreHeader",
    "SparseCoefficientStoreWriter",
    "SparseDocumentCursor",
    "SparseFrontierStep",
    "open_sparse_coefficient_store",
    "write_sparse_coefficient_document",
]
