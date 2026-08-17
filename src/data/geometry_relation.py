"""Counted geometry measurements over explicit evaluation coordinates."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from .sdf_svg_metrics import (
    analyze_prepared_image_geometry,
    prepare_target_geometry,
)


class GeometryMeasurementRelation(NamedTuple):
    """Flat slice measurements plus counted evidence payloads."""

    descriptor_names: tuple[str, ...]
    rate_indices: np.ndarray
    control_indices: np.ndarray
    document_indices: np.ndarray
    descriptor_indices: np.ndarray
    level_indices: np.ndarray
    thresholds: np.ndarray
    target_support: np.ndarray
    reconstruction_support: np.ndarray
    metric_columns: dict[str, np.ndarray]
    sdf_shapes: np.ndarray
    sdf_offsets: np.ndarray
    target_sdf_values: np.ndarray
    reconstruction_sdf_values: np.ndarray
    target_segment_offsets: np.ndarray
    target_segments: np.ndarray
    reconstruction_segment_offsets: np.ndarray
    reconstruction_segments: np.ndarray


def _descriptor_and_level(name: str) -> tuple[str, int]:
    descriptor, level = name.rsplit("_level", 1)
    return descriptor, int(level)


def _offsets(lengths: Sequence[int]) -> np.ndarray:
    return np.concatenate((
        np.zeros(1, dtype=np.int64),
        np.cumsum(np.asarray(lengths, dtype=np.int64)),
    ))


def measure_geometry_coordinates(
    targets: Sequence[np.ndarray],
    reconstructions: Sequence[np.ndarray],
    *,
    document_indices: Sequence[int],
    rate_indices: Sequence[int],
    control_indices: Sequence[int],
    level_fractions: tuple[float, ...],
    texture_radii: tuple[int, ...],
    field_names: tuple[str, ...] | None,
    directions: int,
    eps: float,
) -> GeometryMeasurementRelation:
    """Measure one reconstruction per explicit coordinate without reduction."""

    target_images = tuple(
        np.asarray(target, dtype=np.float32) for target in targets
    )
    reconstruction_images = tuple(
        np.asarray(reconstruction, dtype=np.float32)
        for reconstruction in reconstructions
    )
    documents = np.asarray(document_indices, dtype=np.int64)
    rates = np.asarray(rate_indices, dtype=np.int64)
    controls = np.asarray(control_indices, dtype=np.int64)
    prepared = tuple(
        prepare_target_geometry(
            target,
            level_fractions=level_fractions,
            texture_radii=texture_radii,
            field_names=field_names,
            eps=eps,
        )
        for target in target_images
    )

    descriptor_ids: dict[str, int] = {}
    slice_rates = []
    slice_controls = []
    slice_documents = []
    slice_descriptors = []
    slice_levels = []
    thresholds = []
    target_support = []
    reconstruction_support = []
    metric_rows = []
    shapes = []
    target_sdfs = []
    reconstruction_sdfs = []
    target_segments = []
    reconstruction_segments = []

    for reconstruction, document, rate, control in zip(
        reconstruction_images,
        documents,
        rates,
        controls,
    ):
        geometry = analyze_prepared_image_geometry(
            reconstruction,
            prepared[int(document)],
            directions=directions,
        )
        for item in geometry.slices:
            descriptor, level = _descriptor_and_level(item.name)
            descriptor_id = descriptor_ids.setdefault(
                descriptor,
                len(descriptor_ids),
            )
            slice_rates.append(rate)
            slice_controls.append(control)
            slice_documents.append(document)
            slice_descriptors.append(descriptor_id)
            slice_levels.append(level)
            thresholds.append(item.threshold)
            target_support.append(float(item.target_mask.mean()))
            reconstruction_support.append(
                float(item.reconstruction_mask.mean())
            )
            metric_rows.append(item.statistics)
            shapes.append(item.target_sdf.shape)
            target_sdfs.append(item.target_sdf.reshape(-1))
            reconstruction_sdfs.append(item.reconstruction_sdf.reshape(-1))
            target_segments.append(item.target_segments)
            reconstruction_segments.append(item.reconstruction_segments)

    metric_names = tuple(sorted(metric_rows[0]))
    return GeometryMeasurementRelation(
        descriptor_names=tuple(descriptor_ids),
        rate_indices=np.asarray(slice_rates, dtype=np.int64),
        control_indices=np.asarray(slice_controls, dtype=np.int64),
        document_indices=np.asarray(slice_documents, dtype=np.int64),
        descriptor_indices=np.asarray(slice_descriptors, dtype=np.int64),
        level_indices=np.asarray(slice_levels, dtype=np.int64),
        thresholds=np.asarray(thresholds, dtype=np.float64),
        target_support=np.asarray(target_support, dtype=np.float64),
        reconstruction_support=np.asarray(
            reconstruction_support,
            dtype=np.float64,
        ),
        metric_columns={
            name: np.asarray(
                tuple(row[name] for row in metric_rows),
                dtype=np.float64,
            )
            for name in metric_names
        },
        sdf_shapes=np.asarray(shapes, dtype=np.int64),
        sdf_offsets=_offsets(tuple(values.size for values in target_sdfs)),
        target_sdf_values=np.concatenate(target_sdfs).astype(
            np.float32,
            copy=False,
        ),
        reconstruction_sdf_values=np.concatenate(
            reconstruction_sdfs
        ).astype(np.float32, copy=False),
        target_segment_offsets=_offsets(
            tuple(len(values) for values in target_segments)
        ),
        target_segments=np.concatenate(target_segments).astype(
            np.float32,
            copy=False,
        ),
        reconstruction_segment_offsets=_offsets(
            tuple(len(values) for values in reconstruction_segments)
        ),
        reconstruction_segments=np.concatenate(
            reconstruction_segments
        ).astype(np.float32, copy=False),
    )


def select_geometry_row(
    relation: GeometryMeasurementRelation,
    *,
    rate_index: int,
    control_index: int,
    document_index: int,
    descriptor_index: int,
    level_index: int,
) -> int:
    """Return the row selected by explicit relation coordinates."""

    matches = np.flatnonzero(
        (relation.rate_indices == rate_index)
        & (relation.control_indices == control_index)
        & (relation.document_indices == document_index)
        & (relation.descriptor_indices == descriptor_index)
        & (relation.level_indices == level_index)
    )
    if not len(matches):
        raise KeyError(
            "geometry relation has no row at the selected coordinates"
        )
    return int(matches[0])


__all__ = [
    "GeometryMeasurementRelation",
    "measure_geometry_coordinates",
    "select_geometry_row",
]
