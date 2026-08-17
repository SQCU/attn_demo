"""Lift geometry measurements over explicit rate and control coordinates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

from codec.export_metrics import resize_terminal_image, thumbnail
from src.data.geometry_relation import (
    GeometryMeasurementRelation,
    measure_geometry_coordinates,
)


_FAMILIES = (
    ("", "ordinary"),
    ("boundary_", "boundary"),
    ("texture_", "texture"),
    ("texture_envelope_", "texture_envelope"),
    ("texture_region_", "texture_region"),
    ("texture_partition_", "texture_partition"),
    ("texture_structure_", "texture_structure"),
)


class GeometryStatisticalResult(NamedTuple):
    """Raw geometry relation and terminal compatibility views."""

    relation: GeometryMeasurementRelation
    document_columns: dict[str, np.ndarray]
    control_columns: dict[str, dict[str, np.ndarray]]
    sample_keys: tuple[int, ...]
    shapes: tuple[tuple[int, int], ...]
    control_names: tuple[str, ...]


def _family_indices(relation: GeometryMeasurementRelation) -> np.ndarray:
    descriptor_families = []
    for descriptor in relation.descriptor_names:
        if descriptor.startswith("boundary_"):
            family = 1
        elif descriptor.startswith("texture_rgb_radius"):
            family = 2
        elif descriptor.startswith("texture_envelope_"):
            family = 3
        elif descriptor.startswith("texture_region_"):
            family = 4
        elif descriptor.startswith("texture_partition_"):
            family = 5
        elif descriptor.startswith("texture_structure_"):
            family = 6
        else:
            family = 0
        descriptor_families.append(family)
    return np.asarray(descriptor_families, dtype=np.int64)[
        relation.descriptor_indices
    ]


def _segmented_means(
    relation: GeometryMeasurementRelation,
    *,
    mask: np.ndarray,
    outer_indices: np.ndarray,
    outer_count: int,
    document_count: int,
) -> dict[str, np.ndarray]:
    family_indices = _family_indices(relation)[mask]
    documents = relation.document_indices[mask]
    outer = outer_indices[mask]
    flat = (
        family_indices * outer_count * document_count
        + outer * document_count
        + documents
    )
    shape = (len(_FAMILIES), outer_count, document_count)
    counts = np.zeros(np.prod(shape), dtype=np.int64)
    np.add.at(counts, flat, 1)
    counts = counts.reshape(shape)
    columns = {}
    for metric, values in relation.metric_columns.items():
        sums = np.zeros(np.prod(shape), dtype=np.float64)
        np.add.at(sums, flat, values[mask])
        means = np.divide(
            sums.reshape(shape),
            counts,
            out=np.full(shape, np.nan, dtype=np.float64),
            where=counts > 0,
        )
        for family, (prefix, _) in enumerate(_FAMILIES):
            columns[f"{prefix}{metric}"] = means[family]
    columns["sdf_svg_slice_count"] = counts[0].astype(np.float64)
    return columns


def _terminal_images(
    targets: Sequence[np.ndarray],
    reconstruction_rates: Sequence[Sequence[np.ndarray]],
    *,
    take: int,
    side: int,
) -> tuple[
    tuple[np.ndarray, ...],
    tuple[tuple[np.ndarray, ...], ...],
    tuple[tuple[int, int], ...],
]:
    target_images = []
    rate_images = [[] for _ in reconstruction_rates]
    shapes = []
    for document in range(take):
        target = np.asarray(targets[document], dtype=np.float32)
        height, width = target.shape[-2:]
        longest = max(height, width)
        if longest > side:
            scale = side / longest
            height = max(1, round(height * scale))
            width = max(1, round(width * scale))
            target = resize_terminal_image(target, height, width)
        target_images.append(target)
        shapes.append((height, width))
        for rate, reconstructions in enumerate(reconstruction_rates):
            reconstruction = np.asarray(
                reconstructions[document],
                dtype=np.float32,
            )
            if reconstruction.shape[-2:] != (height, width):
                reconstruction = resize_terminal_image(
                    reconstruction,
                    height,
                    width,
                )
            rate_images[rate].append(reconstruction)
    return (
        tuple(target_images),
        tuple(tuple(rate) for rate in rate_images),
        tuple(shapes),
    )


def measure_geometry_relation(
    target_images: Sequence[np.ndarray],
    reconstruction_rates: Sequence[Sequence[np.ndarray]],
    *,
    sample_keys: Sequence[int],
    configuration: Mapping[str, object],
) -> GeometryStatisticalResult:
    """Return one geometry relation over reconstruction and null controls."""

    views = len(target_images)
    take = min(int(configuration["geometry_views"]), views)
    targets, reconstructions, shapes = _terminal_images(
        target_images,
        reconstruction_rates,
        take=take,
        side=int(configuration["geometry_side"]),
    )
    configured_fields = configuration["geometry_field_names"]
    field_names = (
        None
        if configured_fields is None
        else tuple(str(name) for name in configured_fields)
    )
    configured_nulls = configuration["geometry_null_names"]
    candidates = {
        "wrong_image": tuple(
            targets[(document + max(1, take // 2)) % take]
            if targets[(document + max(1, take // 2)) % take].shape
            == targets[document].shape
            else resize_terminal_image(
                targets[(document + max(1, take // 2)) % take],
                targets[document].shape[-2],
                targets[document].shape[-1],
            )
            for document in range(take)
        ),
        "per_image_channel_mean": tuple(
            np.broadcast_to(
                target.mean(axis=(-2, -1), keepdims=True),
                target.shape,
            )
            for target in targets
        ),
        "black": tuple(np.zeros_like(target) for target in targets),
        "oracle_8x8_thumbnail": tuple(
            thumbnail(target[None])[0] for target in targets
        ),
    }
    selected = (
        tuple(candidates)
        if configured_nulls is None
        else (
            "wrong_image",
            *tuple(
                str(name)
                for name in configured_nulls
                if name != "wrong_image"
            ),
        )
    )
    rate_count = len(reconstructions)
    pair_reconstructions = []
    documents = []
    rates = []
    controls = []
    for rate, images in enumerate(reconstructions):
        pair_reconstructions.extend(images)
        documents.extend(range(take))
        rates.extend((rate,) * take)
        controls.extend((0,) * take)
    for control, name in enumerate(selected, start=1):
        pair_reconstructions.extend(candidates[name])
        documents.extend(range(take))
        rates.extend((-1,) * take)
        controls.extend((control,) * take)

    relation = measure_geometry_coordinates(
        targets,
        pair_reconstructions,
        document_indices=documents,
        rate_indices=rates,
        control_indices=controls,
        level_fractions=tuple(
            float(value)
            for value in configuration["geometry_level_fractions"]
        ),
        texture_radii=tuple(
            int(value)
            for value in configuration["geometry_texture_radii"]
        ),
        field_names=field_names,
        directions=int(configuration["geometry_directions"]),
        eps=float(configuration["geometry_epsilon"]),
    )
    actual = relation.control_indices == 0
    document_columns = _segmented_means(
        relation,
        mask=actual,
        outer_indices=relation.rate_indices,
        outer_count=rate_count,
        document_count=take,
    )
    control_columns = {}
    for control, name in enumerate(selected, start=1):
        mask = relation.control_indices == control
        control_columns[name] = {
            metric: values[0]
            for metric, values in _segmented_means(
                relation,
                mask=mask,
                outer_indices=np.zeros_like(relation.rate_indices),
                outer_count=1,
                document_count=take,
            ).items()
        }
    return GeometryStatisticalResult(
        relation=relation,
        document_columns=document_columns,
        control_columns=control_columns,
        sample_keys=tuple(int(value) for value in sample_keys[:take]),
        shapes=shapes,
        control_names=selected,
    )


__all__ = ["GeometryStatisticalResult", "measure_geometry_relation"]
