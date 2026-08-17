"""Compose document-preserving SDF, contour, volume, and texture columns."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from codec.export_metrics import resize_terminal_image, thumbnail
from codec.statistical_relation import expand_document_subset
from src.data.sdf_svg_metrics import evaluate_geometry_ragged


def measure_geometry_relation(
    target_images: Sequence[np.ndarray],
    reconstruction_rates: Sequence[Sequence[np.ndarray]],
    *,
    geometry_views: int,
    geometry_side: int,
    geometry_workers: int,
    geometry_directions: int,
    geometry_level_fractions: tuple[float, ...],
    geometry_texture_radii: tuple[int, ...],
    geometry_field_names: tuple[str, ...] | None,
    geometry_null_names: tuple[str, ...] | None,
    geometry_eps: float,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, dict[str, np.ndarray]],
    tuple[tuple[int, int], ...],
    tuple[str, ...],
]:
    """Return geometry columns, control columns, and their explicit axes."""

    views = len(target_images)
    take = min(geometry_views, views)
    geometry_targets = []
    geometry_reconstructions = [[] for _ in reconstruction_rates]
    geometry_shapes = []

    for view in range(take):
        target = target_images[view]
        height, width = target.shape[-2:]
        longest = max(height, width)
        if longest > geometry_side:
            scale = geometry_side / longest
            height = max(1, round(height * scale))
            width = max(1, round(width * scale))
            target = resize_terminal_image(target, height, width)
        geometry_targets.append(target)
        geometry_shapes.append((height, width))
        for rate, reconstructions in enumerate(reconstruction_rates):
            reconstruction = reconstructions[view]
            if reconstruction.shape[-2:] != (height, width):
                reconstruction = resize_terminal_image(
                    reconstruction,
                    height,
                    width,
                )
            geometry_reconstructions[rate].append(reconstruction)

    targets = tuple(geometry_targets)
    values = evaluate_geometry_ragged(
        tuple(tuple(rate) for rate in geometry_reconstructions),
        targets,
        level_fractions=geometry_level_fractions,
        texture_radii=geometry_texture_radii,
        field_names=geometry_field_names,
        directions=geometry_directions,
        workers=geometry_workers,
        eps=geometry_eps,
    )

    shift = max(1, take // 2)
    wrong_images = []
    for view, target in enumerate(targets):
        wrong = targets[(view + shift) % take]
        if wrong.shape[-2:] != target.shape[-2:]:
            wrong = resize_terminal_image(
                wrong,
                target.shape[-2],
                target.shape[-1],
            )
        wrong_images.append(wrong)
    candidates = {
        "wrong_image": tuple(wrong_images),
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
        if geometry_null_names is None
        else (
            "wrong_image",
            *tuple(name for name in geometry_null_names if name != "wrong_image"),
        )
    )
    null_values = evaluate_geometry_ragged(
        tuple(candidates[name] for name in selected),
        targets,
        level_fractions=geometry_level_fractions,
        texture_radii=geometry_texture_radii,
        field_names=geometry_field_names,
        directions=geometry_directions,
        workers=geometry_workers,
        eps=geometry_eps,
    )
    expanded_nulls = expand_document_subset(
        null_values,
        document_count=views,
    )
    controls = {
        control: {
            metric: column[index]
            for metric, column in expanded_nulls.items()
        }
        for index, control in enumerate(selected)
    }
    return (
        expand_document_subset(values, document_count=views),
        controls,
        tuple(geometry_shapes),
        selected,
    )


__all__ = ["measure_geometry_relation"]

