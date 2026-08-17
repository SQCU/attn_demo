"""Compose device image and geometry leaves over one retained relation."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import NamedTuple

import torch

from src.data.device_geometry_relation import (
    DeviceGeometryMeasurementRelation,
    measure_device_geometry_relation,
)
from src.data.device_image_relation import (
    DeviceImageMeasurementRelation,
    measure_device_image_relation,
)
from src.data.sparse_haar_device_view import SparseHaarDeviceView


class DeviceStatisticalEvaluation(NamedTuple):
    """Unreduced device relations sharing sample/rate/control axes."""

    image: DeviceImageMeasurementRelation
    geometry: DeviceGeometryMeasurementRelation


def evaluate_device_statistical_relation(
    targets: SparseHaarDeviceView,
    reconstructions: SparseHaarDeviceView,
    *,
    sample_keys: torch.Tensor,
    retained_embeddings: torch.Tensor,
    continuous_payload_values: torch.Tensor,
    configuration: Mapping[str, object],
) -> DeviceStatisticalEvaluation:
    """Measure the complete relation without a host metric boundary."""

    image = measure_device_image_relation(
        targets,
        reconstructions,
        sample_keys=sample_keys,
        retained_embeddings=retained_embeddings,
        continuous_payload_values=continuous_payload_values,
        histogram_bins=int(configuration["histogram_bins"]),
        eps=float(configuration["image_metric_epsilon"]),
        color_support_acceptance_margin=float(
            configuration["color_support_acceptance_margin"]
        ),
        covariance_lag_radius=int(configuration["covariance_lag_radius"]),
    )
    projection = torch.as_tensor(
        configuration["geometry_device_field_projection"],
        dtype=torch.float32,
        device=targets.values.device,
    )
    descriptor_names = tuple(
        str(value)
        for value in configuration["geometry_device_descriptor_names"]
    )
    level_fractions = torch.as_tensor(
        configuration["geometry_level_fractions"],
        dtype=torch.float32,
        device=targets.values.device,
    )
    direction_count = int(configuration["geometry_directions"])
    angles = (
        torch.arange(
            direction_count,
            dtype=torch.float32,
            device=targets.values.device,
        )
        * (2.0 * math.pi / direction_count)
    )
    directions = torch.stack((angles.cos(), angles.sin()), dim=-1)
    geometry = measure_device_geometry_relation(
        targets,
        reconstructions,
        field_projection=projection,
        descriptor_names=descriptor_names,
        level_fractions=level_fractions,
        hull_directions=directions,
    )
    return DeviceStatisticalEvaluation(image=image, geometry=geometry)


__all__ = [
    "DeviceStatisticalEvaluation",
    "evaluate_device_statistical_relation",
]
