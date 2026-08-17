"""Device-resident geometric descriptions of bounded image fields."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .device_image_geometry import device_image_validity
from .device_image_relation import device_image_controls
from .sparse_haar_device_view import SparseHaarDeviceView


class DeviceGeometryMeasurementRelation(NamedTuple):
    """Unreduced field/level geometry columns and evidence payloads."""

    descriptor_names: tuple[str, ...]
    control_names: tuple[str, ...]
    rate_indices: torch.Tensor
    control_indices: torch.Tensor
    document_indices: torch.Tensor
    descriptor_indices: torch.Tensor
    level_indices: torch.Tensor
    metric_columns: dict[str, torch.Tensor]
    target_fields: torch.Tensor
    reconstruction_fields: torch.Tensor
    target_thresholds: torch.Tensor
    reconstruction_thresholds: torch.Tensor


def _validity(image_sizes: torch.Tensor, side: int) -> torch.Tensor:
    return device_image_validity(image_sizes, side)[0]


def _shift_validity(
    height: int,
    width: int,
    dy: int,
    dx: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    rows = torch.arange(height, device=device)
    columns = torch.arange(width, device=device)
    source_rows = rows - dy
    source_columns = columns - dx
    return (
        (source_rows[:, None] >= 0)
        & (source_rows[:, None] < height)
        & (source_columns[None, :] >= 0)
        & (source_columns[None, :] < width)
    )


def _nearest_feature_coordinates(features: torch.Tensor) -> torch.Tensor:
    """Jump-flood arbitrary binary fields without a host image boundary."""

    height, width = features.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(height, device=features.device, dtype=torch.float32),
        torch.arange(width, device=features.device, dtype=torch.float32),
        indexing="ij",
    )
    grid = torch.stack((y, x), dim=-1)
    missing = torch.full_like(grid, -1.0)
    coordinates = torch.where(features[..., None], grid, missing)
    infinity = torch.full(features.shape, torch.inf, device=features.device)
    distance = torch.where(features, torch.zeros_like(infinity), infinity)
    step = 1 << max(height, width).bit_length() - 1
    while step:
        for dy, dx in (
            (-step, -step),
            (-step, 0),
            (-step, step),
            (0, -step),
            (0, step),
            (step, -step),
            (step, 0),
            (step, step),
        ):
            candidate = torch.roll(
                coordinates,
                shifts=(dy, dx),
                dims=(-3, -2),
            )
            candidate_live = (
                candidate[..., 0].ge(0)
                & _shift_validity(
                    height,
                    width,
                    dy,
                    dx,
                    device=features.device,
                )
            )
            candidate_distance = (
                (grid[..., 0] - candidate[..., 0]).square()
                + (grid[..., 1] - candidate[..., 1]).square()
            )
            improve = candidate_live & candidate_distance.lt(distance)
            coordinates = torch.where(
                improve[..., None], candidate, coordinates
            )
            distance = torch.where(improve, candidate_distance, distance)
        step >>= 1
    return coordinates


def _distance_to(features: torch.Tensor) -> torch.Tensor:
    coordinates = _nearest_feature_coordinates(features)
    height, width = features.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(height, device=features.device, dtype=torch.float32),
        torch.arange(width, device=features.device, dtype=torch.float32),
        indexing="ij",
    )
    squared = (
        (y - coordinates[..., 0]).square()
        + (x - coordinates[..., 1]).square()
    )
    diagonal = float((height * height + width * width) ** 0.5)
    return torch.where(
        coordinates[..., 0].ge(0),
        squared.sqrt() / diagonal,
        torch.ones_like(squared),
    )


def _signed_distance(
    masks: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    foreground = masks & valid
    background = (~masks) & valid
    return torch.where(
        masks,
        -_distance_to(background),
        _distance_to(foreground),
    )


def _zero_contour(masks: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    contour = torch.zeros_like(masks)
    vertical = (
        masks[..., 1:, :].ne(masks[..., :-1, :])
        & valid[..., 1:, :]
        & valid[..., :-1, :]
    )
    horizontal = (
        masks[..., :, 1:].ne(masks[..., :, :-1])
        & valid[..., :, 1:]
        & valid[..., :, :-1]
    )
    contour[..., 1:, :] |= vertical
    contour[..., :-1, :] |= vertical
    contour[..., :, 1:] |= horizontal
    contour[..., :, :-1] |= horizontal
    return contour


def _masked_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    weights = mask.to(values.dtype)
    return (values * weights).sum(dim=(-2, -1)) / weights.sum(
        dim=(-2, -1)
    ).clamp_min(1.0)


def _sdf_svg_metrics(
    target_masks: torch.Tensor,
    candidate_masks: torch.Tensor,
    valid: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compare signed fields and their zero-set vector contours on device."""

    target_sdf = _signed_distance(target_masks, valid)
    candidate_sdf = _signed_distance(candidate_masks, valid)
    target_contour = _zero_contour(target_masks, valid)
    candidate_contour = _zero_contour(candidate_masks, valid)
    target_sdf = target_sdf.expand_as(candidate_sdf)
    target_contour = target_contour.expand_as(candidate_contour)
    valid = valid.expand_as(candidate_masks)

    sdf_l1 = _masked_mean((target_sdf - candidate_sdf).abs(), valid)
    contour_transport = 0.5 * (
        _masked_mean(target_sdf.abs(), candidate_contour)
        + _masked_mean(candidate_sdf.abs(), target_contour)
    )
    target_perimeter = target_contour.to(torch.float32).sum(dim=(-2, -1))
    candidate_perimeter = candidate_contour.to(torch.float32).sum(
        dim=(-2, -1)
    )
    perimeter_mismatch = (
        target_perimeter - candidate_perimeter
    ).abs() / target_perimeter.clamp_min(1.0)
    target_area = (target_masks & valid).to(torch.float32).sum(
        dim=(-2, -1)
    )
    candidate_area = (candidate_masks & valid).to(torch.float32).sum(
        dim=(-2, -1)
    )
    area_mismatch = (target_area - candidate_area).abs() / target_area.clamp_min(
        1.0
    )

    flattened_valid = valid.reshape(*valid.shape[:-2], -1)
    target_sorted = torch.where(
        flattened_valid,
        target_sdf.reshape(*target_sdf.shape[:-2], -1),
        torch.inf,
    ).sort(dim=-1).values
    candidate_sorted = torch.where(
        flattened_valid,
        candidate_sdf.reshape(*candidate_sdf.shape[:-2], -1),
        torch.inf,
    ).sort(dim=-1).values
    rank_valid = torch.arange(
        flattened_valid.shape[-1], device=flattened_valid.device
    ).lt(flattened_valid.sum(dim=-1, keepdim=True))
    volume_w1 = _masked_mean(
        (target_sorted - candidate_sorted).abs().nan_to_num(posinf=0.0)[
            ..., None, :
        ],
        rank_valid[..., None, :],
    )
    transport = (contour_transport + volume_w1 + sdf_l1) / 3.0
    return {
        "sdf_svg_transport_distance": transport,
        "sdf_svg_contour_transport": contour_transport,
        "sdf_svg_contour_w1": contour_transport,
        "sdf_svg_perimeter_mismatch": perimeter_mismatch,
        "sdf_svg_volume_transport": volume_w1,
        "sdf_svg_volume_w1": volume_w1,
        "sdf_svg_area_mismatch": area_mismatch,
        "sdf_svg_sdf_l1": sdf_l1,
    }


def _fields(
    values: torch.Tensor,
    projection: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    fields = torch.einsum("fc,qdchw->qdfhw", projection, values)
    expanded_valid = valid[None, :, None]
    minimum = torch.where(
        expanded_valid,
        fields,
        torch.full_like(fields, torch.inf),
    ).amin(dim=(-2, -1), keepdim=True)
    maximum = torch.where(
        expanded_valid,
        fields,
        torch.full_like(fields, -torch.inf),
    ).amax(dim=(-2, -1), keepdim=True)
    return torch.where(
        expanded_valid,
        (fields - minimum) / (maximum - minimum).clamp_min(1.0e-12),
        0.0,
    )


def _thresholds(
    fields: torch.Tensor,
    level_fractions: torch.Tensor,
) -> torch.Tensor:
    return level_fractions.reshape(1, 1, 1, -1).expand(
        fields.shape[0], fields.shape[1], fields.shape[2], -1
    )


def _describe(
    fields: torch.Tensor,
    valid: torch.Tensor,
    thresholds: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    side = fields.shape[-1]
    coordinates = (
        (torch.arange(side, device=fields.device, dtype=torch.float32) + 0.5)
        / side
        * 2.0
        - 1.0
    )
    y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    masks = (
        fields[:, :, :, None] >= thresholds[:, :, :, :, None, None]
    ) & valid[None, :, None, None]
    weights = masks.to(torch.float32)
    mass = weights.sum(dim=(-2, -1)).clamp_min(1.0)
    centroid_x = (weights * x).sum(dim=(-2, -1)) / mass
    centroid_y = (weights * y).sum(dim=(-2, -1)) / mass
    centered_x = x - centroid_x[..., None, None]
    centered_y = y - centroid_y[..., None, None]
    covariance_xx = (weights * centered_x.square()).sum(
        dim=(-2, -1)
    ) / mass
    covariance_xy = (weights * centered_x * centered_y).sum(
        dim=(-2, -1)
    ) / mass
    covariance_yy = (weights * centered_y.square()).sum(
        dim=(-2, -1)
    ) / mass
    boundary = (
        (masks[..., 1:, :] != masks[..., :-1, :])
        .to(torch.float32)
        .sum(dim=(-2, -1))
        + (masks[..., :, 1:] != masks[..., :, :-1])
        .to(torch.float32)
        .sum(dim=(-2, -1))
    )
    moments = torch.stack(
        (
            centroid_x,
            centroid_y,
            covariance_xx,
            covariance_xy,
            covariance_yy,
        ),
        dim=-1,
    )
    return masks, mass, boundary, moments


def _coordinate_columns(
    rates: int,
    controls: int,
    documents: int,
    descriptors: int,
    levels: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    actual_shape = (rates, documents, descriptors, levels)
    control_shape = (controls, documents, descriptors, levels)
    actual_rate = torch.arange(rates, device=device).reshape(
        rates, 1, 1, 1
    ).expand(actual_shape)
    control_rate = torch.full(
        control_shape, -1, dtype=torch.int64, device=device
    )
    actual_control = torch.zeros(
        actual_shape, dtype=torch.int64, device=device
    )
    control_ids = torch.arange(
        1, controls + 1, device=device
    ).reshape(controls, 1, 1, 1).expand(control_shape)
    actual_document = torch.arange(documents, device=device).reshape(
        1, documents, 1, 1
    ).expand(actual_shape)
    control_document = torch.arange(documents, device=device).reshape(
        1, documents, 1, 1
    ).expand(control_shape)
    actual_descriptor = torch.arange(descriptors, device=device).reshape(
        1, 1, descriptors, 1
    ).expand(actual_shape)
    control_descriptor = torch.arange(descriptors, device=device).reshape(
        1, 1, descriptors, 1
    ).expand(control_shape)
    actual_level = torch.arange(levels, device=device).reshape(
        1, 1, 1, levels
    ).expand(actual_shape)
    control_level = torch.arange(levels, device=device).reshape(
        1, 1, 1, levels
    ).expand(control_shape)
    return tuple(
        torch.cat((actual.reshape(-1), control.reshape(-1)))
        for actual, control in (
            (actual_rate, control_rate),
            (actual_control, control_ids),
            (actual_document, control_document),
            (actual_descriptor, control_descriptor),
            (actual_level, control_level),
        )
    )


def measure_device_geometry_relation(
    targets: SparseHaarDeviceView,
    reconstructions: SparseHaarDeviceView,
    *,
    field_projection: torch.Tensor,
    descriptor_names: tuple[str, ...],
    level_fractions: torch.Tensor,
) -> DeviceGeometryMeasurementRelation:
    """Describe and compare every rate/control through one device program."""

    target_values = targets.values[:1]
    control_names, control_values = device_image_controls(targets)
    candidates = torch.cat((reconstructions.values, control_values), dim=0)
    valid = _validity(targets.image_sizes, target_values.shape[-1])
    target_fields = _fields(target_values, field_projection, valid)
    candidate_fields = _fields(candidates, field_projection, valid)
    target_thresholds = _thresholds(target_fields, level_fractions)
    candidate_thresholds = _thresholds(candidate_fields, level_fractions)
    target_description = _describe(
        target_fields, valid, target_thresholds
    )
    candidate_description = _describe(
        candidate_fields, valid, candidate_thresholds
    )
    target_mask, target_mass, target_boundary, target_moments = (
        target_description
    )
    (
        candidate_mask,
        candidate_mass,
        candidate_boundary,
        candidate_moments,
    ) = candidate_description
    target_mask = target_mask.expand(candidate_mask.shape[0], -1, -1, -1, -1, -1)
    target_mass = target_mass.expand_as(candidate_mass)
    target_boundary = target_boundary.expand_as(candidate_boundary)
    target_moments = target_moments.expand_as(candidate_moments)
    union = (target_mask | candidate_mask).to(torch.float32).sum(
        dim=(-2, -1)
    )
    intersection = (target_mask & candidate_mask).to(torch.float32).sum(
        dim=(-2, -1)
    )
    field_mse = (
        (candidate_fields - target_fields).square()
        * valid[None, :, None].to(torch.float32)
    ).sum(dim=(-2, -1)) / valid.sum(dim=(-2, -1))[None, :, None].clamp_min(1)
    field_mse = field_mse[..., None].expand_as(candidate_mass)
    metric_values = {
        "normalized_field_mse": field_mse,
        "support_jaccard_error": 1.0
        - intersection / union.clamp_min(1.0),
        "support_mass_relative_error": (
            candidate_mass - target_mass
        ).abs() / target_mass.clamp_min(1.0),
        "boundary_mass_relative_error": (
            candidate_boundary - target_boundary
        ).abs() / target_boundary.clamp_min(1.0),
        "centroid_distance": (
            candidate_moments[..., :2] - target_moments[..., :2]
        ).square().sum(dim=-1).sqrt(),
        "spatial_covariance_error": (
            candidate_moments[..., 2:] - target_moments[..., 2:]
        ).square().sum(dim=-1).sqrt(),
        **_sdf_svg_metrics(
            target_mask,
            candidate_mask,
            valid[None, :, None, None],
        ),
    }
    rates = reconstructions.values.shape[0]
    controls = len(control_names)
    actual_rows = rates
    rate_indices, control_indices, document_indices, descriptor_indices, level_indices = (
        _coordinate_columns(
            rates,
            controls,
            target_values.shape[1],
            field_projection.shape[0],
            level_fractions.shape[0],
            target_values.device,
        )
    )
    return DeviceGeometryMeasurementRelation(
        descriptor_names=descriptor_names,
        control_names=control_names,
        rate_indices=rate_indices,
        control_indices=control_indices,
        document_indices=document_indices,
        descriptor_indices=descriptor_indices,
        level_indices=level_indices,
        metric_columns={
            name: torch.cat((
                values[:actual_rows].reshape(-1),
                values[actual_rows:].reshape(-1),
            ))
            for name, values in metric_values.items()
        },
        target_fields=target_fields,
        reconstruction_fields=candidate_fields,
        target_thresholds=target_thresholds,
        reconstruction_thresholds=candidate_thresholds,
    )


__all__ = [
    "DeviceGeometryMeasurementRelation",
    "measure_device_geometry_relation",
]
