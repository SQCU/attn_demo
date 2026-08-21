"""Device-resident image measurements over explicit evaluation coordinates."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from .device_image_geometry import device_image_validity
from .sparse_haar_device_view import SparseHaarDeviceView


class DeviceImageMeasurementRelation(NamedTuple):
    """Flat coordinate columns and unreduced device metric columns."""

    control_names: tuple[str, ...]
    sample_keys: torch.Tensor
    rate_indices: torch.Tensor
    control_indices: torch.Tensor
    document_indices: torch.Tensor
    scale_depths: torch.Tensor
    retained_embeddings: torch.Tensor
    continuous_payload_values: torch.Tensor
    metric_columns: dict[str, torch.Tensor]
    target_rgb_histograms: torch.Tensor
    reconstruction_rgb_histograms: torch.Tensor
    reconstruction_normalized_covariance: torch.Tensor
    absolute_error_normalized_covariance: torch.Tensor


def _validity(
    image_sizes: torch.Tensor,
    side: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return device_image_validity(image_sizes, side)


def _grouped_histogram(
    indices: torch.Tensor,
    weights: torch.Tensor,
    bins: int,
) -> torch.Tensor:
    leading = indices.shape[:-2]
    groups = math.prod(leading)
    offsets = (
        torch.arange(groups, device=indices.device, dtype=torch.int64)
        .reshape(*leading, 1, 1)
        * bins
    )
    flat_indices = (indices.to(torch.int64) + offsets).reshape(-1)
    flat_weights = weights.expand_as(indices).reshape(-1)
    counts = torch.zeros(
        groups * bins,
        dtype=torch.float32,
        device=indices.device,
    )
    counts.scatter_add_(0, flat_indices, flat_weights)
    counts = counts.reshape(*leading, bins)
    return counts / counts.sum(dim=-1, keepdim=True).clamp_min(1.0)


def _rgb_histograms(
    values: torch.Tensor,
    valid: torch.Tensor,
    bins: int,
) -> torch.Tensor:
    # Non-finite reconstruction values are a measured condition, not an
    # exception: clamp does not remove NaN, whose int64 cast is undefined
    # and fired device-side scatter asserts.  They bin to zero (black), so
    # the black-mass metrics charge them honestly.
    finite = torch.nan_to_num(values, nan=0.0, posinf=1.0, neginf=0.0)
    indices = (
        finite.clamp(0.0, 1.0) * bins
    ).to(torch.int64).clamp_max(bins - 1)
    weights = valid[None, :, None].to(torch.float32)
    return _grouped_histogram(indices, weights, bins)


def _opponent_histograms(
    values: torch.Tensor,
    valid: torch.Tensor,
    bins: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    clipped = torch.nan_to_num(
        values, nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    red = clipped[:, :, 0]
    green = clipped[:, :, 1]
    blue = clipped[:, :, 2]
    luminance = 0.25 * red + 0.5 * green + 0.25 * blue
    red_green = (0.5 * (red - green + 1.0)).clamp(0.0, 1.0)
    blue_green = (0.5 * (blue - green + 1.0)).clamp(0.0, 1.0)
    luminance_indices = (luminance * bins).to(torch.int64).clamp_max(
        bins - 1
    )
    chroma_indices = (
        (red_green * bins).to(torch.int64).clamp_max(bins - 1) * bins
        + (blue_green * bins).to(torch.int64).clamp_max(bins - 1)
    )
    weights = valid[None].to(torch.float32)
    return (
        _grouped_histogram(luminance_indices, weights, bins),
        _grouped_histogram(chroma_indices, weights, bins * bins),
    )


def _support_kl(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    present = target > 0.0
    return torch.where(
        present,
        target
        * (
            target.clamp_min(eps).log()
            - reconstruction.clamp_min(eps).log()
        ),
        0.0,
    ).sum(dim=-1)


def _mass_recalled(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
) -> torch.Tensor:
    return torch.where(reconstruction > 0.0, target, 0.0).sum(dim=-1)


def _covariance(
    values: torch.Tensor,
    valid: torch.Tensor,
    image_sizes: torch.Tensor,
    *,
    lag_radius: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    side = values.shape[-1]
    radius = min(lag_radius, side - 1)
    area = (image_sizes[:, 0] * image_sizes[:, 1]).to(torch.float32)
    weights = valid[None, :, None].to(torch.float32)
    means = (values * weights).sum(dim=(-2, -1), keepdim=True) / area[
        None, :, None, None, None
    ].clamp_min(1.0)
    centered = (values - means) * weights
    transform_side = 1 << (2 * side - 2).bit_length()
    spectrum = torch.fft.rfft2(
        centered,
        s=(transform_side, transform_side),
        dim=(-2, -1),
    )
    correlation = torch.fft.irfft2(
        spectrum * spectrum.conj(),
        s=(transform_side, transform_side),
        dim=(-2, -1),
    )
    lags = torch.arange(
        -radius, radius + 1, device=values.device, dtype=torch.int64
    )
    indices = torch.where(lags >= 0, lags, transform_side + lags)
    correlation = correlation.index_select(-2, indices).index_select(
        -1, indices
    )
    overlap = (
        (image_sizes[:, 0, None] - lags.abs()[None]).clamp_min(0)[:, :, None]
        * (image_sizes[:, 1, None] - lags.abs()[None]).clamp_min(0)[:, None, :]
    ).to(torch.float32)
    covariance = (
        correlation / overlap[None, :, None].clamp_min(1.0)
    ).mean(dim=2)
    variance = covariance[..., radius, radius].clamp_min(0.0)
    normalized = covariance / variance[..., None, None].clamp_min(eps)
    unit = torch.zeros_like(normalized)
    unit[..., radius, radius] = 1.0
    distance_monochrome = covariance.square().mean(dim=(-2, -1)).sqrt()
    distance_unit_gaussian = (
        normalized - unit
    ).square().sum(dim=(-2, -1)).sqrt()
    return (
        normalized,
        distance_monochrome,
        distance_unit_gaussian,
        variance,
    )


def _measure(
    reconstructions: torch.Tensor,
    targets: torch.Tensor,
    image_sizes: torch.Tensor,
    *,
    bins: int,
    eps: float,
    acceptance_margin: float,
    covariance_lag_radius: int,
) -> tuple[
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    rates, documents, channels, side, _ = reconstructions.shape
    valid, areas = _validity(image_sizes, side)
    pixel_weights = valid[None, :, None].to(torch.float32)
    scalar_counts = (areas * channels).to(torch.float32)[None]
    target = targets.expand(rates, -1, -1, -1, -1)
    difference = reconstructions - target
    squared_error = (
        difference.square() * pixel_weights
    ).sum(dim=(2, 3, 4)) / scalar_counts

    target_sums = (target * pixel_weights).sum(dim=(2, 3, 4))
    reconstruction_sums = (
        reconstructions * pixel_weights
    ).sum(dim=(2, 3, 4))
    target_square_sums = (
        target.square() * pixel_weights
    ).sum(dim=(2, 3, 4))
    reconstruction_square_sums = (
        reconstructions.square() * pixel_weights
    ).sum(dim=(2, 3, 4))
    cross_sums = (
        target * reconstructions * pixel_weights
    ).sum(dim=(2, 3, 4))
    target_centered_energy = (
        target_square_sums - target_sums.square() / scalar_counts
    ).clamp_min(0.0)
    reconstruction_centered_energy = (
        reconstruction_square_sums
        - reconstruction_sums.square() / scalar_counts
    ).clamp_min(0.0)
    centered_cross = (
        cross_sums
        - target_sums * reconstruction_sums / scalar_counts
    )
    spatial_correlation = centered_cross / (
        target_centered_energy * reconstruction_centered_energy
    ).clamp_min(eps).sqrt()

    vertical_valid = valid[:, 1:] & valid[:, :-1]
    horizontal_valid = valid[:, :, 1:] & valid[:, :, :-1]
    target_vertical = target[:, :, :, 1:] - target[:, :, :, :-1]
    reconstruction_vertical = (
        reconstructions[:, :, :, 1:] - reconstructions[:, :, :, :-1]
    )
    target_horizontal = target[:, :, :, :, 1:] - target[:, :, :, :, :-1]
    reconstruction_horizontal = (
        reconstructions[:, :, :, :, 1:]
        - reconstructions[:, :, :, :, :-1]
    )
    vertical_weights = vertical_valid[None, :, None].to(torch.float32)
    horizontal_weights = horizontal_valid[None, :, None].to(torch.float32)
    gradient_dot = (
        target_vertical * reconstruction_vertical * vertical_weights
    ).sum(dim=(2, 3, 4)) + (
        target_horizontal * reconstruction_horizontal * horizontal_weights
    ).sum(dim=(2, 3, 4))
    target_gradient_energy = (
        target_vertical.square() * vertical_weights
    ).sum(dim=(2, 3, 4)) + (
        target_horizontal.square() * horizontal_weights
    ).sum(dim=(2, 3, 4))
    reconstruction_gradient_energy = (
        reconstruction_vertical.square() * vertical_weights
    ).sum(dim=(2, 3, 4)) + (
        reconstruction_horizontal.square() * horizontal_weights
    ).sum(dim=(2, 3, 4))

    target_rgb_histograms = _rgb_histograms(target, valid, bins)
    reconstruction_rgb_histograms = _rgb_histograms(
        reconstructions, valid, bins
    )
    histogram_w1 = (
        (reconstruction_rgb_histograms - target_rgb_histograms)
        .cumsum(dim=-1)
        .abs()
        .sum(dim=-1)
        .mean(dim=-1)
        / bins
    )
    target_luminance, target_chroma = _opponent_histograms(
        target, valid, bins
    )
    reconstruction_luminance, reconstruction_chroma = (
        _opponent_histograms(reconstructions, valid, bins)
    )
    luminance_kl = _support_kl(
        target_luminance, reconstruction_luminance, eps
    )
    chroma_kl = _support_kl(target_chroma, reconstruction_chroma, eps)
    support_kl = luminance_kl + chroma_kl
    black = torch.zeros_like(reconstructions)
    black_luminance, black_chroma = _opponent_histograms(
        black, valid, bins
    )
    black_support_kl = (
        _support_kl(target_luminance, black_luminance, eps)
        + _support_kl(target_chroma, black_chroma, eps)
    )
    shift = max(1, documents // 2)
    mismatched_luminance = target_luminance.roll(shifts=shift, dims=1)
    mismatched_chroma = target_chroma.roll(shifts=shift, dims=1)
    mismatched_kl = (
        _support_kl(
            mismatched_luminance, reconstruction_luminance, eps
        )
        + _support_kl(mismatched_chroma, reconstruction_chroma, eps)
    )
    conditioning = (mismatched_kl - support_kl) / torch.maximum(
        torch.maximum(mismatched_kl, support_kl),
        torch.full_like(support_kl, eps),
    )
    recovery = (black_support_kl - support_kl) / black_support_kl.clamp_min(
        eps
    )
    gate_margin = torch.minimum(recovery, conditioning) - acceptance_margin
    reconstruction_covariance = _covariance(
        reconstructions,
        valid,
        image_sizes,
        lag_radius=covariance_lag_radius,
        eps=eps,
    )
    absolute_error_covariance = _covariance(
        difference.abs(),
        valid,
        image_sizes,
        lag_radius=covariance_lag_radius,
        eps=eps,
    )

    columns = {
        "mse": squared_error,
        "centered_r2": 1.0 - (
            difference.square() * pixel_weights
        ).sum(dim=(2, 3, 4)) / target_centered_energy.clamp_min(eps),
        "spatial_correlation": spatial_correlation,
        "color_histogram_w1": histogram_w1,
        "gradient_cosine": gradient_dot / (
            target_gradient_energy * reconstruction_gradient_energy
        ).clamp_min(eps).sqrt(),
        "gradient_energy_log_error": 0.5
        * (
            reconstruction_gradient_energy.clamp_min(eps).log()
            - target_gradient_energy.clamp_min(eps).log()
        ).abs(),
        "luminance_support_kl": luminance_kl,
        "chroma_support_kl": chroma_kl,
        "color_support_kl": support_kl,
        "black_color_support_kl": black_support_kl,
        "color_support_recovery_from_black": recovery,
        "luminance_target_mass_recalled": _mass_recalled(
            target_luminance, reconstruction_luminance
        ),
        "chroma_target_mass_recalled": _mass_recalled(
            target_chroma, reconstruction_chroma
        ),
        "mismatched_color_support_kl": mismatched_kl,
        "document_color_support_input_conditioning": conditioning,
        "document_color_support_gate_margin": gate_margin,
        "allblack_or_unconditional_collapse": (gate_margin <= 0.0).to(
            torch.float32
        ),
        "reconstruction_covariance_distance_monochrome": (
            reconstruction_covariance[1]
        ),
        "reconstruction_covariance_distance_unit_gaussian": (
            reconstruction_covariance[2]
        ),
        "reconstruction_spatial_variance": reconstruction_covariance[3],
        "absolute_error_covariance_distance_monochrome": (
            absolute_error_covariance[1]
        ),
        "absolute_error_covariance_distance_unit_gaussian": (
            absolute_error_covariance[2]
        ),
        "absolute_error_spatial_variance": absolute_error_covariance[3],
    }
    return (
        columns,
        target_rgb_histograms,
        reconstruction_rgb_histograms,
        reconstruction_covariance[0],
        absolute_error_covariance[0],
    )


def device_image_controls(
    targets: SparseHaarDeviceView,
) -> tuple[tuple[str, ...], torch.Tensor]:
    """Construct source-neutral controls in the same bounded device view."""

    target = targets.values[:1]
    valid, areas = _validity(targets.image_sizes, target.shape[-1])
    weights = valid[None, :, None].to(torch.float32)
    channel_means = (
        (target * weights).sum(dim=(-2, -1))
        / areas[None, :, None].to(torch.float32)
    )[:, :, :, None, None]
    return (
        (
            "identity",
            "wrong_image",
            "black",
            "per_image_channel_mean",
        ),
        torch.cat(
            (
                target,
                target.roll(
                    shifts=max(1, target.shape[1] // 2), dims=1
                ),
                torch.zeros_like(target),
                channel_means.expand_as(target),
            ),
            dim=0,
        ),
    )


def measure_device_image_relation(
    targets: SparseHaarDeviceView,
    reconstructions: SparseHaarDeviceView,
    *,
    sample_keys: torch.Tensor,
    retained_embeddings: torch.Tensor,
    continuous_payload_values: torch.Tensor,
    histogram_bins: int,
    eps: float,
    color_support_acceptance_margin: float,
    covariance_lag_radius: int,
) -> DeviceImageMeasurementRelation:
    """Measure reconstruction rates and controls without leaving the device."""

    target = targets.values[:1]
    # Totality at the battery boundary: a reconstruction may carry
    # non-finite pixels on rows the checkpoint never trained (a measured
    # condition, counted by decoded_coefficient_nonfinite_rows_by_scale).
    # Every downstream metric and evidence renderer must remain a total
    # function of it, so non-finite pixels resolve to zero here once.
    finite_reconstructions = torch.nan_to_num(
        reconstructions.values, nan=0.0, posinf=0.0, neginf=0.0
    )
    (
        actual,
        target_histograms,
        reconstruction_histograms,
        reconstruction_covariance,
        absolute_error_covariance,
    ) = _measure(
        finite_reconstructions,
        target,
        targets.image_sizes,
        bins=histogram_bins,
        eps=eps,
        acceptance_margin=color_support_acceptance_margin,
        covariance_lag_radius=covariance_lag_radius,
    )
    control_names, controls = device_image_controls(targets)
    control_columns, _, _, _, _ = _measure(
        controls,
        target,
        targets.image_sizes,
        bins=histogram_bins,
        eps=eps,
        acceptance_margin=color_support_acceptance_margin,
        covariance_lag_radius=covariance_lag_radius,
    )
    rates, documents = reconstructions.values.shape[:2]
    control_count = len(control_names)
    rate_indices = torch.cat((
        torch.arange(rates, device=target.device).repeat_interleave(documents),
        torch.full(
            (control_count * documents,),
            -1,
            dtype=torch.int64,
            device=target.device,
        ),
    ))
    control_indices = torch.cat((
        torch.zeros(rates * documents, dtype=torch.int64, device=target.device),
        torch.arange(
            1,
            control_count + 1,
            dtype=torch.int64,
            device=target.device,
        ).repeat_interleave(documents),
    ))
    document_indices = torch.cat((
        torch.arange(documents, device=target.device).repeat(rates),
        torch.arange(documents, device=target.device).repeat(control_count),
    ))
    undefined = torch.full(
        (control_count * documents,),
        -1,
        dtype=torch.int64,
        device=target.device,
    )
    return DeviceImageMeasurementRelation(
        control_names=control_names,
        sample_keys=sample_keys,
        rate_indices=rate_indices,
        control_indices=control_indices,
        document_indices=document_indices,
        scale_depths=torch.cat((
            reconstructions.scale_counts.repeat_interleave(documents),
            undefined,
        )),
        retained_embeddings=torch.cat((
            retained_embeddings.reshape(-1),
            undefined,
        )),
        continuous_payload_values=torch.cat((
            continuous_payload_values.reshape(-1),
            undefined,
        )),
        metric_columns={
            name: torch.cat((
                values.reshape(-1),
                control_columns[name].reshape(-1),
            ))
            for name, values in actual.items()
        },
        target_rgb_histograms=target_histograms,
        reconstruction_rgb_histograms=reconstruction_histograms,
        reconstruction_normalized_covariance=reconstruction_covariance,
        absolute_error_normalized_covariance=absolute_error_covariance,
    )


__all__ = [
    "DeviceImageMeasurementRelation",
    "device_image_controls",
    "measure_device_image_relation",
]
