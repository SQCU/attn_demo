import torch


HIGHER_IS_BETTER = {
    "centered_r2",
    "spatial_correlation",
    "coarse_r2_8",
    "coarse_r2_16",
    "coarse_r2_32",
    "coarse_correlation_8",
    "coarse_correlation_16",
    "coarse_correlation_32",
    "ssim",
    "ms_ssim",
    "gradient_cosine",
    "chroma_spatial_correlation",
    "chroma_covariance_cosine",
    "luma_fourier_coherence_low",
    "luma_fourier_coherence_mid",
    "luma_fourier_coherence_high",
    "chroma_fourier_coherence_low",
    "chroma_fourier_coherence_mid",
    "chroma_fourier_coherence_high",
    "color_histogram_conditioning",
    "color_histogram_conditioning_cka",
    "color_histogram_recovery_fraction",
    "sdf_svg_recovery_fraction",
    "sdf_svg_contour_recovery_fraction",
    "sdf_svg_volume_recovery_fraction",
}


def _per_channel_correlation(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    axes = tuple(range(2, target.ndim))
    left = reconstruction - reconstruction.mean(dim=axes, keepdim=True)
    right = target - target.mean(dim=axes, keepdim=True)
    numerator = (left * right).sum(dim=axes)
    denominator = (
        left.pow(2).sum(dim=axes)
        * right.pow(2).sum(dim=axes)
    ).sqrt()
    return (numerator / denominator.clamp_min(eps)).mean()


def _centered_r2(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    center = target.mean(dim=(-2, -1), keepdim=True)
    numerator = (reconstruction - target).pow(2).mean(dim=(1, 2, 3))
    denominator = (target - center).pow(2).mean(dim=(1, 2, 3))
    return (1.0 - numerator / denominator.clamp_min(eps)).mean()


def _ssim(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    height, width = target.shape[-2:]
    window = max(1, min(11, height, width))
    if window % 2 == 0:
        window -= 1
    padding = window // 2
    mean_r = torch.nn.functional.avg_pool2d(
        reconstruction,
        window,
        stride=1,
        padding=padding,
    )
    mean_t = torch.nn.functional.avg_pool2d(
        target,
        window,
        stride=1,
        padding=padding,
    )
    second_r = torch.nn.functional.avg_pool2d(
        reconstruction * reconstruction,
        window,
        stride=1,
        padding=padding,
    )
    second_t = torch.nn.functional.avg_pool2d(
        target * target,
        window,
        stride=1,
        padding=padding,
    )
    cross = torch.nn.functional.avg_pool2d(
        reconstruction * target,
        window,
        stride=1,
        padding=padding,
    )
    variance_r = (second_r - mean_r * mean_r).clamp_min(0)
    variance_t = (second_t - mean_t * mean_t).clamp_min(0)
    covariance = cross - mean_r * mean_t
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    luminance = (
        2.0 * mean_r * mean_t + c1
    ) / (mean_r.square() + mean_t.square() + c1)
    structure = (
        2.0 * covariance + c2
    ) / (variance_r + variance_t + c2).clamp_min(eps)
    return (luminance * structure).mean()


def _opponent(values: torch.Tensor) -> torch.Tensor:
    red, green, blue = values.unbind(dim=1)
    luminance = 0.25 * red + 0.5 * green + 0.25 * blue
    red_green = red - green
    blue_green = blue - green
    return torch.stack((luminance, red_green, blue_green), dim=1)


def _covariance(values: torch.Tensor) -> torch.Tensor:
    flattened = values.flatten(2)
    centered = flattened - flattened.mean(dim=-1, keepdim=True)
    return torch.matmul(centered, centered.transpose(-1, -2)) / max(
        1,
        flattened.shape[-1] - 1,
    )


def _gradient_metrics(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    reconstruction_gradient = torch.cat(
        (
            (
                reconstruction[..., 1:, :]
                - reconstruction[..., :-1, :]
            ).flatten(1),
            (
                reconstruction[..., :, 1:]
                - reconstruction[..., :, :-1]
            ).flatten(1),
        ),
        dim=1,
    )
    target_gradient = torch.cat(
        (
            (target[..., 1:, :] - target[..., :-1, :]).flatten(1),
            (target[..., :, 1:] - target[..., :, :-1]).flatten(1),
        ),
        dim=1,
    )
    dot = (reconstruction_gradient * target_gradient).sum(dim=1)
    reconstruction_energy = reconstruction_gradient.pow(2).sum(dim=1)
    target_energy = target_gradient.pow(2).sum(dim=1)
    cosine = dot / (
        reconstruction_energy * target_energy
    ).sqrt().clamp_min(eps)
    energy_log_error = (
        0.5
        * (
            torch.log(reconstruction_energy.clamp_min(eps))
            - torch.log(target_energy.clamp_min(eps))
        ).abs()
    )
    return cosine.mean(), energy_log_error.mean()


def _fourier_band_metrics(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    eps: float,
) -> dict[str, torch.Tensor]:
    height, width = target.shape[-2:]
    reconstruction = reconstruction - reconstruction.mean(
        dim=(-2, -1),
        keepdim=True,
    )
    target = target - target.mean(dim=(-2, -1), keepdim=True)
    spectrum_r = torch.fft.rfft2(reconstruction, norm="ortho")
    spectrum_t = torch.fft.rfft2(target, norm="ortho")
    fy = torch.fft.fftfreq(height, device=target.device)
    fx = torch.fft.rfftfreq(width, device=target.device)
    radius = torch.sqrt(fy[:, None].square() + fx[None, :].square())
    bands = {
        "low": (radius > 0) & (radius <= 1.0 / 16.0),
        "mid": (radius > 1.0 / 16.0) & (radius <= 1.0 / 4.0),
        "high": radius > 1.0 / 4.0,
    }
    result = {}
    for name, mask in bands.items():
        selected_r = spectrum_r[..., mask]
        selected_t = spectrum_t[..., mask]
        cross = (selected_r * selected_t.conj()).sum(dim=-1).abs()
        energy_r = selected_r.abs().square().sum(dim=-1)
        energy_t = selected_t.abs().square().sum(dim=-1)
        coherence = cross / (energy_r * energy_t).sqrt().clamp_min(eps)
        energy_log_error = (
            0.5
            * (
                torch.log(energy_r.clamp_min(eps))
                - torch.log(energy_t.clamp_min(eps))
            ).abs()
        )
        result[f"fourier_coherence_{name}"] = coherence.mean()
        result[f"fourier_energy_log_error_{name}"] = energy_log_error.mean()
    return result


def _fixed_directions(
    dimension: int,
    count: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Deterministic unit probes for sliced distributional distances."""
    generator = torch.Generator().manual_seed(20260728 + 1009 * dimension)
    directions = torch.randn(count, dimension, generator=generator)
    directions = torch.nn.functional.normalize(directions, dim=-1)
    return directions.to(device=device, dtype=dtype)


def _equal_mass_sliced_w1(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    *,
    directions: int,
) -> torch.Tensor:
    """Sliced W1 for equal-size empirical point clouds `[batch, point, dim]`."""
    if reconstruction.shape != target.shape or reconstruction.ndim != 3:
        raise ValueError("sliced-W1 point clouds must have matching [B,P,D] shape")
    probes = _fixed_directions(
        reconstruction.shape[-1],
        directions,
        device=reconstruction.device,
        dtype=reconstruction.dtype,
    )
    projected_r = torch.einsum("bpd,kd->bkp", reconstruction, probes)
    projected_t = torch.einsum("bpd,kd->bkp", target, probes)
    sorted_r = projected_r.sort(dim=-1).values
    sorted_t = projected_t.sort(dim=-1).values
    return (sorted_r - sorted_t).abs().mean(dim=-1).mean()


def _color_transport_metrics(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    eps: float,
) -> dict[str, torch.Tensor]:
    """Distributional colour distances, with and without spatial association."""
    reconstruction = reconstruction.float()
    target = target.float()
    marginal_r = reconstruction.flatten(2).sort(dim=-1).values
    marginal_t = target.flatten(2).sort(dim=-1).values
    marginal = (marginal_r - marginal_t).abs().mean()

    batch, channels, height, width = target.shape
    color_r = reconstruction.permute(0, 2, 3, 1).reshape(
        batch,
        height * width,
        channels,
    )
    color_t = target.permute(0, 2, 3, 1).reshape_as(color_r)
    joint_color = _equal_mass_sliced_w1(
        color_r,
        color_t,
        directions=8,
    )

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, height, device=target.device),
        torch.linspace(-1.0, 1.0, width, device=target.device),
        indexing="ij",
    )
    position = torch.stack((xx, yy), dim=-1).reshape(1, height * width, 2)
    position = position.expand(batch, -1, -1)
    spatial_r = torch.cat((position, color_r), dim=-1)
    spatial_t = torch.cat((position, color_t), dim=-1)
    center = spatial_t.mean(dim=1, keepdim=True)
    scale = spatial_t.var(dim=1, keepdim=True, unbiased=False).sqrt()
    floor = scale.detach().mean(dim=-1, keepdim=True) * 0.05
    scale = scale.clamp_min(floor).clamp_min(eps)
    spatial_color = _equal_mass_sliced_w1(
        (spatial_r - center) / scale,
        (spatial_t - center) / scale,
        directions=8,
    )
    return {
        "color_histogram_w1": marginal,
        "color_sliced_w1": joint_color,
        "spatial_color_sliced_w1": spatial_color,
    }


def _edge_mass(values: torch.Tensor, eps: float) -> torch.Tensor:
    horizontal = torch.nn.functional.pad(
        values[..., 1:] - values[..., :-1],
        (0, 1, 0, 0),
    )
    vertical = torch.nn.functional.pad(
        values[..., 1:, :] - values[..., :-1, :],
        (0, 0, 0, 1),
    )
    mass = (
        horizontal.float().square() + vertical.float().square()
    ).sum(dim=1).sqrt()
    # A flat field has no contour measure. The infinitesimal uniform fallback
    # makes its transport distance well-defined rather than declaring success.
    mass = mass + eps
    return mass / mass.sum(dim=(1, 2), keepdim=True).clamp_min(eps)


def _edge_transport_sliced_w1(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Sliced W1 between gradient-mass measures on the image plane."""
    batch, _, height, width = target.shape
    mass_r = _edge_mass(reconstruction, eps).reshape(batch, -1)
    mass_t = _edge_mass(target, eps).reshape(batch, -1)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, height, device=target.device),
        torch.linspace(-1.0, 1.0, width, device=target.device),
        indexing="ij",
    )
    positions = torch.stack((xx, yy), dim=-1).reshape(-1, 2)
    angles = torch.arange(
        8,
        device=target.device,
        dtype=positions.dtype,
    ) * (torch.pi / 8)
    directions = torch.stack((angles.cos(), angles.sin()), dim=-1)
    projected = directions @ positions.transpose(0, 1)
    order = projected.argsort(dim=-1)
    sorted_positions = projected.gather(1, order)
    intervals = sorted_positions[:, 1:] - sorted_positions[:, :-1]
    gather_order = order.unsqueeze(0).expand(batch, -1, -1)
    sorted_r = mass_r.unsqueeze(1).expand(-1, 8, -1).gather(
        2,
        gather_order,
    )
    sorted_t = mass_t.unsqueeze(1).expand(-1, 8, -1).gather(
        2,
        gather_order,
    )
    cdf_difference = (sorted_r - sorted_t).cumsum(dim=-1)
    return (
        cdf_difference[..., :-1].abs() * intervals.unsqueeze(0)
    ).sum(dim=-1).mean()


def image_statistics(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Complementary image-recovery statistics, averaged per image.

    These deliberately exclude the DC component from correlation and Fourier
    measures, so predicting a plausible average colour cannot masquerade as
    recovering image structure.
    """
    if reconstruction.shape != target.shape:
        raise ValueError("reconstruction and target image shapes must agree")
    if reconstruction.ndim != 4 or reconstruction.shape[1] != 3:
        raise ValueError("images must have shape [batch, 3, height, width]")

    result = {
        "mse": (reconstruction - target).pow(2).mean(),
        "centered_r2": _centered_r2(reconstruction, target, eps),
        "spatial_correlation": _per_channel_correlation(
            reconstruction,
            target,
            eps,
        ),
        "ssim": _ssim(reconstruction, target, eps),
        **_color_transport_metrics(reconstruction, target, eps),
        "edge_transport_sliced_w1": _edge_transport_sliced_w1(
            reconstruction,
            target,
            eps,
        ),
    }

    scale_ssim = []
    for side in (32, 16, 8):
        if min(target.shape[-2:]) < side:
            continue
        pooled_r = torch.nn.functional.adaptive_avg_pool2d(
            reconstruction,
            (side, side),
        )
        pooled_t = torch.nn.functional.adaptive_avg_pool2d(
            target,
            (side, side),
        )
        result[f"coarse_r2_{side}"] = _centered_r2(pooled_r, pooled_t, eps)
        result[f"coarse_correlation_{side}"] = _per_channel_correlation(
            pooled_r,
            pooled_t,
            eps,
        )
        scale_ssim.append(_ssim(pooled_r, pooled_t, eps))
    result["ms_ssim"] = torch.stack([result["ssim"], *scale_ssim]).mean()

    gradient_cosine, gradient_energy_error = _gradient_metrics(
        reconstruction,
        target,
        eps,
    )
    result["gradient_cosine"] = gradient_cosine
    result["gradient_energy_log_error"] = gradient_energy_error

    opponent_r = _opponent(reconstruction)
    opponent_t = _opponent(target)
    chroma_r = opponent_r[:, 1:]
    chroma_t = opponent_t[:, 1:]
    result["chroma_spatial_correlation"] = _per_channel_correlation(
        chroma_r,
        chroma_t,
        eps,
    )
    covariance_r = _covariance(chroma_r)
    covariance_t = _covariance(chroma_t)
    covariance_dot = (covariance_r * covariance_t).sum(dim=(1, 2))
    covariance_norm = (
        covariance_r.pow(2).sum(dim=(1, 2))
        * covariance_t.pow(2).sum(dim=(1, 2))
    ).sqrt()
    result["chroma_covariance_cosine"] = (
        covariance_dot / covariance_norm.clamp_min(eps)
    ).mean()
    result["chroma_covariance_relative_error"] = (
        (covariance_r - covariance_t).pow(2).sum(dim=(1, 2)).sqrt()
        / covariance_t.pow(2).sum(dim=(1, 2)).sqrt().clamp_min(eps)
    ).mean()

    for prefix, values_r, values_t in (
        ("luma", opponent_r[:, :1], opponent_t[:, :1]),
        ("chroma", chroma_r, chroma_t),
    ):
        fourier = _fourier_band_metrics(values_r, values_t, eps)
        for name, value in fourier.items():
            result[f"{prefix}_{name}"] = value
    return result


def image_nulls(target: torch.Tensor) -> dict[str, torch.Tensor]:
    channel_mean = target.mean(dim=(-2, -1), keepdim=True).expand_as(target)
    coarse_8 = torch.nn.functional.interpolate(
        torch.nn.functional.adaptive_avg_pool2d(target, (8, 8)),
        size=target.shape[-2:],
        mode="bilinear",
        align_corners=True,
    )
    return {
        "per_image_channel_mean": channel_mean,
        "oracle_8x8_thumbnail": coarse_8,
    }
