import torch


def _flatten_prefix_batch(values: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    if values.ndim != 5 or values.shape[2] != 3:
        raise ValueError(
            "reconstructions must have shape [prefix, batch, 3, height, width]"
        )
    prefixes, batch = values.shape[:2]
    return values.reshape(prefixes * batch, *values.shape[2:]), prefixes, batch


def _target_normalized_error(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    *,
    axes,
    eps: float,
    floor_ratio: float,
) -> torch.Tensor:
    numerator = (reconstruction - target).pow(2).mean(dim=axes)
    denominator = target.pow(2).mean(dim=axes)
    # A few nearly achromatic views have covariance energy around 1e-6 while
    # the dataset mean is around 5e-3. Dividing those examples independently
    # produces enormous gradients that dominate clipping without contributing
    # useful structure. Use a detached, batch-relative floor so normalization
    # remains data-scaled while low-energy outliers cannot own an update.
    floor = denominator.detach().mean().clamp_min(eps) * floor_ratio
    return numerator / denominator.clamp_min(floor).clamp_min(eps)


def _centered(
    values: torch.Tensor,
) -> torch.Tensor:
    return values - values.mean(dim=(-2, -1), keepdim=True)


def _opponent(values: torch.Tensor) -> torch.Tensor:
    red, green, blue = values.unbind(dim=1)
    return torch.stack(
        (
            0.25 * red + 0.5 * green + 0.25 * blue,
            red - green,
            blue - green,
        ),
        dim=1,
    )


def _covariance(values: torch.Tensor) -> torch.Tensor:
    flattened = values.flatten(2)
    centered = flattened - flattened.mean(dim=-1, keepdim=True)
    return torch.matmul(centered, centered.transpose(-1, -2)) / max(
        1,
        flattened.shape[-1] - 1,
    )


def recovery_losses(
    reconstructions: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-6,
    floor_ratio: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Per-prefix, per-image losses whose flat-colour null is approximately one.

    Every returned tensor has shape `[prefix, batch]`. Pixel means are removed
    from the structure terms, so matching the dataset's dominant colour cannot
    reduce them.
    """
    flattened, prefixes, batch = _flatten_prefix_batch(reconstructions)
    if floor_ratio < 0.0:
        raise ValueError("the normalization floor ratio cannot be negative")
    if target.ndim != 4 or target.shape[1:] != reconstructions.shape[2:]:
        raise ValueError("target must have shape [batch, 3, height, width]")
    repeated_target = (
        target.unsqueeze(0)
        .expand(prefixes, -1, -1, -1, -1)
        .reshape_as(flattened)
    )

    centered_r = _centered(flattened)
    centered_t = _centered(repeated_target)
    centered_nmse = _target_normalized_error(
        centered_r,
        centered_t,
        axes=(1, 2, 3),
        eps=eps,
        floor_ratio=floor_ratio,
    )

    coarse = []
    for side in (32, 16, 8):
        if min(target.shape[-2:]) < side:
            continue
        pooled_r = _centered(
            torch.nn.functional.adaptive_avg_pool2d(
                flattened,
                (side, side),
            )
        )
        pooled_t = _centered(
            torch.nn.functional.adaptive_avg_pool2d(
                repeated_target,
                (side, side),
            )
        )
        coarse.append(
            _target_normalized_error(
                pooled_r,
                pooled_t,
                axes=(1, 2, 3),
                eps=eps,
                floor_ratio=floor_ratio,
            )
        )
    coarse_nmse = (
        torch.stack(coarse).mean(dim=0)
        if coarse
        else centered_nmse
    )

    opponent_r = _opponent(flattened)
    opponent_t = _opponent(repeated_target)
    chroma_r = _centered(opponent_r[:, 1:])
    chroma_t = _centered(opponent_t[:, 1:])
    chroma_nmse = _target_normalized_error(
        chroma_r,
        chroma_t,
        axes=(1, 2, 3),
        eps=eps,
        floor_ratio=floor_ratio,
    )
    covariance_r = _covariance(chroma_r)
    covariance_t = _covariance(chroma_t)
    chroma_covariance_nmse = _target_normalized_error(
        covariance_r,
        covariance_t,
        axes=(1, 2),
        eps=eps,
        floor_ratio=floor_ratio,
    )

    gradient_r = torch.cat(
        (
            (flattened[..., 1:, :] - flattened[..., :-1, :]).flatten(1),
            (flattened[..., :, 1:] - flattened[..., :, :-1]).flatten(1),
        ),
        dim=1,
    )
    gradient_t = torch.cat(
        (
            (
                repeated_target[..., 1:, :]
                - repeated_target[..., :-1, :]
            ).flatten(1),
            (
                repeated_target[..., :, 1:]
                - repeated_target[..., :, :-1]
            ).flatten(1),
        ),
        dim=1,
    )
    gradient_nmse = _target_normalized_error(
        gradient_r,
        gradient_t,
        axes=(1,),
        eps=eps,
        floor_ratio=floor_ratio,
    )

    return {
        "centered_nmse": centered_nmse.reshape(prefixes, batch),
        "coarse_nmse": coarse_nmse.reshape(prefixes, batch),
        "chroma_nmse": chroma_nmse.reshape(prefixes, batch),
        "chroma_covariance_nmse": chroma_covariance_nmse.reshape(
            prefixes,
            batch,
        ),
        "gradient_nmse": gradient_nmse.reshape(prefixes, batch),
    }
