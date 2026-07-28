"""Batched colour-distribution measurements for image codec evaluation.

The functions in this module stay on the input accelerator.  In particular,
``histogram_conditioning_statistics`` operates on the complete evaluation set
after its compact histograms have been collected, so an unconditional output
cannot look successful merely by matching the corpus-wide colour marginal.
"""

from __future__ import annotations

import torch


def histogram_descriptors(
    images: torch.Tensor,
    *,
    bins: int = 64,
) -> torch.Tensor:
    """Return per-image, per-channel probability histograms.

    Args:
        images: ``[batch, 3, height, width]`` image values.  Values outside the
            image domain are assigned to the endpoint bins rather than silently
            increasing the histogram support.
        bins: Number of equally spaced bins on ``[0, 1]``.
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("images must have shape [batch, 3, height, width]")
    if bins < 2:
        raise ValueError("a colour histogram needs at least two bins")

    batch, channels = images.shape[:2]
    values = images.detach().float().clamp(0.0, 1.0).flatten(2)
    indices = torch.clamp((values * bins).long(), max=bins - 1)
    histograms = torch.zeros(
        batch,
        channels,
        bins,
        device=images.device,
        dtype=torch.float32,
    )
    histograms.scatter_add_(
        -1,
        indices,
        torch.ones_like(values, dtype=torch.float32),
    )
    return histograms / max(1, values.shape[-1])


def histogram_w1(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Binned one-dimensional W1, preserving all leading dimensions."""
    if reconstruction.shape != target.shape:
        raise ValueError("histogram tensors must have identical shapes")
    if reconstruction.ndim < 2:
        raise ValueError("histograms must end in [channel, bin]")
    bins = reconstruction.shape[-1]
    cdf_difference = (
        reconstruction.float() - target.float()
    ).cumsum(dim=-1)
    return cdf_difference.abs().sum(dim=-1).mean(dim=-1) / bins


def _linear_cka(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Linear CKA between two ``[image, feature]`` descriptor matrices."""
    reconstruction = reconstruction - reconstruction.mean(dim=0, keepdim=True)
    target = target - target.mean(dim=0, keepdim=True)
    cross = reconstruction.transpose(0, 1) @ target
    left = reconstruction.transpose(0, 1) @ reconstruction
    right = target.transpose(0, 1) @ target
    numerator = cross.square().sum()
    denominator = (
        left.square().sum() * right.square().sum()
    ).sqrt()
    return numerator / denominator.clamp_min(eps)


def histogram_conditioning_statistics(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Measure whether each output histogram is conditioned on its own input.

    ``paired_w1`` is the direct per-image histogram transport.  The cyclic
    control compares each reconstruction to a different target from the same
    evaluation set.  Their normalized gap is near one for an exact
    autoencoder, near zero for an output independent of the input, and may be
    negative when the pairing is actively wrong.  Linear CKA separately tests
    whether histogram variation across images has the same geometry.
    """
    if reconstruction.shape != target.shape or reconstruction.ndim != 3:
        raise ValueError(
            "conditioning expects matching [image, channel, bin] tensors"
        )
    images = reconstruction.shape[0]
    if images < 2:
        raise ValueError("histogram conditioning needs at least two images")

    paired = histogram_w1(reconstruction, target).mean()
    shift = max(1, images // 2)
    mismatched = histogram_w1(
        reconstruction,
        target.roll(shifts=shift, dims=0),
    ).mean()
    conditioning = (mismatched - paired) / mismatched.clamp_min(eps)
    cka = _linear_cka(
        reconstruction.flatten(1),
        target.flatten(1),
        eps,
    )
    output_spread = reconstruction.flatten(1).var(
        dim=0,
        unbiased=False,
    ).mean()
    target_spread = target.flatten(1).var(
        dim=0,
        unbiased=False,
    ).mean()
    spread_ratio = output_spread / target_spread.clamp_min(eps)
    spread_log_error = spread_ratio.clamp_min(eps).log().abs()
    return {
        "color_histogram_binned_w1": paired,
        "color_histogram_mismatched_w1": mismatched,
        "color_histogram_conditioning": conditioning,
        "color_histogram_conditioning_cka": cka,
        "color_histogram_spread_log_error": spread_log_error,
    }
