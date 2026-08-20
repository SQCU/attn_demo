"""Shared closed-form affine transplantation for the sparse H3 compiler."""

from __future__ import annotations

from typing import NamedTuple

import torch


class H3AffineRefit(NamedTuple):
    """Minimum-residual affine map and its empirical squared certificate."""

    weight: torch.Tensor
    bias: torch.Tensor
    residual: torch.Tensor


def joint_affine_refit(
    design: torch.Tensor,
    target: torch.Tensor,
) -> H3AffineRefit:
    """Solve all output coordinates together with no gradient iterations."""

    augmented = torch.cat(
        (
            design.float(),
            torch.ones(
                design.shape[0],
                1,
                device=design.device,
                dtype=torch.float32,
            ),
        ),
        dim=1,
    )
    solution = torch.linalg.lstsq(augmented, target.float()).solution
    prediction = augmented @ solution
    return H3AffineRefit(
        solution[:-1].transpose(0, 1).to(target.dtype),
        solution[-1].to(target.dtype),
        (prediction - target.float()).square().mean(),
    )


__all__ = ["H3AffineRefit", "joint_affine_refit"]
