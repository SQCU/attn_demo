"""Shared initialization operations for coefficient projections."""

from __future__ import annotations

import torch
from de_fault_transformer.factorized_projection import ConfiguredProjection


def initialize_identity_projection_(projection: ConfiguredProjection) -> None:
    """Set one dense production projection to the exact identity map."""

    with torch.no_grad():
        projection.weight.copy_(
            torch.eye(
                projection.weight.shape[0],
                device=projection.weight.device,
                dtype=projection.weight.dtype,
            )
        )
        for name, parameter in projection.named_parameters():
            match name.endswith("bias"):
                case True:
                    parameter.zero_()
                case False:
                    pass


__all__ = ["initialize_identity_projection_"]
