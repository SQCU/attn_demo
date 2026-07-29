"""Straight-through geometry for a hard vector-quantization row.

The successful Morton codec used a deliberately simple estimator:

    q_ste = q_hard + x - stop_gradient(x)

Its forward value is exactly the selected codebook vector while its derivative
with respect to the encoder vector is exactly the identity. A later packed
token rewrite preserved the same hard rows but substituted a soft categorical
derivative, changing the encoder gradient even when every token ID and decoded
vector was unchanged.

``hard_identity_quantization`` expresses the original estimator for one public
categorical row whose implementation retains private additive slices. The
identity correction is divided uniformly between those slices, so summing the
slice readout is algebraically identical to applying the vector estimator.
This module contains no field, image, basis, support, or serialization policy.
"""

from typing import NamedTuple

import torch


class HardIdentityQuantization(NamedTuple):
    """Hard VQ values and the paired historical straight-through quantities."""

    hard_vector: torch.Tensor
    passthrough_vector: torch.Tensor
    passthrough_slices: torch.Tensor
    paired_residual: torch.Tensor
    codebook_residual: torch.Tensor


def hard_identity_quantization(
    vectors: torch.Tensor,
    hard_slices: torch.Tensor,
) -> HardIdentityQuantization:
    """Apply the hard identity STE without exposing private slices as tokens."""
    if vectors.ndim < 1:
        raise ValueError("VQ encoder vectors need at least one dimension")
    if hard_slices.ndim != vectors.ndim + 1:
        raise ValueError(
            "hard VQ slices must add exactly one private component dimension"
        )
    if hard_slices.shape[:-2] != vectors.shape[:-1]:
        raise ValueError("hard VQ slices and encoder vectors must share a prefix")
    if hard_slices.shape[-1] != vectors.shape[-1]:
        raise ValueError("hard VQ slices must share the encoder-vector width")
    components = hard_slices.shape[-2]
    if components <= 0:
        raise ValueError("hard VQ needs at least one private component")

    hard_vector = hard_slices.sum(dim=-2)
    identity_correction = vectors - vectors.detach()
    passthrough_vector = hard_vector + identity_correction
    passthrough_slices = (
        hard_slices
        + identity_correction.unsqueeze(-2) / components
    )
    return HardIdentityQuantization(
        hard_vector=hard_vector,
        passthrough_vector=passthrough_vector,
        passthrough_slices=passthrough_slices,
        paired_residual=vectors - hard_vector,
        codebook_residual=vectors.detach() - hard_vector,
    )


__all__ = (
    "HardIdentityQuantization",
    "hard_identity_quantization",
)
