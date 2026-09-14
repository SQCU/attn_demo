"""Compact Torch-BF16 execution of the production coefficient affines."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from de_fault_transformer.factorized_projection import ConfiguredProjection

from .coefficient_projection_triton import apply_coefficient_row_affines


@torch.compile(fullgraph=True, dynamic=True)
def coefficient_projection_input(
    values: torch.Tensor,
    input_lane_counts: torch.Tensor,
    parameter_lane_count: int,
) -> torch.Tensor:
    """Realize live fan-in under the one capacity-sized parameter bank.

    Kaiming initialization uses the bank width. Each document instead declares
    K*C input lanes, independently of missing slots or a batch's carrier width.
    The gain belongs to the neural affine, never population c_in or c_out.
    """

    gains = (parameter_lane_count / input_lane_counts.to(torch.float32)).sqrt()
    return (values.float() * gains[:, None]).to(values.dtype)


class CoefficientPatchProjection(ConfiguredProjection):
    """Production affine over only the live input/output rectangle.

    H is parameter capacity, not an instruction to allocate zero carrier
    lanes. Calling the module retains ordinary hooks and parameter ownership.
    """

    def forward(self, values: torch.Tensor, output_lane_count: int) -> torch.Tensor:
        return F.linear(
            values, self.weight[:output_lane_count, :values.shape[1]],
            None if self.bias is None else self.bias[:output_lane_count],
        )


def initialize_coefficient_projection_biases_(
    *projections: ConfiguredProjection,
) -> None:
    """Start learned coefficient affines without a synthetic DC signal."""

    with torch.no_grad():
        for projection in projections:
            match projection.bias:
                case None:
                    pass
                case bias:
                    bias.zero_()


def _torch_bf16_autoembedding_affine(
    lane_count: int,
    embedding: ConfiguredProjection,
    unembedding: ConfiguredProjection,
) -> torch.Tensor:
    """Compose the live rectangle of one Torch-BF16 affine pair."""

    embedding_weight = embedding.weight[:, :lane_count]
    unembedding_weight = unembedding.weight[:lane_count, :]
    weight = torch.matmul(
        unembedding_weight,
        embedding_weight,
    )
    match embedding.bias, unembedding.bias:
        case None, None:
            intercept = weight.new_zeros(lane_count)
        case None, output_bias:
            intercept = output_bias[:lane_count]
        case input_bias, None:
            intercept = F.linear(input_bias, unembedding_weight)
        case input_bias, output_bias:
            intercept = F.linear(
                input_bias,
                unembedding_weight,
                output_bias[:lane_count],
            )
    return torch.cat((weight, intercept[:, None]), dim=1)


def autoembed_coefficient_row_live_prefixes(
    values: torch.Tensor,
    projection_family_ids: torch.Tensor,
    input_lane_counts: torch.Tensor,
    coarsest_embedding: ConfiguredProjection,
    refined_embedding: ConfiguredProjection,
    coarsest_unembedding: ConfiguredProjection,
    refined_unembedding: ConfiguredProjection,
) -> torch.Tensor:
    """Apply Torch-BF16 production affine parameters without H-wide rows.

    Standalone autoembedding admits only the ``torch_bf16`` coefficient
    backend. Its two configured projections are ordinary affine maps, so the
    live input columns and output rows determine the composed ``K*C -> K*C`` map.
    This is the same learned parameterization without an alternate projection
    bank or an ``N x H`` zero-extended data carrier. Input-quantizing backends
    are deliberately outside this functional's domain because their response
    cannot be reconstructed by an affine composition.
    """

    affines = torch.stack((
        _torch_bf16_autoembedding_affine(
            values.shape[1], coarsest_embedding, coarsest_unembedding,
        ),
        _torch_bf16_autoembedding_affine(
            values.shape[1], refined_embedding, refined_unembedding,
        ),
    ))
    return apply_coefficient_row_affines(
        coefficient_projection_input(values, input_lane_counts, coarsest_embedding.weight.shape[1]),
        projection_family_ids, affines,
    )


__all__ = [
    "CoefficientPatchProjection",
    "coefficient_projection_input",
    "autoembed_coefficient_row_live_prefixes",
    "initialize_coefficient_projection_biases_",
]
