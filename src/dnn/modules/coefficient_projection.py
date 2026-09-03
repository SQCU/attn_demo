"""Compact Torch-BF16 execution of the production coefficient affines."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from de_fault_transformer.factorized_projection import ConfiguredProjection

from src.data.header import (
    COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
    REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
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


def _torch_bf16_autoembedding_prefix(
    values: torch.Tensor,
    row_positions: torch.Tensor,
    embedding: ConfiguredProjection,
    unembedding: ConfiguredProjection,
) -> torch.Tensor:
    """Compose the live rectangle of one Torch-BF16 affine pair."""

    lane_count = values.shape[1]
    embedding_weight = embedding.weight[:, :lane_count]
    unembedding_weight = unembedding.weight[:lane_count, :]
    weight = torch.matmul(
        unembedding_weight,
        embedding_weight,
    )
    match embedding.bias, unembedding.bias:
        case None, None:
            intercept = None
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
    return F.linear(
        values.index_select(0, row_positions),
        weight,
        intercept,
    )


def autoembed_coefficient_row_live_prefixes(
    values: torch.Tensor,
    projection_family_ids: torch.Tensor,
    coarsest_embedding: ConfiguredProjection,
    refined_embedding: ConfiguredProjection,
    coarsest_unembedding: ConfiguredProjection,
    refined_unembedding: ConfiguredProjection,
) -> torch.Tensor:
    """Apply Torch-BF16 production affine parameters without H-wide rows.

    Standalone autoembedding admits only the ``torch_bf16`` coefficient
    backend. Its two configured projections are ordinary affine maps, so the
    live input columns and output rows determine the composed ``C -> C`` map.
    This is the same learned parameterization without an alternate projection
    bank or an ``N x H`` zero-extended data carrier. Input-quantizing backends
    are deliberately outside this functional's domain because their response
    cannot be reconstructed by an affine composition.
    """

    row_positions = torch.arange(
        values.shape[0],
        dtype=torch.int64,
        device=values.device,
    )
    coarsest_positions = row_positions[
        projection_family_ids == COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID
    ]
    refined_positions = row_positions[
        projection_family_ids == REFINED_BASIS_ROW_PROJECTION_FAMILY_ID
    ]
    result = torch.empty_like(values)
    result.index_copy_(
        0,
        coarsest_positions,
        _torch_bf16_autoembedding_prefix(
            values,
            coarsest_positions,
            coarsest_embedding,
            coarsest_unembedding,
        ),
    )
    result.index_copy_(
        0,
        refined_positions,
        _torch_bf16_autoembedding_prefix(
            values,
            refined_positions,
            refined_embedding,
            refined_unembedding,
        ),
    )
    return result


__all__ = [
    "autoembed_coefficient_row_live_prefixes",
    "initialize_coefficient_projection_biases_",
]
