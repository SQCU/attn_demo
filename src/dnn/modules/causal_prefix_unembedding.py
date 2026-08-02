"""Factorized coefficient unembedding at every causal token position."""

from typing import NamedTuple

import torch
from torch import nn

from dc_attention import ragged_cartesian_indices


class CausalPrefixUnembeddingOutput(NamedTuple):
    """Packed token-prefix by coefficient-address reconstructions."""

    values: torch.Tensor
    source_indices: torch.Tensor
    destination_indices: torch.Tensor


class CausalPrefixCoefficientUnembedding(nn.Module):
    r"""Unembed every causal state into one complete coefficient document.

    For a token state ``g_t`` and Morton/layout address ``r_j`` this computes

    ``x'_(t,j) = sum_h A(g_t)[h, :] B(r_j)[h]``.

    The learned rank factorization is one linear output head evaluated at every
    decoder sequence position.  It is neither attention nor a routed writer:
    no destination is selected, no token document is replayed, and prefix
    causality comes entirely from the decoder state ``g_t``.
    """

    def __init__(
        self,
        source_dim: int,
        destination_dim: int,
        output_dim: int,
        rank: int,
        *,
        bias: bool,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.source = nn.Linear(
            source_dim,
            rank * output_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.destination = nn.Linear(
            destination_dim,
            rank,
            bias=False,
            device=device,
            dtype=dtype,
        )
        output_bias = torch.zeros(output_dim, device=device, dtype=dtype)
        if bias:
            self.output_bias = nn.Parameter(output_bias)
        else:
            self.register_buffer(
                "output_bias",
                output_bias,
                persistent=False,
            )
        self.output_dim = output_dim
        self.rank = rank
        self.scale = rank**-0.5

    def forward(
        self,
        source_states: torch.Tensor,
        source_offsets: torch.Tensor,
        destination_features: torch.Tensor,
        destination_offsets: torch.Tensor,
    ) -> CausalPrefixUnembeddingOutput:
        """Return every in-document prefix-state/address unembedding."""

        pairs = ragged_cartesian_indices(
            source_offsets,
            destination_offsets,
        )
        source_factors = self.source(source_states).reshape(
            source_states.shape[0],
            self.rank,
            self.output_dim,
        )
        destination_factors = self.destination(destination_features)
        values = (
            source_factors.index_select(0, pairs.left_ids)
            * destination_factors.index_select(
                0,
                pairs.right_ids,
            )[:, :, None]
        ).sum(dim=1) * self.scale
        values = values + self.output_bias
        return CausalPrefixUnembeddingOutput(
            values=values,
            source_indices=pairs.left_ids,
            destination_indices=pairs.right_ids,
        )

    def terminal(
        self,
        source_states: torch.Tensor,
        source_offsets: torch.Tensor,
        destination_features: torch.Tensor,
        destination_offsets: torch.Tensor,
    ) -> CausalPrefixUnembeddingOutput:
        """Unembed only the final causal state of each packed document."""

        final_states = source_states.index_select(
            0,
            source_offsets[1:].to(torch.int64) - 1,
        )
        final_offsets = torch.arange(
            final_states.shape[0] + 1,
            dtype=source_offsets.dtype,
            device=source_offsets.device,
        )
        return self(
            final_states,
            final_offsets,
            destination_features,
            destination_offsets,
        )


__all__ = [
    "CausalPrefixCoefficientUnembedding",
    "CausalPrefixUnembeddingOutput",
]
