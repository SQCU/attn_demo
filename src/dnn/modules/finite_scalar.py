"""Tied orthogonal finite-scalar tokenization for packed latent vectors."""

from typing import NamedTuple
import math

import torch
from torch import nn


class FiniteScalarTokenization(NamedTuple):
    """One public ID and its hard, identity-STE latent reconstruction."""

    ids: torch.Tensor
    quantized: torch.Tensor
    passthrough: torch.Tensor
    commitment_residual: torch.Tensor


class TiedOrthogonalFiniteScalarQuantizer(nn.Module):
    r"""One opaque categorical token names one Cartesian FSQ row.

    For ``F`` factors and ``L`` levels, one public ID names one row of the
    implicit ``L**F``-row embedding matrix. The base-``L`` digits are private
    arithmetic used to apply that row; they are not a tuple of public tokens.

    Analysis and synthesis share one square orthogonal frame ``U``:

        a = z U^T
        c_i = nearest(scale_i * level_j, a_i)
        token = sum_i digit_i L**i
        q = c U

    The training value is ``q + z - stop_gradient(z)``. Its forward value is
    the exact row selected by the transmitted ID, its derivative with respect
    to ``z`` is identity, and reconstruction gradients also reach the selected
    scales and the same orthogonal frame used by decoder lookup.
    """

    def __init__(
        self,
        factors: int,
        levels: int,
        initial_scale: float,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.frame = nn.Parameter(torch.eye(factors, **factory))
        self.log_scales = nn.Parameter(
            torch.full(
                (factors,),
                math.log(initial_scale),
                **factory,
            )
        )
        self.register_buffer(
            "scalar_levels",
            torch.arange(levels, **factory) - (levels - 1) / 2.0,
        )
        self.register_buffer(
            "row_strides",
            torch.tensor(
                tuple(levels**power for power in range(factors)),
                dtype=torch.int64,
                device=device,
            ),
            persistent=False,
        )
        self.factors = int(factors)
        self.levels = int(levels)
        self.vocabulary_size = int(levels**factors)
        self.bits_per_token = math.log2(self.vocabulary_size)

    def basis(self) -> torch.Tensor:
        """Return the learned square frame projected onto O(F)."""

        return torch.linalg.qr(
            self.frame.float(),
            mode="reduced",
        ).Q.to(dtype=self.frame.dtype)

    def scales(self) -> torch.Tensor:
        """Positive learned scalar units with bounded numerical exponent."""

        return self.log_scales.clamp(-8.0, 8.0).exp()

    def factor_levels(self) -> torch.Tensor:
        return self.scales()[:, None] * self.scalar_levels[None, :]

    def prepare_frozen_serving_factors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.basis(), self.factor_levels()

    def row_components(self, token_ids: torch.Tensor) -> torch.Tensor:
        ids = token_ids.to(torch.int64)
        return (ids[..., None] // self.row_strides) % self.levels

    def row_ids(self, components: torch.Tensor) -> torch.Tensor:
        return (
            components.to(torch.int64) * self.row_strides
        ).sum(dim=-1)

    def _analysis_components(
        self,
        vectors: torch.Tensor,
        basis: torch.Tensor,
        factor_levels: torch.Tensor,
    ) -> torch.Tensor:
        coefficients = torch.einsum("...d,df->...f", vectors, basis)
        return (
            coefficients[..., None] - factor_levels
        ).square().argmin(dim=-1)

    def _lookup_factors(
        self,
        token_ids: torch.Tensor,
        basis: torch.Tensor,
        factor_levels: torch.Tensor,
    ) -> torch.Tensor:
        components = self.row_components(token_ids)
        coefficients = factor_levels.gather(
            1,
            components.reshape(-1, self.factors).transpose(0, 1),
        ).transpose(0, 1).reshape(*components.shape)
        return torch.einsum("...f,df->...d", coefficients, basis)

    def quantize_ids(self, vectors: torch.Tensor) -> torch.Tensor:
        basis, factor_levels = self.prepare_frozen_serving_factors()
        return self.row_ids(
            self._analysis_components(vectors, basis, factor_levels)
        )

    def quantize_ids_with_frozen_factors(
        self,
        vectors: torch.Tensor,
        factors: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        return self.row_ids(
            self._analysis_components(vectors, factors[0], factors[1])
        )

    def lookup(self, token_ids: torch.Tensor) -> torch.Tensor:
        basis, factor_levels = self.prepare_frozen_serving_factors()
        return self._lookup_factors(
            token_ids,
            basis,
            factor_levels,
        )

    def lookup_with_frozen_factors(
        self,
        token_ids: torch.Tensor,
        factors: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        return self._lookup_factors(token_ids, factors[0], factors[1])

    def forward(self, vectors: torch.Tensor) -> FiniteScalarTokenization:
        basis = self.basis()
        factor_levels = self.factor_levels()
        components = self._analysis_components(
            vectors,
            basis,
            factor_levels,
        )
        ids = self.row_ids(components)
        quantized = self._lookup_factors(
            ids,
            basis,
            factor_levels,
        )
        return FiniteScalarTokenization(
            ids=ids,
            quantized=quantized,
            passthrough=quantized + vectors - vectors.detach(),
            commitment_residual=vectors - quantized.detach(),
        )


__all__ = [
    "FiniteScalarTokenization",
    "TiedOrthogonalFiniteScalarQuantizer",
]
