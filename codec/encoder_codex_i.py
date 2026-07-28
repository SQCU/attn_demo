from typing import NamedTuple

import torch

from .linear_attention import LinearAttentionLayer
from .query import OrdinalQuery


class SymbolEncoding(NamedTuple):
    symbols: torch.Tensor
    dequantized: torch.Tensor
    passthrough: torch.Tensor
    reconstruction: torch.Tensor


class _CausalPredictor(torch.nn.Module):
    """A strictly causal, coefficient-space transformer predictor."""

    def __init__(self, spec, k: int):
        super().__init__()
        feature = spec.width.brick
        model = spec.width.model
        if model % spec.width.heads:
            raise ValueError("model width must be divisible by the attention head count")

        self.feature = feature
        self.embed = torch.nn.Linear(feature, model, bias=False)
        self.names = OrdinalQuery(spec, k)
        self.trunk = torch.nn.ModuleList(
            [
                LinearAttentionLayer(spec, causal=True)
                for _ in range(spec.depth.encoder)
            ]
        )
        self.to_prediction = torch.nn.Linear(model, feature, bias=False)

        # FORCED: zero is the neutral prediction. This makes the analysis and
        # synthesis transforms identity maps at initialization while retaining
        # an exact inverse for every later parameter value.
        torch.nn.init.zeros_(self.to_prediction.weight)

    def forward(
        self, shifted_coefficients: torch.Tensor, ordinals: torch.Tensor
    ) -> torch.Tensor:
        if shifted_coefficients.ndim != 3:
            raise ValueError("coefficients must have shape [batch, sequence, feature]")
        if shifted_coefficients.shape[-1] != self.feature:
            raise ValueError(
                f"expected coefficient width {self.feature}, "
                f"got {shifted_coefficients.shape[-1]}"
            )
        if ordinals.ndim != 1 or ordinals.numel() != shifted_coefficients.shape[1]:
            raise ValueError("ordinals must be one-dimensional and match the sequence")

        hidden = self.embed(shifted_coefficients)
        # FORCED: names modulate coefficient responses but cannot synthesize a
        # content-independent field. The predictor therefore maps zero history to zero.
        hidden = hidden * (
            1.0 + torch.tanh(self.names(ordinals)).unsqueeze(0)
        )
        for layer in self.trunk:
            hidden = layer(hidden)
        return self.to_prediction(hidden)

    def step(
        self,
        shifted_coefficient: torch.Tensor,
        ordinal: torch.Tensor,
        cache,
    ):
        if shifted_coefficient.ndim != 3 or shifted_coefficient.shape[1] != 1:
            raise ValueError(
                "an incremental coefficient must have shape [batch, 1, feature]"
            )
        if shifted_coefficient.shape[-1] != self.feature:
            raise ValueError(
                f"expected coefficient width {self.feature}, "
                f"got {shifted_coefficient.shape[-1]}"
            )
        if ordinal.ndim != 1 or ordinal.numel() != 1:
            raise ValueError("an incremental ordinal must contain exactly one name")

        hidden = self.embed(shifted_coefficient)
        hidden = hidden * (
            1.0 + torch.tanh(self.names(ordinal)).unsqueeze(0)
        )
        previous = [None] * len(self.trunk) if cache is None else cache
        if len(previous) != len(self.trunk):
            raise ValueError("the predictor cache has the wrong layer count")

        current = []
        for layer, layer_cache in zip(self.trunk, previous):
            hidden, layer_cache = layer.step(hidden, layer_cache)
            current.append(layer_cache)
        return self.to_prediction(hidden), current


class Encoder(torch.nn.Module):
    """Codex coding scheme I: exact causal innovation analysis."""

    def __init__(self, spec, k: int):
        super().__init__()
        self.predictor = _CausalPredictor(spec, k)
        self.feature = spec.width.brick

    def _check(
        self, coefficients: torch.Tensor, ordinals: torch.Tensor
    ) -> None:
        if coefficients.ndim != 3:
            raise ValueError("coefficients must have shape [batch, sequence, feature]")
        if coefficients.shape[1] == 0:
            raise ValueError("the causal sequence cannot be empty")
        if coefficients.shape[-1] != self.feature:
            raise ValueError(
                f"expected coefficient width {self.feature}, "
                f"got {coefficients.shape[-1]}"
            )
        if ordinals.ndim != 1 or ordinals.numel() != coefficients.shape[1]:
            raise ValueError("ordinals must be one-dimensional and match the sequence")

    @staticmethod
    def _shift(coefficients: torch.Tensor) -> torch.Tensor:
        # FORCED: one zero-valued beginning-of-sequence coefficient is the
        # unique shift that makes prediction at t depend only on coefficients < t.
        beginning = torch.zeros_like(coefficients[:, :1])
        return torch.cat((beginning, coefficients[:, :-1]), dim=1)

    def forward(
        self, coefficients: torch.Tensor, ordinals: torch.Tensor
    ) -> torch.Tensor:
        """Return full-precision innovations.

        The paired decoder is an exact algebraic inverse: quantization is not
        required for the transform itself.
        """
        self._check(coefficients, ordinals)
        prediction = self.predictor(self._shift(coefficients), ordinals)
        return coefficients - prediction

    @staticmethod
    def _step(
        step,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        delta = torch.as_tensor(step, dtype=reference.dtype, device=reference.device)
        # FORCED: a scalar quantization interval must be strictly positive.
        if torch.any(delta <= 0):
            raise ValueError("every scalar quantization step must be positive")
        try:
            torch.broadcast_shapes(delta.shape, reference.shape)
        except RuntimeError as error:
            raise ValueError(
                "the quantization step must broadcast over coefficient vectors"
            ) from error
        return delta

    def encode_symbols(
        self,
        coefficients: torch.Tensor,
        ordinals: torch.Tensor,
        step,
    ) -> SymbolEncoding:
        """Closed-loop scalar coding with decoder-synchronous causal context."""
        self._check(coefficients, ordinals)
        delta = self._step(step, coefficients[:, :1])

        decoded = []
        symbols = []
        dequantized = []
        passthrough = []
        cache = None
        shifted = torch.zeros_like(coefficients[:, :1])

        for index in range(coefficients.shape[1]):
            prediction, cache = self.predictor.step(
                shifted,
                ordinals[index : index + 1],
                cache,
            )
            innovation = coefficients[:, index : index + 1] - prediction

            integer = torch.round(innovation / delta).to(torch.int64)
            hard = integer.to(coefficients.dtype) * delta

            # FORCED: hard values are used in the forward pass so encoder and
            # decoder contexts match; this identity derivative is the usual
            # straight-through relaxation for the rounding discontinuity.
            straight_through = hard + innovation - innovation.detach()
            reconstruction = prediction + hard

            symbols.append(integer)
            dequantized.append(hard)
            passthrough.append(straight_through)
            decoded.append(reconstruction)
            shifted = reconstruction

        return SymbolEncoding(
            symbols=torch.cat(symbols, dim=1),
            dequantized=torch.cat(dequantized, dim=1),
            passthrough=torch.cat(passthrough, dim=1),
            reconstruction=torch.cat(decoded, dim=1),
        )
