from typing import NamedTuple

import torch

from .token_vocabulary import (
    LookupFreeBinaryVocabulary,
    LookupFreeScalarVocabulary,
    RoutedNVFP4Vocabulary,
    SparseFactorizedVocabulary,
)


class Tokenization(NamedTuple):
    """The complete ordinary VQ result for a sequence of encoder vectors."""

    ids: torch.Tensor
    quantized: torch.Tensor
    passthrough: torch.Tensor
    commitment_residual: torch.Tensor
    codebook_residual: torch.Tensor
    quantized_slices: torch.Tensor | None
    passthrough_slices: torch.Tensor | None


class FactorizedNearestTokenizer(torch.nn.Module):
    """Nearest-row analysis for a sparse-factorized categorical vocabulary.

    Search may exploit E's additive factorization, but the result is always one
    row of E and therefore one scalar token.  Greedy additive search reproduces
    conventional RVQ.  Beam search is a better approximation to nearest-neighbor
    search in the same composite codebook; it does not alter the token format.
    """

    def __init__(
        self,
        vocabulary: SparseFactorizedVocabulary,
        *,
        beam_width: int = 1,
        straight_through_temperature: float = 1.0,
    ):
        super().__init__()
        if beam_width <= 0:
            raise ValueError("beam width must be positive")
        if straight_through_temperature <= 0.0:
            raise ValueError("straight-through temperature must be positive")
        self.vocabulary = vocabulary
        self.beam_width = int(beam_width)
        self.straight_through_temperature = float(
            straight_through_temperature
        )

    @property
    def dimension(self) -> int:
        return self.vocabulary.dimension

    @property
    def vocabulary_size(self) -> int:
        return self.vocabulary.vocabulary_size

    @property
    def bits_per_token(self) -> float:
        return self.vocabulary.bits_per_token

    @property
    def components_per_token(self) -> int:
        return self.vocabulary.components

    @property
    def component_entries(self) -> int:
        return self.vocabulary.component_entries

    @property
    def amplitudes(self) -> torch.Tensor:
        return self.vocabulary.amplitudes

    def synthesis(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.vocabulary.embedding(token_ids)

    @staticmethod
    def _metric(
        vectors: torch.Tensor,
        metric: torch.Tensor | None,
    ) -> torch.Tensor:
        if metric is None:
            return torch.ones_like(vectors)
        weights = torch.as_tensor(
            metric,
            dtype=vectors.dtype,
            device=vectors.device,
        )
        try:
            weights = torch.broadcast_to(weights, vectors.shape)
        except RuntimeError as error:
            raise ValueError(
                "quantizer metric must broadcast to the encoder vectors"
            ) from error
        if not torch.isfinite(weights).all() or torch.any(weights <= 0):
            raise ValueError("quantizer metric must be finite and positive")
        return weights

    @staticmethod
    def _scores(
        residual: torch.Tensor,
        table: torch.Tensor,
        metric: torch.Tensor,
    ) -> torch.Tensor:
        """Negative weighted distance with its row-constant term removed."""
        squared_metric = metric.square()
        return (
            2.0
            * torch.einsum(
                "...d,kd->...k",
                residual * squared_metric,
                table,
            )
            - torch.einsum(
                "...d,kd->...k",
                squared_metric,
                table.square(),
            )
        )

    def _greedy(
        self,
        vectors: torch.Tensor,
        metric: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = vectors
        quantized = torch.zeros_like(vectors)
        coordinates = []
        slices = []
        for table in self.vocabulary.component_tables():
            scores = self._scores(residual, table, metric)
            index = scores.argmax(dim=-1)
            hard = torch.nn.functional.embedding(index, table)
            if self.training and torch.is_grad_enabled():
                probabilities = torch.nn.functional.softmax(
                    scores / self.straight_through_temperature,
                    dim=-1,
                )
                soft = torch.einsum(
                    "...k,kd->...d",
                    probabilities,
                    table,
                )
                # Hard codebook row in the forward pass, categorical
                # probability geometry in the backward pass.
                selected = hard + soft - soft.detach()
            else:
                selected = hard
            coordinates.append(index)
            slices.append(selected)
            quantized = quantized + selected
            residual = residual - selected
        return (
            torch.stack(coordinates, dim=-1),
            quantized,
            torch.stack(slices, dim=-2),
        )

    def _beam(
        self,
        vectors: torch.Tensor,
        metric: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Beam search over additive rows of E.

        This is deliberately written against flattened encoder vectors so the
        beam is independent for every token position.  The beam width is capped
        by the number of partial vocabulary rows available at each component.
        """
        shape = vectors.shape[:-1]
        dimension = vectors.shape[-1]
        flat = vectors.reshape(-1, dimension)
        flat_metric = metric.reshape(-1, dimension)
        count = flat.shape[0]
        partial = flat.new_zeros(count, 1, dimension)
        paths = torch.empty(
            count,
            1,
            0,
            dtype=torch.int64,
            device=flat.device,
        )
        width = 1

        for table in self.vocabulary.component_tables():
            candidates = partial[:, :, None, :] + table[None, None, :, :]
            error = (flat[:, None, None, :] - candidates) * flat_metric[
                :, None, None, :
            ]
            cost = error.square().sum(dim=-1)
            available = width * table.shape[0]
            next_width = min(self.beam_width, available)
            _, flat_indices = cost.reshape(count, available).topk(
                next_width,
                dim=-1,
                largest=False,
                sorted=True,
            )
            parent = flat_indices // table.shape[0]
            component = flat_indices % table.shape[0]
            batch = torch.arange(count, device=flat.device)[:, None]
            parent_partial = partial[batch, parent]
            selected = torch.nn.functional.embedding(component, table)
            partial = parent_partial + selected
            parent_paths = paths[batch, parent]
            paths = torch.cat((parent_paths, component[..., None]), dim=-1)
            width = next_width

        coordinates = paths[:, 0].reshape(*shape, self.components_per_token)
        quantized = partial[:, 0].reshape(*shape, dimension)
        return coordinates, quantized

    def forward(
        self,
        vectors: torch.Tensor,
        *,
        metric: torch.Tensor | None = None,
    ) -> Tokenization:
        if vectors.ndim < 2 or vectors.shape[-1] != self.dimension:
            raise ValueError(
                "encoder vectors must end in the vocabulary embedding dimension"
            )
        weights = self._metric(vectors, metric)
        if self.training and torch.is_grad_enabled():
            coordinates, quantized, passthrough_slices = self._greedy(
                vectors,
                weights,
            )
        elif self.beam_width == 1:
            coordinates, quantized, passthrough_slices = self._greedy(
                vectors,
                weights,
            )
        else:
            coordinates, quantized = self._beam(vectors, weights)
            passthrough_slices = None

        token_ids = self.vocabulary.row_ids(coordinates)
        hard_slices = self.vocabulary.embedding_slices(token_ids)
        hard_quantized = hard_slices.sum(dim=-2)
        if passthrough_slices is None:
            passthrough_slices = hard_slices
        # ``quantized`` is numerically the same hard row, but its derivative is
        # the soft categorical routing derivative. The two explicitly oriented
        # residuals retain the canonical VQ codebook/commitment updates without
        # leaking the wrong stop-gradient orientation through the router.
        passthrough = quantized
        commitment = vectors - hard_quantized.detach()
        codebook = vectors.detach() - hard_quantized
        return Tokenization(
            ids=token_ids,
            quantized=hard_quantized,
            passthrough=passthrough,
            commitment_residual=commitment,
            codebook_residual=codebook,
            quantized_slices=hard_slices,
            passthrough_slices=passthrough_slices,
        )


class LookupFreeBinaryTokenizer(torch.nn.Module):
    """Tied linear unembedding, hard sign quantization, and decoder embedding."""

    def __init__(
        self,
        vocabulary: LookupFreeBinaryVocabulary,
        *,
        straight_through_temperature: float,
        max_tokens: int,
        routing_momentum: float,
        routing_epsilon: float,
    ):
        super().__init__()
        if straight_through_temperature <= 0.0:
            raise ValueError("straight-through temperature must be positive")
        if max_tokens <= 0:
            raise ValueError("routing normalization needs a positive token count")
        if not 0.0 < routing_momentum <= 1.0:
            raise ValueError("routing momentum must lie in (0, 1]")
        if routing_epsilon <= 0.0:
            raise ValueError("routing epsilon must be positive")
        self.vocabulary = vocabulary
        self.straight_through_temperature = float(
            straight_through_temperature
        )
        self.max_tokens = int(max_tokens)
        self.routing_momentum = float(routing_momentum)
        self.routing_epsilon = float(routing_epsilon)
        self.register_buffer(
            "running_mean",
            torch.zeros(max_tokens, vocabulary.bits),
        )
        self.register_buffer(
            "running_variance",
            torch.ones(max_tokens, vocabulary.bits),
        )
        self.beam_width = 1

    @property
    def dimension(self) -> int:
        return self.vocabulary.dimension

    @property
    def vocabulary_size(self) -> int:
        return self.vocabulary.vocabulary_size

    @property
    def bits_per_token(self) -> float:
        return self.vocabulary.bits_per_token

    @property
    def components_per_token(self) -> int:
        return self.vocabulary.bits

    @property
    def component_entries(self) -> int:
        return 2

    @property
    def amplitudes(self) -> torch.Tensor:
        # Compatibility/reporting view; these are not calibrated VQ centroids.
        scales = self.vocabulary.scales()
        return torch.stack((-scales, scales), dim=-1).flatten()

    def synthesis(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.vocabulary.embedding(token_ids)

    def forward(
        self,
        vectors: torch.Tensor,
        *,
        metric: torch.Tensor | None = None,
    ) -> Tokenization:
        if vectors.ndim != 3 or vectors.shape[-1] != self.dimension:
            raise ValueError(
                "lookup-free encoder vectors must have shape "
                "[batch, tokens, embedding dimension]"
            )
        if vectors.shape[1] <= 0 or vectors.shape[1] > self.max_tokens:
            raise ValueError("encoder token count exceeds routing normalization")
        if metric is not None:
            weights = torch.as_tensor(
                metric,
                dtype=vectors.dtype,
                device=vectors.device,
            )
            try:
                weights = torch.broadcast_to(weights, vectors.shape)
            except RuntimeError as error:
                raise ValueError(
                    "quantizer metric must broadcast to the encoder vectors"
                ) from error
            if not torch.allclose(weights, weights[..., :1]):
                raise ValueError(
                    "lookup-free orthogonal quantization currently requires "
                    "an isotropic vector metric"
                )

        basis = self.vocabulary.basis()
        scales = self.vocabulary.scales()
        coefficients = torch.einsum("...d,bd->...b", vectors, basis) / scales
        count = coefficients.shape[1]
        if self.training:
            mean = coefficients.float().mean(dim=0)
            variance = coefficients.float().var(dim=0, unbiased=False)
            with torch.no_grad():
                self.running_mean[:count].lerp_(
                    mean.detach(),
                    self.routing_momentum,
                )
                self.running_variance[:count].lerp_(
                    variance.detach(),
                    self.routing_momentum,
                )
        else:
            mean = self.running_mean[:count]
            variance = self.running_variance[:count]
        routed_coefficients = (
            coefficients - mean.to(coefficients.dtype).unsqueeze(0)
        ) / (
            variance.to(coefficients.dtype).unsqueeze(0)
            + self.routing_epsilon
        ).sqrt()
        components = (routed_coefficients >= 0).to(torch.int64)
        hard_signs = components.to(vectors.dtype).mul(2.0).sub(1.0)
        if self.training and torch.is_grad_enabled():
            soft_signs = torch.tanh(
                routed_coefficients / self.straight_through_temperature
            )
            routed_signs = hard_signs + soft_signs - soft_signs.detach()
        else:
            routed_signs = hard_signs
        routed = torch.einsum(
            "...b,bd->...d",
            routed_signs * scales,
            basis,
        )
        token_ids = self.vocabulary.row_ids(components)
        hard_quantized = self.vocabulary.embedding(token_ids)
        return Tokenization(
            ids=token_ids,
            quantized=hard_quantized,
            passthrough=routed,
            commitment_residual=vectors - hard_quantized.detach(),
            codebook_residual=torch.zeros_like(vectors),
            quantized_slices=None,
            passthrough_slices=None,
        )


class LookupFreeScalarTokenizer(torch.nn.Module):
    """Exact factorized nearest-row VQ with a soft categorical STE."""

    def __init__(
        self,
        vocabulary: LookupFreeScalarVocabulary,
        *,
        straight_through_temperature: float,
    ):
        super().__init__()
        if straight_through_temperature <= 0.0:
            raise ValueError("straight-through temperature must be positive")
        self.vocabulary = vocabulary
        self.straight_through_temperature = float(
            straight_through_temperature
        )
        self.beam_width = 1

    @property
    def dimension(self) -> int:
        return self.vocabulary.dimension

    @property
    def vocabulary_size(self) -> int:
        return self.vocabulary.vocabulary_size

    @property
    def bits_per_token(self) -> float:
        return self.vocabulary.bits_per_token

    @property
    def components_per_token(self) -> int:
        return self.vocabulary.factors

    @property
    def component_entries(self) -> int:
        return self.vocabulary.levels

    @property
    def amplitudes(self) -> torch.Tensor:
        return (
            self.vocabulary.scales()[:, None]
            * self.vocabulary.scalar_levels[None, :]
        ).flatten()

    def synthesis(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.vocabulary.embedding(token_ids)

    def forward(
        self,
        vectors: torch.Tensor,
        *,
        metric: torch.Tensor | None = None,
    ) -> Tokenization:
        if vectors.ndim != 3 or vectors.shape[-1] != self.dimension:
            raise ValueError(
                "finite-scalar encoder vectors must have shape "
                "[batch, tokens, embedding dimension]"
            )
        if metric is not None:
            weights = torch.as_tensor(
                metric,
                dtype=vectors.dtype,
                device=vectors.device,
            )
            try:
                weights = torch.broadcast_to(weights, vectors.shape)
            except RuntimeError as error:
                raise ValueError(
                    "quantizer metric must broadcast to the encoder vectors"
                ) from error
            if not torch.allclose(weights, weights[..., :1]):
                raise ValueError(
                    "orthogonal scalar quantization requires an isotropic metric"
                )

        basis = self.vocabulary.basis()
        scales = self.vocabulary.scales()
        coefficients = torch.einsum(
            "...d,fd->...f",
            vectors,
            basis,
        ) / scales
        levels = self.vocabulary.scalar_levels.to(coefficients.dtype)
        scores = -(
            coefficients[..., None] - levels
        ).square()
        components = scores.argmax(dim=-1)
        hard = torch.nn.functional.embedding(
            components,
            levels[:, None],
        ).squeeze(-1)
        if self.training and torch.is_grad_enabled():
            probabilities = torch.nn.functional.softmax(
                scores / self.straight_through_temperature,
                dim=-1,
            )
            soft = torch.einsum("...l,l->...", probabilities, levels)
            routed_coefficients = hard + soft - soft.detach()
        else:
            routed_coefficients = hard
        routed = torch.einsum(
            "...f,fd->...d",
            routed_coefficients * scales,
            basis,
        )
        token_ids = self.vocabulary.row_ids(components)
        hard_quantized = self.vocabulary.embedding(token_ids)
        return Tokenization(
            ids=token_ids,
            quantized=hard_quantized,
            passthrough=routed,
            commitment_residual=vectors - hard_quantized.detach(),
            codebook_residual=torch.zeros_like(vectors),
            quantized_slices=None,
            passthrough_slices=None,
        )


class RoutedNVFP4Tokenizer(torch.nn.Module):
    """Learned top-k support routing plus bounded four-bit value STEs.

    The router is an encoder policy only.  Its selected support and four-bit
    values are folded into one scalar vocabulary row name.  The decoder sees
    only that scalar ID and applies the matching embedding row.

    Router scores are bounded: a monotone [0, 1) magnitude score provides the
    useful step-zero policy, while a zero-initialized learned residual is
    passed through tanh.  Neither the policy nor the value alphabet can create
    a side channel by driving a floating-point scale toward extreme values.
    """

    def __init__(
        self,
        vocabulary: RoutedNVFP4Vocabulary,
        *,
        router_temperature: float,
        value_temperature: float,
        routing_epsilon: float,
    ):
        super().__init__()
        if router_temperature <= 0.0 or value_temperature <= 0.0:
            raise ValueError("router and value temperatures must be positive")
        if routing_epsilon <= 0.0:
            raise ValueError("routing epsilon must be positive")
        self.vocabulary = vocabulary
        self.router_temperature = float(router_temperature)
        self.value_temperature = float(value_temperature)
        self.routing_epsilon = float(routing_epsilon)
        self.router = torch.nn.Linear(
            vocabulary.dimension,
            vocabulary.dimension,
            bias=True,
        )
        torch.nn.init.zeros_(self.router.weight)
        torch.nn.init.zeros_(self.router.bias)
        self.beam_width = 1

    @property
    def dimension(self) -> int:
        return self.vocabulary.dimension

    @property
    def vocabulary_size(self) -> int:
        return self.vocabulary.vocabulary_size

    @property
    def bits_per_token(self) -> float:
        return self.vocabulary.bits_per_token

    @property
    def components_per_token(self) -> int:
        return self.vocabulary.active

    @property
    def component_entries(self) -> int:
        return self.vocabulary.alphabet_size

    @property
    def amplitudes(self) -> torch.Tensor:
        # A fixed, finite reporting/checkpoint view. There are no learned
        # centroids or per-input scales behind these values.
        return self.vocabulary.scalar_levels

    def synthesis(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.vocabulary.embedding(token_ids)

    def _soft_topk(self, logits: torch.Tensor) -> torch.Tensor:
        """A bounded sigmoid relaxation whose mass is exactly top-k sized."""
        temperature = self.router_temperature
        target = self.vocabulary.active
        low = logits.amin(dim=-1, keepdim=True) - 20.0 * temperature
        high = logits.amax(dim=-1, keepdim=True) + 20.0 * temperature
        for _ in range(20):
            threshold = (low + high) * 0.5
            mass = torch.sigmoid(
                (logits - threshold) / temperature
            ).sum(dim=-1, keepdim=True)
            # Raising the threshold lowers the selected mass.
            low = torch.where(mass > target, threshold, low)
            high = torch.where(mass > target, high, threshold)
        threshold = (low + high) * 0.5
        return torch.sigmoid((logits - threshold) / temperature)

    def forward(
        self,
        vectors: torch.Tensor,
        *,
        metric: torch.Tensor | None = None,
    ) -> Tokenization:
        if vectors.ndim != 3 or vectors.shape[-1] != self.dimension:
            raise ValueError(
                "routed four-bit vectors must have shape "
                "[batch, tokens, embedding dimension]"
            )
        if metric is not None:
            weights = torch.as_tensor(
                metric,
                dtype=vectors.dtype,
                device=vectors.device,
            )
            try:
                weights = torch.broadcast_to(weights, vectors.shape)
            except RuntimeError as error:
                raise ValueError(
                    "quantizer metric must broadcast to the encoder vectors"
                ) from error
            if not torch.allclose(weights, weights[..., :1]):
                raise ValueError(
                    "orthogonal routed quantization requires an isotropic metric"
                )

        basis = self.vocabulary.basis()
        coefficients = torch.einsum(
            "...d,fd->...f",
            vectors,
            basis,
        )
        normalized = coefficients / coefficients.float().pow(2).mean(
            dim=-1,
            keepdim=True,
        ).add(self.routing_epsilon).sqrt().to(coefficients.dtype)
        magnitude = normalized.abs() / (1.0 + normalized.abs())
        learned_scores = torch.tanh(self.router(normalized))
        logits = magnitude + learned_scores

        support = logits.topk(
            self.vocabulary.active,
            dim=-1,
            sorted=False,
        ).indices.sort(dim=-1).values
        hard_mask = torch.zeros_like(coefficients).scatter(
            -1,
            support,
            1.0,
        )
        if self.training and torch.is_grad_enabled():
            soft_mask = self._soft_topk(logits)
            routed_mask = hard_mask + soft_mask - soft_mask.detach()
        else:
            routed_mask = hard_mask

        levels = self.vocabulary.scalar_levels.to(coefficients.dtype)
        value_scores = -(
            coefficients[..., None] - levels
        ).square()
        all_components = value_scores.argmax(dim=-1)
        hard_values = torch.nn.functional.embedding(
            all_components,
            levels[:, None],
        ).squeeze(-1)
        if self.training and torch.is_grad_enabled():
            probabilities = torch.nn.functional.softmax(
                value_scores / self.value_temperature,
                dim=-1,
            )
            soft_values = torch.einsum(
                "...l,l->...",
                probabilities,
                levels,
            )
            routed_values = hard_values + soft_values - soft_values.detach()
        else:
            routed_values = hard_values

        components = all_components.gather(-1, support)
        token_ids = self.vocabulary.row_ids(support, components)
        hard_quantized = self.vocabulary.embedding(token_ids)
        routed_coefficients = routed_mask * routed_values
        routed = torch.einsum(
            "...f,fd->...d",
            routed_coefficients,
            basis,
        )
        return Tokenization(
            ids=token_ids,
            quantized=hard_quantized,
            passthrough=routed,
            commitment_residual=vectors - hard_quantized.detach(),
            codebook_residual=torch.zeros_like(vectors),
            quantized_slices=None,
            passthrough_slices=None,
        )
