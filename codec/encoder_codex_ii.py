from typing import NamedTuple

import torch

from src.dnn.modules import CodexIIITokenizer, CodexIIIVocabulary

from .linear_attention import LinearAttentionLayer
from .query import OrdinalQuery
from .token_vocabulary import SparseFactorizedVocabulary
from .token_vocabulary import LookupFreeBinaryVocabulary
from .token_vocabulary import LookupFreeScalarVocabulary
from .token_vocabulary import RoutedNVFP4Vocabulary
from .tokenizer import (
    FactorizedNearestTokenizer,
    LookupFreeBinaryTokenizer,
    LookupFreeScalarTokenizer,
    RoutedNVFP4Tokenizer,
)


class SparseEncoding(NamedTuple):
    ids: torch.Tensor
    quantized: torch.Tensor
    passthrough: torch.Tensor
    residual: torch.Tensor
    codebook_residual: torch.Tensor
    coefficients: torch.Tensor
    total_groups: int
    quantized_slices: torch.Tensor | None
    passthrough_slices: torch.Tensor | None
    active_components: torch.Tensor | None = None


class _AttentionUpdate(torch.nn.Module):
    """One linear-attention update used inside a reversible lifting pair."""

    def __init__(self, spec, k: int, feature: int, *, causal: bool):
        super().__init__()
        model = spec.width.model
        if model % spec.width.heads:
            raise ValueError("model width must be divisible by the attention head count")

        self.feature = feature
        self.embed = torch.nn.Linear(feature, model, bias=False)
        self.names = OrdinalQuery(spec, k)

        self.update = LinearAttentionLayer(spec, causal=causal)
        self.to_feature = torch.nn.Linear(model, feature, bias=False)
        self.gate = torch.nn.Parameter(torch.zeros(()))
        self.eps = spec.norm.eps
        torch.nn.init.normal_(self.to_feature.weight, std=spec.init.std)

    def forward(
        self, coefficients: torch.Tensor, ordinals: torch.Tensor
    ) -> torch.Tensor:
        if coefficients.ndim != 3 or coefficients.shape[-1] != self.feature:
            raise ValueError(
                "lifting coefficients must have shape "
                f"[batch, sequence, {self.feature}]"
            )
        if ordinals.ndim != 1 or ordinals.numel() != coefficients.shape[1]:
            raise ValueError("ordinals must be one-dimensional and match the sequence")

        hidden = self.embed(coefficients)
        # FORCED: positional names only modulate content. Consequently every
        # lifting update fixes the origin and zero coefficients decode to zero.
        hidden = hidden * (
            1.0 + torch.tanh(self.names(ordinals)).unsqueeze(0)
        )
        hidden = self.update(hidden)
        update = self.to_feature(hidden)
        squared_epsilon = self.eps * self.eps
        source_rms = (
            coefficients.pow(2).mean(dim=(1, 2), keepdim=True)
            + squared_epsilon
        ).sqrt()
        update_rms = (
            update.pow(2).mean(dim=(1, 2), keepdim=True)
            + squared_epsilon
        ).sqrt()
        normalized = update * source_rms / update_rms
        # FORCED: tanh bounds the learned lifting strength and the RMS quotient
        # prevents an exact-but-ill-conditioned expand/contract gauge.
        return torch.tanh(self.gate) * normalized


class _ReversibleBlock(torch.nn.Module):
    def __init__(self, spec, k: int, *, causal: bool):
        super().__init__()
        feature = spec.width.brick
        # FORCED: additive coupling requires two equal coordinate partitions.
        if feature % 2:
            raise ValueError("brick width must be even for reversible coupling")
        half = feature // 2
        self.f = _AttentionUpdate(spec, k, half, causal=causal)
        self.g = _AttentionUpdate(spec, k, half, causal=causal)

    def forward(
        self, coefficients: torch.Tensor, ordinals: torch.Tensor
    ) -> torch.Tensor:
        # FORCED: the two equal parts are the algebraic lifting partition.
        left, right = coefficients.chunk(2, dim=-1)
        lifted_left = left + self.f(right, ordinals)
        lifted_right = right + self.g(lifted_left, ordinals)
        return torch.cat((lifted_left, lifted_right), dim=-1)

    def inverse(
        self, coefficients: torch.Tensor, ordinals: torch.Tensor
    ) -> torch.Tensor:
        # The inverse follows directly by reversing the two additive updates.
        lifted_left, lifted_right = coefficients.chunk(2, dim=-1)
        right = lifted_right - self.g(lifted_left, ordinals)
        left = lifted_left - self.f(right, ordinals)
        return torch.cat((left, right), dim=-1)


class ReversibleTransform(torch.nn.Module):
    """Full-dimensional attention lifting with an exact algebraic inverse."""

    def __init__(self, spec, k: int, *, causal: bool):
        super().__init__()
        self.feature = spec.width.brick
        self.blocks = torch.nn.ModuleList(
            [
                _ReversibleBlock(spec, k, causal=causal)
                for _ in range(spec.depth.encoder)
            ]
        )

    def forward(
        self, coefficients: torch.Tensor, ordinals: torch.Tensor
    ) -> torch.Tensor:
        result = coefficients
        for block in self.blocks:
            result = block(result, ordinals)
        return result

    def inverse(
        self, coefficients: torch.Tensor, ordinals: torch.Tensor
    ) -> torch.Tensor:
        result = coefficients
        for block in reversed(self.blocks):
            result = block.inverse(result, ordinals)
        return result


class FactorizedTokenQuantizer(FactorizedNearestTokenizer):
    """One-token VQ interface over the sparse-factorized embedding matrix."""

    def __init__(
        self,
        *,
        dimension: int,
        component_entries: int,
        components: int,
        amplitudes: torch.Tensor,
        trainable_amplitudes: bool,
        beam_width: int = 1,
        straight_through_temperature: float = 1.0,
        learnable_transforms: bool = True,
        transform_seed: int = 0,
    ):
        vocabulary = SparseFactorizedVocabulary(
            dimension=dimension,
            component_entries=component_entries,
            components=components,
            amplitudes=amplitudes,
            trainable_amplitudes=trainable_amplitudes,
            learnable_transforms=learnable_transforms,
            transform_seed=transform_seed,
        )
        super().__init__(
            vocabulary,
            beam_width=beam_width,
            straight_through_temperature=straight_through_temperature,
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Lift historical axis-vocabulary checkpoints at exact identity."""
        legacy_amplitudes = prefix + "amplitudes"
        amplitudes = prefix + "vocabulary.amplitudes"
        if legacy_amplitudes in state_dict and amplitudes not in state_dict:
            state_dict[amplitudes] = state_dict.pop(legacy_amplitudes)
        lift = self.vocabulary.slice_lift
        if lift.directions is not None:
            directions = prefix + "vocabulary.slice_lift.directions"
            gates = prefix + "vocabulary.slice_lift.gates"
            if directions not in state_dict:
                state_dict[directions] = lift.directions.detach().clone()
            if gates not in state_dict:
                state_dict[gates] = lift.gates.detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


def token_quantizer_from_spec(
    spec,
    amplitudes: torch.Tensor,
    *,
    trainable_amplitudes: bool,
) -> torch.nn.Module:
    """Construct the one-token VQ analysis/embedding pair from a codec spec."""
    kind = str(getattr(spec.codebook, "kind", "sparse_additive"))
    if kind == "lookup_free_binary":
        vocabulary = LookupFreeBinaryVocabulary(
            dimension=spec.codebook.dim,
            bits=int(spec.codebook.bits),
            initial_scale=float(
                getattr(spec.codebook, "initial_scale", 0.25)
            ),
        )
        return LookupFreeBinaryTokenizer(
            vocabulary,
            straight_through_temperature=float(
                getattr(
                    spec.experiment,
                    "tokenizer_straight_through_temperature",
                    1.0,
                )
            ),
            max_tokens=int(spec.codebook.tokens),
            routing_momentum=float(
                getattr(
                    spec.experiment,
                    "tokenizer_routing_momentum",
                    0.05,
                )
            ),
            routing_epsilon=float(spec.norm.eps),
        )
    if kind == "lookup_free_scalar":
        vocabulary = LookupFreeScalarVocabulary(
            dimension=spec.codebook.dim,
            factors=int(spec.codebook.factors),
            levels=int(spec.codebook.levels),
            initial_scale=float(
                getattr(spec.codebook, "initial_scale", 0.2)
            ),
        )
        return LookupFreeScalarTokenizer(
            vocabulary,
            straight_through_temperature=float(
                getattr(
                    spec.experiment,
                    "tokenizer_straight_through_temperature",
                    0.25,
                )
            ),
        )
    if kind == "routed_nvfp4":
        vocabulary = RoutedNVFP4Vocabulary(
            dimension=spec.codebook.dim,
            active=int(spec.codebook.active),
            level_scale=float(spec.codebook.level_scale),
        )
        return RoutedNVFP4Tokenizer(
            vocabulary,
            router_temperature=float(
                getattr(
                    spec.experiment,
                    "tokenizer_router_temperature",
                    0.2,
                )
            ),
            value_temperature=float(
                getattr(
                    spec.experiment,
                    "tokenizer_straight_through_temperature",
                    0.25,
                )
            ),
            routing_epsilon=float(spec.norm.eps),
        )
    if kind == "codex_iii":
        vocabulary = CodexIIIVocabulary(
            dimension=int(spec.codebook.dim),
            max_components=int(spec.codebook.max_components),
            amplitudes=amplitudes,
            trainable_amplitudes=trainable_amplitudes,
            maximum_amplitude=float(spec.codebook.maximum_amplitude),
        )
        return CodexIIITokenizer(
            vocabulary,
            temperature=float(
                getattr(
                    spec.experiment,
                    "tokenizer_temperature",
                    getattr(
                        spec.experiment,
                        "tokenizer_straight_through_temperature",
                        0.4,
                    ),
                )
            ),
            router_strength=float(
                getattr(
                    spec.experiment,
                    "tokenizer_router_strength",
                    0.5,
                )
            ),
            eps=float(spec.norm.eps),
        )
    if kind != "sparse_additive":
        raise ValueError(f"unknown token vocabulary kind {kind!r}")
    return FactorizedTokenQuantizer(
        dimension=spec.codebook.dim,
        component_entries=spec.codebook.entries,
        components=spec.codebook.stages,
        amplitudes=amplitudes,
        trainable_amplitudes=trainable_amplitudes,
        beam_width=int(
            getattr(spec.experiment, "tokenizer_beam_width", 1)
        ),
        straight_through_temperature=float(
            getattr(
                spec.experiment,
                "tokenizer_straight_through_temperature",
                1.0,
            )
        ),
        learnable_transforms=bool(
            getattr(
                spec.experiment,
                "learnable_token_factor_transforms",
                False,
            )
        ),
        transform_seed=int(getattr(spec.codebook, "seed", 0)),
    )


class Encoder(torch.nn.Module):
    """Codex coding scheme II: reversible attention plus sparse axis tokens."""

    def __init__(
        self,
        spec,
        k: int,
        amplitudes: torch.Tensor,
        *,
        trainable_amplitudes: bool,
        causal_updates: bool,
    ):
        super().__init__()
        self.feature = spec.width.brick
        self.group = spec.codebook.dim
        if self.feature % self.group:
            raise ValueError("code dimension must divide brick width exactly")

        self.groups_per_brick = self.feature // self.group
        self.transform = ReversibleTransform(spec, k, causal=causal_updates)
        self.quantizer = token_quantizer_from_spec(
            spec,
            amplitudes,
            trainable_amplitudes=trainable_amplitudes,
        )

    def coefficients(
        self, bricks: torch.Tensor, ordinals: torch.Tensor
    ) -> torch.Tensor:
        if bricks.ndim != 3 or bricks.shape[-1] != self.feature:
            raise ValueError(
                f"bricks must have shape [batch, sequence, {self.feature}]"
            )
        if bricks.shape[1] == 0:
            raise ValueError("the coefficient sequence cannot be empty")
        if ordinals.ndim != 1 or ordinals.numel() != bricks.shape[1]:
            raise ValueError("ordinals must be one-dimensional and match the sequence")
        return self.transform(bricks, ordinals)

    def forward(
        self,
        bricks: torch.Tensor,
        ordinals: torch.Tensor,
        *,
        budget: int,
    ) -> SparseEncoding:
        coefficients = self.coefficients(bricks, ordinals)
        batch, sequence, _ = coefficients.shape
        groups = coefficients.reshape(
            batch,
            sequence,
            self.groups_per_brick,
            self.group,
        ).reshape(batch, sequence * self.groups_per_brick, self.group)
        total_groups = groups.shape[1]
        if budget < 0 or budget > total_groups:
            raise ValueError(f"budget must be between 0 and {total_groups}")

        coded = groups[:, :budget]
        if budget == 0:
            ids = torch.empty(
                batch,
                0,
                dtype=torch.int64,
                device=bricks.device,
            )
            quantized = coded
            passthrough = coded
            residual = coded
            codebook_residual = coded
            quantized_slices = None
            passthrough_slices = None
        else:
            tokenization = self.quantizer(coded)
            ids = tokenization.ids
            quantized = tokenization.quantized
            passthrough = tokenization.passthrough
            residual = tokenization.commitment_residual
            codebook_residual = tokenization.codebook_residual
            quantized_slices = tokenization.quantized_slices
            passthrough_slices = tokenization.passthrough_slices

        return SparseEncoding(
            ids=ids,
            quantized=quantized,
            passthrough=passthrough,
            residual=residual,
            codebook_residual=codebook_residual,
            coefficients=coefficients,
            total_groups=total_groups,
            quantized_slices=quantized_slices,
            passthrough_slices=passthrough_slices,
        )
