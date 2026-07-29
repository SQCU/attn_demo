from typing import NamedTuple

import torch

from src.dnn.modules import CodexIIITokenizer, CodexIIIVocabulary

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
