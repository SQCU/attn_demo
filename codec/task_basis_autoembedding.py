"""The one production coefficient-affine policy without transformer trunks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch


PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES = (
    "encoder.coarsest_basis_row_embedding",
    "encoder.refined_basis_row_embedding",
    "decoder.coarsest_basis_row_unembedding",
    "decoder.refined_basis_row_unembedding",
)
PRODUCTION_AUTOEMBEDDING_PROJECTION_BACKEND = "torch_bf16"


class ProductionAutoembeddingBinding(NamedTuple):
    state_prefixes: tuple[str, ...]
    modules: torch.nn.ModuleList


def production_autoembedding_binding(
    model: torch.nn.Module,
    *,
    trainable: bool,
) -> ProductionAutoembeddingBinding:
    """Bind the four Torch-BF16 production affines by stable state prefix."""

    configured_backends = (
        model.config.basis_row_embedding.backend,
        model.config.basis_row_unembedding.backend,
    )
    required_backends = (
        PRODUCTION_AUTOEMBEDDING_PROJECTION_BACKEND,
        PRODUCTION_AUTOEMBEDDING_PROJECTION_BACKEND,
    )
    if configured_backends != required_backends:
        raise ValueError(
            "standalone autoembedding requires torch_bf16 coefficient "
            "embedding and unembedding because its compact execution is an "
            "affine composition; input-quantizing projection backends are "
            f"not affine: got {configured_backends!r}"
        )

    modules = torch.nn.ModuleList(
        (
            model.encoder.coarsest_basis_row_embedding,
            model.encoder.refined_basis_row_embedding,
            model.decoder.coarsest_basis_row_unembedding,
            model.decoder.refined_basis_row_unembedding,
        )
    )
    model.requires_grad_(False)
    modules.requires_grad_(trainable)
    return ProductionAutoembeddingBinding(
        PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES,
        modules,
    )


def production_autoembedding_state(
    binding: ProductionAutoembeddingBinding,
) -> dict[str, torch.Tensor]:
    """Retain only the four production affine-module states."""

    return {
        f"{prefix}.{name}": value.detach().cpu().clone()
        for prefix, module in zip(*binding, strict=True)
        for name, value in module.state_dict().items()
    }


def load_production_autoembedding_state_(
    binding: ProductionAutoembeddingBinding,
    state: Mapping[str, object],
) -> None:
    """Strictly load the four module-local states without touching a trunk."""

    retained_names = []
    module_states = []
    for prefix, module in zip(*binding, strict=True):
        prefix_with_separator = f"{prefix}."
        module_state = {
            name.removeprefix(prefix_with_separator): value
            for name, value in state.items()
            if name.startswith(prefix_with_separator)
        }
        module_states.append((module, module_state))
        retained_names.extend(
            f"{prefix}.{name}" for name in module.state_dict()
        )
    match frozenset(state) == frozenset(retained_names):
        case True:
            pass
        case False:
            raise ValueError(
                "production autoembedding checkpoint does not contain exactly "
                f"the four affine-module states: {tuple(state)!r} != "
                f"{tuple(retained_names)!r}"
            )
    for module, module_state in module_states:
        module.load_state_dict(module_state, strict=True)


__all__ = [
    "PRODUCTION_AUTOEMBEDDING_PROJECTION_BACKEND",
    "PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES",
    "ProductionAutoembeddingBinding",
    "load_production_autoembedding_state_",
    "production_autoembedding_binding",
    "production_autoembedding_state",
]
