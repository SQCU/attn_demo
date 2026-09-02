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


class ProductionAutoembeddingBinding(NamedTuple):
    state_prefixes: tuple[str, ...]
    modules: torch.nn.ModuleList


def production_autoembedding_binding(
    model: torch.nn.Module,
    *,
    trainable: bool,
) -> ProductionAutoembeddingBinding:
    """Bind exactly the four production affine modules by stable state prefix."""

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
    "PRODUCTION_AUTOEMBEDDING_STATE_PREFIXES",
    "ProductionAutoembeddingBinding",
    "load_production_autoembedding_state_",
    "production_autoembedding_binding",
    "production_autoembedding_state",
]
