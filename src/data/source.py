"""Dynamic import boundary for coefficient-producing data sources."""

from dataclasses import dataclass
from importlib import import_module
from functools import partial

import torch


@dataclass(frozen=True)
class CoefficientRequest:
    batch: int
    height: int
    width: int
    channels: int
    levels: int
    cells_per_brick: int
    seed: int
    phases: int
    device: torch.device


def open_source(
    reference: str,
    *,
    device: torch.device,
    seed: int,
    pool_size: int,
):
    """Import ``module:function`` and bind its module-owned source state."""

    module_name, function_name = reference.rsplit(":", 1)
    module = import_module(module_name)
    prepare = getattr(module, function_name)
    state = module.open_source(
        device=device,
        seed=seed,
        pool_size=pool_size,
    )
    return partial(prepare, state)
