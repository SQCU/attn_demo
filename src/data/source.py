"""Dynamic import boundary for coefficient-producing data sources."""

from collections.abc import Callable, Iterable
from importlib import import_module
from functools import partial

import torch

from src.data.coefficients import CoefficientBatch

CoefficientProducer = Callable[[tuple[object, ...]], CoefficientBatch]


def open_source(
    reference: str,
    *,
    config: object,
    device: torch.device,
) -> CoefficientProducer:
    """Bind one source while treating all of its configuration as opaque."""

    module_name, function_name = reference.rsplit(":", 1)
    module = import_module(module_name)
    prepare = getattr(module, function_name)
    state = module.open_source(
        config=config,
        device=device,
    )
    return partial(prepare, state)


def prepare_batch(
    source: CoefficientProducer,
    sample_keys: Iterable[object],
) -> CoefficientBatch:
    """Request one coefficient-native ragged batch from its owning source."""

    return source(tuple(sample_keys))
