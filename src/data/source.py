"""Dynamic import boundary for coefficient-producing data sources."""

from collections.abc import Callable, Iterable
from importlib import import_module
from functools import partial

import torch

from src.data.coefficients import CoefficientBatch
from src.data.image_serialization import ImageCoefficientSerialization

CoefficientProducer = Callable[[tuple[object, ...]], CoefficientBatch]


def open_source(
    reference: str,
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization | None = None,
) -> CoefficientProducer:
    """Bind content sampling, optionally under a model-owned serialization."""

    module_name, function_name = reference.rsplit(":", 1)
    module = import_module(module_name)
    prepare = getattr(module, function_name)
    state = module.open_source(
        **{
            "config": config,
            "device": device,
            **(
                {}
                if serialization is None
                else {"serialization": serialization}
            ),
        }
    )
    return partial(prepare, state)


def prepare_batch(
    source: CoefficientProducer,
    sample_keys: Iterable[object],
) -> CoefficientBatch:
    """Request one coefficient-native ragged batch from its owning source."""

    return source(tuple(sample_keys))
