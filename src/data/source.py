"""Dynamic import boundary for coefficient-producing data sources."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib import import_module
from functools import partial

import torch

from src.data.coefficients import CoefficientBatch
from src.data.image_serialization import ImageCoefficientSerialization

CoefficientProducer = Callable[[tuple[object, ...]], CoefficientBatch]


@dataclass(frozen=True, slots=True)
class CoefficientSampleKey:
    """One source identity plus an optional admitted hierarchy frontier.

    The key remains opaque to the shared loader. Procedural image sources use
    the frontier to exclude shapes whose natural coefficient hierarchy has not
    entered the online resolution curriculum. Sources without a scale-depth
    policy continue to interpret only ``int(key)``.
    """

    identity: object
    maximum_scale_count: int | None = None

    def __int__(self) -> int:
        return int(self.identity)


def sample_maximum_scale_count(sample_key: object) -> int | None:
    """Read the generic coefficient-hierarchy frontier from a source key."""

    return (
        sample_key.maximum_scale_count
        if isinstance(sample_key, CoefficientSampleKey)
        else None
    )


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
