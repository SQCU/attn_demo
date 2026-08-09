"""Authoritative coefficient-native source constructor.

Configuration selects content; it never selects Python control flow.  Every
active modality publishes the same flat device tensor program through
``prepare_batch``.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from src.data.analytic_sparse_haar import PackedSparseHaarCoefficients
from src.data.image_serialization import ImageCoefficientSerialization

from .dragon_analytic_sparse_haar import (
    DragonAnalyticSparseHaarSource,
    open_source as open_dragon_source,
    prepare_batch as prepare_dragon_batch,
)


@dataclass(frozen=True, slots=True)
class AnalyticSparseMultiLODSource:
    modality: str
    state: DragonAnalyticSparseHaarSource


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
) -> AnalyticSparseMultiLODSource:
    values = config if isinstance(config, Mapping) else vars(config)
    modality = str(values["modality"])
    constructors = {"dragon_sdf": open_dragon_source}
    return AnalyticSparseMultiLODSource(
        modality=modality,
        state=constructors[modality](
            config=values,
            device=device,
            serialization=serialization,
        ),
    )


def prepare_batch(
    source: AnalyticSparseMultiLODSource,
    sample_ids: torch.Tensor,
    *,
    maximum_scale_count: int,
) -> PackedSparseHaarCoefficients:
    operations = {"dragon_sdf": prepare_dragon_batch}
    return operations[source.modality](
        source.state,
        sample_ids,
        maximum_scale_count=maximum_scale_count,
    )


__all__ = [
    "AnalyticSparseMultiLODSource",
    "open_source",
    "prepare_batch",
]
