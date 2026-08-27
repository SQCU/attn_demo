"""Tensor products for block-causal chirp-gauged audio coefficients."""

from collections.abc import Mapping
from typing import NamedTuple

import torch

from .basis_rows import (
    BasisRejectionPolicy,
    PackedBasisRefinementGraph,
    PackedBasisRows,
)


class AudioChirpletConfig(NamedTuple):
    """One critically sampled binary lifting basis for audio spans."""

    maximum_root_span_milliseconds: int
    refinement_depth: int
    gauge_bin_count: int
    boundary_law: str
    coordinate_order: tuple[str, ...]


def audio_chirplet_config_from_mapping(
    values: Mapping[str, object],
) -> AudioChirpletConfig:
    return AudioChirpletConfig(
        maximum_root_span_milliseconds=int(
            values["maximum_root_span_milliseconds"]
        ),
        refinement_depth=int(values["refinement_depth"]),
        gauge_bin_count=int(values["gauge_bin_count"]),
        boundary_law=str(values["boundary_law"]),
        coordinate_order=tuple(str(value) for value in values["coordinate_order"]),
    )


class PackedAudioChirpletDocuments(NamedTuple):
    """A selected lifting-basis relation and its complete source authority."""

    rows: PackedBasisRows
    complete_rows: PackedBasisRows
    intrinsic_graph: PackedBasisRefinementGraph
    realized_graph: PackedBasisRefinementGraph
    sample_counts: torch.Tensor
    channel_counts: torch.Tensor
    channel_capacity: int
    sample_rate: int
    root_span_samples: int
    span_counts: torch.Tensor
    refinement_depth: int
    gauge_bin_count: int
    complete_coefficient_counts: torch.Tensor
    complete_coefficient_energy: torch.Tensor
    retained_coefficient_energy: torch.Tensor
    coefficient_rms: torch.Tensor
    sample_ids: torch.Tensor
    duration_indices: torch.Tensor
    media_indices: torch.Tensor
    media_start_samples: torch.Tensor
    artifact_ids: torch.Tensor


__all__ = [
    "AudioChirpletConfig",
    "BasisRejectionPolicy",
    "PackedAudioChirpletDocuments",
    "audio_chirplet_config_from_mapping",
]
