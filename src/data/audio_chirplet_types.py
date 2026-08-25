"""Tensor products shared by exact audio chirplet analysis and synthesis."""

from collections.abc import Mapping
from typing import NamedTuple

import torch

from .basis_rows import PackedBasisRefinementGraph, PackedBasisRows


class AudioChirpletConfig(NamedTuple):
    """Model-owned definition of one complete complex chirplet frame."""

    window_lengths: tuple[int, ...]
    hop_lengths: tuple[int, ...]
    chirp_rates_hz_per_second: tuple[float, ...]
    window_law: str
    boundary_law: str
    coordinate_order: tuple[str, ...]

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, object],
    ) -> "AudioChirpletConfig":
        return cls(
            window_lengths=tuple(int(value) for value in values["window_lengths"]),
            hop_lengths=tuple(int(value) for value in values["hop_lengths"]),
            chirp_rates_hz_per_second=tuple(
                float(value) for value in values["chirp_rates_hz_per_second"]
            ),
            window_law=str(values["window_law"]),
            boundary_law=str(values["boundary_law"]),
            coordinate_order=tuple(str(value) for value in values["coordinate_order"]),
        )


class AudioChirpletPolicy(NamedTuple):
    """One non-scale rejection relation over the complete coefficient graph."""

    name: str
    critical_epsilon: float
    child_logit_tail_mass: float


class PackedAudioChirpletDocuments(NamedTuple):
    """A selected ragged coefficient relation and its realized graph."""

    rows: PackedBasisRows
    graph: PackedBasisRefinementGraph
    sample_counts: torch.Tensor
    channel_counts: torch.Tensor
    channel_capacity: int
    sample_rate: int
    window_lengths: tuple[int, ...]
    hop_lengths: tuple[int, ...]
    chirp_rates_hz_per_second: tuple[float, ...]
    morton_axis_bit_widths: torch.Tensor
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
    "AudioChirpletPolicy",
    "PackedAudioChirpletDocuments",
]
