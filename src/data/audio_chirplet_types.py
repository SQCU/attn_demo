"""Tensor products shared by audio chirplet analysis, policy, and synthesis."""

from collections.abc import Mapping
from typing import NamedTuple

import torch

from .basis_rows import PackedBasisProgramRows, PackedBasisRows
from .model_tensor_packets import BasisDecoderTensorPacket


AUDIO_CHIRPLET_BLOCK_PROGRAM_TAG = 5200
AUDIO_CHIRPLET_DOCUMENT_HEADER_TAG = 5100
AUDIO_CHIRPLET_ROUTE_PROGRAM_TAG = 5300


class AudioChirpletConfig(NamedTuple):
    block_size: int
    chirp_rates_cycles_per_block: tuple[float, ...]
    analysis_concentration_rows: int
    reference_energy_fraction: float
    reference_maximum_rows_per_block: int
    boundary_law: str

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, object],
    ) -> "AudioChirpletConfig":
        return cls(
            block_size=int(values["block_size"]),
            chirp_rates_cycles_per_block=tuple(
                float(value) for value in values["chirp_rates_cycles_per_block"]
            ),
            analysis_concentration_rows=int(values["analysis_concentration_rows"]),
            reference_energy_fraction=float(values["reference_energy_fraction"]),
            reference_maximum_rows_per_block=int(
                values["reference_maximum_rows_per_block"]
            ),
            boundary_law=str(values["boundary_law"]),
        )


class PackedAudioChirpletDocuments(NamedTuple):
    rows: PackedBasisRows
    program_rows: PackedBasisProgramRows
    sample_counts: torch.Tensor
    channel_counts: torch.Tensor
    channel_capacity: int
    sample_rate: int
    block_size: int
    frequency_count: int
    chirp_rates_cycles_per_block: tuple[float, ...]
    sample_ids: torch.Tensor
    duration_indices: torch.Tensor
    media_indices: torch.Tensor
    media_start_samples: torch.Tensor
    artifact_ids: torch.Tensor


class AudioChirpletPolicy(NamedTuple):
    name: str
    rows_per_second: int


class DecodedAudioChirpletProgram(NamedTuple):
    headers: torch.Tensor
    block_values: torch.Tensor
    block_offsets: torch.Tensor
    decoder: BasisDecoderTensorPacket


__all__ = [
    "AUDIO_CHIRPLET_BLOCK_PROGRAM_TAG",
    "AUDIO_CHIRPLET_DOCUMENT_HEADER_TAG",
    "AUDIO_CHIRPLET_ROUTE_PROGRAM_TAG",
    "AudioChirpletConfig",
    "AudioChirpletPolicy",
    "DecodedAudioChirpletProgram",
    "PackedAudioChirpletDocuments",
]
