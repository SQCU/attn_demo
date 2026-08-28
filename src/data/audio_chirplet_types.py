"""Source and document products for the source-assigned audio chirplet frame."""

from collections.abc import Mapping
from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from .basis_rows import (
    BasisRejectionPolicy,
    PackedBasisRefinementGraph,
    PackedBasisRows,
)


WINDOW_FAMILY_ADDRESS_COLUMN = 0
WINDOW_ORDINAL_ADDRESS_COLUMN = 1
SIGNED_FREQUENCY_ADDRESS_COLUMN = 2
CHIRP_RATE_ADDRESS_COLUMN = 3


class AudioChirpletConfig(NamedTuple):
    """One selected source-assigned multi-window chirplet frame."""

    window_lengths: tuple[int, ...]
    hop_lengths: tuple[int, ...]
    chirp_rates_hz_per_second: tuple[float, ...]
    chirp_rate_assignment_law: str
    window_law: str
    boundary_law: str
    support_rms_law: str


def audio_chirplet_config_from_mapping(
    values: Mapping[str, object],
) -> AudioChirpletConfig:
    match values:
        case {
            "window_lengths": list() as window_lengths,
            "hop_lengths": list() as hop_lengths,
            "chirp_rates_hz_per_second": list() as chirp_rates,
            "chirp_rate_assignment_law": (
                "sample_identity_phase_window_round_robin_v1" as
                chirp_rate_assignment_law
            ),
            "window_law": str() as window_law,
            "boundary_law": str() as boundary_law,
            "support_rms_law": (
                "document_coefficient_row_l2_rms_v1" as support_rms_law
            ),
            **remaining,
        }:
            match tuple(remaining):
                case ():
                    return AudioChirpletConfig(
                        window_lengths=tuple(
                            int(value) for value in window_lengths
                        ),
                        hop_lengths=tuple(int(value) for value in hop_lengths),
                        chirp_rates_hz_per_second=tuple(
                            float(value) for value in chirp_rates
                        ),
                        chirp_rate_assignment_law=chirp_rate_assignment_law,
                        window_law=window_law,
                        boundary_law=boundary_law,
                        support_rms_law=support_rms_law,
                    )
                case unsupported:
                    raise TypeError(
                        "unsupported complete chirplet-frame operands "
                        f"{unsupported!r}"
                    )
        case unsupported:
            raise TypeError(
                f"unsupported complete chirplet-frame configuration "
                f"{unsupported!r}"
            )


class PackedAudioChirpletDocuments(NamedTuple):
    """A complete or policy-selected audio chirplet coefficient relation."""

    rows: PackedBasisRows
    complete_rows: PackedBasisRows
    geometry: PackedIntegerDescriptorRows
    intrinsic_graph: PackedBasisRefinementGraph
    realized_graph: PackedBasisRefinementGraph
    address_column_counts: torch.Tensor
    sample_counts: torch.Tensor
    channel_counts: torch.Tensor
    channel_capacity: int
    sample_rate: int
    window_lengths: tuple[int, ...]
    hop_lengths: tuple[int, ...]
    window_start_samples: tuple[int, ...]
    chirp_rates_hz_per_second: tuple[float, ...]
    window_law: str
    boundary_law: str
    root_epoch_samples: int
    common_time_quantum_samples: int
    complete_coefficient_counts: torch.Tensor
    complete_coefficient_energy: torch.Tensor
    retained_coefficient_energy: torch.Tensor
    support_rms: torch.Tensor
    sample_ids: torch.Tensor
    duration_indices: torch.Tensor
    media_indices: torch.Tensor
    media_start_samples: torch.Tensor
    artifact_ids: torch.Tensor


__all__ = [
    "AudioChirpletConfig",
    "BasisRejectionPolicy",
    "CHIRP_RATE_ADDRESS_COLUMN",
    "PackedAudioChirpletDocuments",
    "SIGNED_FREQUENCY_ADDRESS_COLUMN",
    "WINDOW_FAMILY_ADDRESS_COLUMN",
    "WINDOW_ORDINAL_ADDRESS_COLUMN",
    "audio_chirplet_config_from_mapping",
]
