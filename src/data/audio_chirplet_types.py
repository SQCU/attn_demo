"""Source and document products for the source-assigned audio chirplet frame."""

from collections.abc import Mapping
import math
from typing import NamedTuple

import torch


WINDOW_FAMILY_ADDRESS_COLUMN = 0
WINDOW_ORDINAL_ADDRESS_COLUMN = 1
SIGNED_FREQUENCY_ADDRESS_COLUMN = 2
CHIRP_RATE_ADDRESS_COLUMN = 3

CHIRPLET_WINDOW_FAMILY_RECORD = 2
CHIRPLET_RATE_RECORD = 3
CHIRPLET_BOUNDARY_RECORD = 4
CHIRPLET_CAUSAL_EPOCH_BUFFER_RECORD = 5
SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD = 6
CHIRPLET_RATE_ASSIGNMENT_RECORD = 7
SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_ADDRESS_COLUMN_COUNT = 4
RECTANGULAR_WINDOW_IDENTIFIER = 1
SQRT_HANN_PERIODIC_WINDOW_IDENTIFIER = 2


def audio_chirplet_window_values(
    length: int,
    identifier: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Construct the exact window shared by analysis and dual synthesis."""

    match identifier:
        case 1:
            return torch.ones(length, dtype=torch.float32, device=device)
        case 2:
            return torch.hann_window(
                length,
                periodic=True,
                dtype=torch.float32,
                device=device,
            ).sqrt()
        case unsupported:
            raise TypeError(
                f"unsupported chirplet window identifier {unsupported!r}"
            )


def audio_chirplet_demodulations(
    length: int,
    chirp_rates_hz_per_second: torch.Tensor,
    sample_rate: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Construct the shared analysis/synthesis chirp demodulation table."""

    seconds = (
        torch.arange(length, dtype=torch.float32, device=device)
        - 0.5 * (length - 1)
    ) / sample_rate
    phase = (
        -2.0
        * math.pi
        * 0.5
        * chirp_rates_hz_per_second.to(torch.float32)[:, None]
        * seconds.square()[None, :]
    )
    return torch.polar(torch.ones_like(phase), phase)


def audio_chirplet_assigned_rate_indices(
    document_phases: torch.Tensor,
    window_documents: torch.Tensor,
    window_family: int,
    window_ordinals: torch.Tensor,
    rate_count: int,
) -> torch.Tensor:
    """Assign one allowed chirp-rate ordinal to every source window."""

    return torch.remainder(
        document_phases.index_select(0, window_documents)
        + window_family
        + window_ordinals,
        rate_count,
    )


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


class AudioChirpletAnalysisEvidence(NamedTuple):
    """Source-owned audio coordinates accompanying one complete analysis."""

    sample_counts: torch.Tensor
    channel_counts: torch.Tensor
    sample_rate: int
    window_lengths: tuple[int, ...]
    hop_lengths: tuple[int, ...]
    window_start_samples: tuple[int, ...]
    chirp_rates_hz_per_second: tuple[float, ...]
    window_law: str
    boundary_law: str
    root_epoch_samples: int
    common_time_quantum_samples: int
    sample_ids: torch.Tensor
    duration_indices: torch.Tensor
    media_indices: torch.Tensor
    media_start_samples: torch.Tensor
    artifact_ids: torch.Tensor


__all__ = [
    "AudioChirpletAnalysisEvidence",
    "AudioChirpletConfig",
    "CHIRPLET_BOUNDARY_RECORD",
    "CHIRPLET_CAUSAL_EPOCH_BUFFER_RECORD",
    "CHIRPLET_RATE_ASSIGNMENT_RECORD",
    "CHIRPLET_RATE_RECORD",
    "CHIRPLET_WINDOW_FAMILY_RECORD",
    "CHIRP_RATE_ADDRESS_COLUMN",
    "SIGNED_FREQUENCY_ADDRESS_COLUMN",
    "SQRT_HANN_PERIODIC_WINDOW_IDENTIFIER",
    "SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_ADDRESS_COLUMN_COUNT",
    "SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD",
    "RECTANGULAR_WINDOW_IDENTIFIER",
    "WINDOW_FAMILY_ADDRESS_COLUMN",
    "WINDOW_ORDINAL_ADDRESS_COLUMN",
    "audio_chirplet_assigned_rate_indices",
    "audio_chirplet_config_from_mapping",
    "audio_chirplet_demodulations",
    "audio_chirplet_window_values",
]
