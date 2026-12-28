"""Source and document products for the source-assigned audio chirplet frame."""

from collections.abc import Mapping
import math
from typing import NamedTuple

import torch

from codec.literal_numeric import literal_integer, literal_real

from .task_basis_types import exact_literal_str, namedtuple_from_exact_mapping


WINDOW_FAMILY_ADDRESS_COLUMN = 0

CHIRPLET_WINDOW_FAMILY_RECORD = 2
CHIRPLET_RATE_RECORD = 3
CHIRPLET_BOUNDARY_RECORD = 4
CHIRPLET_CAUSAL_EPOCH_BUFFER_RECORD = 5
SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD = 6
CHIRPLET_RATE_ASSIGNMENT_RECORD = 7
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
    def _list_of(raw: object, convert, label: str) -> tuple:
        if not isinstance(raw, list):
            raise TypeError(f"unsupported complete chirplet-frame configuration {values!r}")
        return tuple(convert(value, label) for value in raw)

    def _literal(expected: str):
        def _check(raw: object) -> str:
            if raw != expected:
                raise TypeError(f"unsupported complete chirplet-frame configuration {values!r}")
            return expected

        return _check

    return namedtuple_from_exact_mapping(
        AudioChirpletConfig,
        values,
        validators={
            "window_lengths": lambda raw: _list_of(raw, literal_integer, "audio window length"),
            "hop_lengths": lambda raw: _list_of(raw, literal_integer, "audio hop length"),
            "chirp_rates_hz_per_second": lambda raw: _list_of(raw, literal_real, "audio chirp rate"),
            "chirp_rate_assignment_law": _literal("sample_identity_phase_window_round_robin_v1"),
            "window_law": lambda raw: exact_literal_str(raw, "audio window law"),
            "boundary_law": lambda raw: exact_literal_str(raw, "audio boundary law"),
            "support_rms_law": _literal("document_coefficient_row_l2_rms_v1"),
        },
        scope="complete chirplet-frame configuration",
    )


__all__ = [
    "AudioChirpletConfig",
    "CHIRPLET_BOUNDARY_RECORD",
    "CHIRPLET_CAUSAL_EPOCH_BUFFER_RECORD",
    "CHIRPLET_RATE_ASSIGNMENT_RECORD",
    "CHIRPLET_RATE_RECORD",
    "CHIRPLET_WINDOW_FAMILY_RECORD",
    "SQRT_HANN_PERIODIC_WINDOW_IDENTIFIER",
    "SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD",
    "RECTANGULAR_WINDOW_IDENTIFIER",
    "WINDOW_FAMILY_ADDRESS_COLUMN",
    "audio_chirplet_assigned_rate_indices",
    "audio_chirplet_config_from_mapping",
    "audio_chirplet_demodulations",
    "audio_chirplet_window_values",
]
