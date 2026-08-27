"""Pure-data cases selecting one task-basis source at configuration time."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypeAlias

from .audio_chirplet_types import (
    AudioChirpletConfig,
    audio_chirplet_config_from_mapping,
)
from .haar_task_basis import (
    HaarTaskBasisConfig,
    haar_task_basis_config_from_mapping,
)


TaskBasisSourceCase: TypeAlias = AudioChirpletConfig | HaarTaskBasisConfig


def task_basis_source_case_from_mapping(
    values: Mapping[str, object],
) -> TaskBasisSourceCase:
    """Construct the declared source case without retaining a behavior bundle."""

    match values:
        case {
            "name": "complete_complex_audio_chirplet_frame_v1",
            "audio_chirplet": Mapping() as configuration,
        }:
            return audio_chirplet_config_from_mapping(configuration)
        case {
            "name": "orthonormal_haar_2d_v1",
            "image_haar": Mapping() as configuration,
        }:
            return haar_task_basis_config_from_mapping(configuration)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


__all__ = [
    "TaskBasisSourceCase",
    "task_basis_source_case_from_mapping",
]
