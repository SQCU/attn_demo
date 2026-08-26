"""One source-selection boundary for every literal task-basis document."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from .audio_chirplet_autoencoding import (
    open_audio_chirplet_autoencoding_data_module,
)
from .haar_task_basis import open_haar_autoencoding_data_module
from .task_basis_types import TaskBasisSourceFunctionProduct


def open_task_basis_autoencoding_data_module(
    *,
    model_configuration: Mapping[str, object],
    data_configuration: Mapping[str, object],
    device: torch.device,
) -> TaskBasisSourceFunctionProduct:
    """Select the complete source functional before model execution."""

    return {
        "complete_complex_audio_chirplet_frame_v1": (
            open_audio_chirplet_autoencoding_data_module
        ),
        "orthonormal_haar_2d_v1": open_haar_autoencoding_data_module,
    }[str(model_configuration["task_basis"]["name"])](
        model_configuration=model_configuration,
        data_configuration=data_configuration,
        device=device,
    )


__all__ = [
    "open_task_basis_autoencoding_data_module",
]
