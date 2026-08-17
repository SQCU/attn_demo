"""The synchronous host-materialization boundary for external consumers.

Accelerator programs retain tensors on device and publish recurring telemetry
through DFT arrivals.  These functions exist only for terminal file, library,
and process ABIs that require ordinary host storage.  Keeping that effect here
prevents every artifact writer from spelling its own synchronizing transfer.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def terminal_host_tensor(
    value: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Materialize one detached tensor in ordinary host storage."""

    return value.detach().to(device="cpu", dtype=dtype, non_blocking=False)


def terminal_host_array(
    value: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
) -> np.ndarray:
    """Materialize one detached tensor for a terminal NumPy-only ABI."""

    return terminal_host_tensor(value, dtype=dtype).numpy()


def terminal_host_values(value: torch.Tensor) -> Any:
    """Materialize tensor coordinates as ordinary Python values."""

    return terminal_host_tensor(value).tolist()


def terminal_host_scalar(value: torch.Tensor) -> int | float | bool:
    """Materialize one scalar tensor for outer control or serialization."""

    return terminal_host_tensor(value).item()


__all__ = [
    "terminal_host_array",
    "terminal_host_scalar",
    "terminal_host_tensor",
    "terminal_host_values",
]
