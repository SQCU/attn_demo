"""Caller-owned storage for compiled device transition programs."""

from __future__ import annotations

from typing import NamedTuple

import torch


class DeviceTransitionWorkspace(NamedTuple):
    queue_rows: torch.Tensor
    queue_sequence: torch.Tensor
    queue_head: torch.Tensor
    queue_tail: torch.Tensor
    outstanding_count: torch.Tensor
    complete: torch.Tensor


def allocate_device_transition_workspace(
    reference: torch.Tensor,
) -> DeviceTransitionWorkspace:
    """Allocate one counted MPMC relation at ``reference`` capacity."""

    return DeviceTransitionWorkspace(
        queue_rows=torch.empty_like(reference, dtype=torch.int64),
        queue_sequence=torch.empty_like(reference, dtype=torch.int64),
        queue_head=torch.empty((), dtype=torch.int64, device=reference.device),
        queue_tail=torch.empty((), dtype=torch.int64, device=reference.device),
        outstanding_count=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        complete=torch.empty((), dtype=torch.uint8, device=reference.device),
    )


__all__ = [
    "DeviceTransitionWorkspace",
    "allocate_device_transition_workspace",
]
