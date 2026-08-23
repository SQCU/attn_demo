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


def bounded_transition_worker_blocks(
    compiled_properties: tuple[int, int],
    row_capacity: int,
) -> int:
    """Bound resident blocks by both kernel occupancy and available work."""

    resident_blocks, resident_lanes = map(int, compiled_properties)
    lanes_per_block = resident_lanes // resident_blocks
    useful_blocks = (row_capacity + lanes_per_block - 1) // lanes_per_block
    return min(resident_blocks, max(useful_blocks, 1))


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
    "bounded_transition_worker_blocks",
]
