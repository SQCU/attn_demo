"""Small accelerator-to-host metric transfers with one synchronization."""

from __future__ import annotations

from collections.abc import Mapping

import torch


def transfer_scalars(
    values: Mapping[str, torch.Tensor],
) -> dict[str, float]:
    """Transfer a named scalar set in one packed device-to-host operation.

    Calling ``float(cuda_tensor)`` repeatedly inserts a host synchronization
    for every metric expression. Packing detached scalar tensors first lets
    their kernels run together and exposes only one explicit transfer boundary.
    """
    if not values:
        return {}
    names = list(values)
    tensors = []
    device = None
    for name in names:
        value = values[name]
        if not isinstance(value, torch.Tensor) or value.numel() != 1:
            raise ValueError(f"{name} must be a scalar tensor")
        if device is None:
            device = value.device
        elif value.device != device:
            raise ValueError("all packed metrics must share one device")
        tensors.append(value.detach().float().reshape(()))
    numbers = torch.stack(tensors).cpu().tolist()
    return {
        name: float(number)
        for name, number in zip(names, numbers)
    }


def transfer_mean_records(
    records: list[Mapping[str, torch.Tensor]],
) -> dict[str, float]:
    """Reduce identical scalar records on-device, then transfer them once."""
    if not records:
        raise ValueError("at least one device metric record is required")
    names = list(records[0])
    if any(list(record) != names for record in records[1:]):
        raise ValueError("device metric records must have identical key order")
    return transfer_scalars(
        {
            name: torch.stack(
                [record[name].detach().float() for record in records]
            ).mean()
            for name in names
        }
    )
