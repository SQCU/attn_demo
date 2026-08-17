"""Small accelerator-to-host metric transfers with one synchronization."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from src.terminal_host import terminal_host_values


def transfer_tensors(
    values: Mapping[str, torch.Tensor],
) -> dict[str, tuple[float, ...]]:
    """Transfer arbitrary named tensors through one flat host observation."""

    if not values:
        return {}
    names = list(values)
    flattened = []
    lengths = []
    device = None
    for name in names:
        value = values[name]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{name} must be a tensor")
        if device is None:
            device = value.device
        elif value.device != device:
            raise ValueError("all packed metrics must share one device")
        tensor = value.detach().float().reshape(-1)
        flattened.append(tensor)
        lengths.append(tensor.numel())
    numbers = terminal_host_values(torch.cat(flattened))
    result = {}
    start = 0
    for name, length in zip(names, lengths, strict=True):
        result[name] = tuple(float(value) for value in numbers[start:start + length])
        start += length
    return result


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
    for name, value in values.items():
        if not isinstance(value, torch.Tensor) or value.numel() != 1:
            raise ValueError(f"{name} must be a scalar tensor")
    transferred = transfer_tensors(values)
    return {
        name: numbers[0]
        for name, numbers in transferred.items()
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
