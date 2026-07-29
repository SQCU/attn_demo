"""Morton rank for packed coefficient planes.

The permutation is part of the coefficient document type: prefixes traverse
the packed multiresolution plane coarse to fine.  It is not an image
serializer and has no sample-grid input or output.
"""

import torch

import mortcoder


_DEVICE_ORDERS: dict[
    tuple[int, int, str],
    tuple[torch.Tensor, torch.Tensor],
] = {}


def plane_order(
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Morton-rank-to-plane-index order and its inverse."""

    key = (int(height), int(width), str(device))
    values = _DEVICE_ORDERS.get(key)
    if values is None:
        order, inverse = mortcoder.grid_order((key[0], key[1]))
        values = (order.to(device), inverse.to(device))
        _DEVICE_ORDERS[key] = values
    return values
