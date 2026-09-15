"""Device placement for immutable tensor products."""

from __future__ import annotations

from typing import TypeVar, cast

import torch


_TensorProduct = TypeVar("_TensorProduct", bound=tuple)


def product_to(
    product: _TensorProduct,
    device: torch.device | str,
) -> _TensorProduct:
    """Move a tensor product in coalesced device/dtype buffers.

    Source plans contain many small geometry tensors. Moving each separately
    serializes a transfer and synchronization for every leaf. Pack their
    payloads once per source device and dtype, transfer once, then retain views
    in the original immutable product structure. Repeated tensor identities
    continue to reference the same result.
    """

    target = torch.device(device)
    moved: dict[int, object] = {}
    visited: set[int] = set()
    transfers: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}

    def collect(value: object) -> None:
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        match value:
            case torch.Tensor() as tensor:
                if tensor.device == target:
                    moved[identity] = tensor
                else:
                    transfers.setdefault((tensor.device, tensor.dtype), []).append(tensor)
            case tuple() as values:
                for item in values:
                    collect(item)

    collect(product)
    for tensors in transfers.values():
        packed = torch.cat(tuple(tensor.reshape(-1) for tensor in tensors)).to(device=target)
        offset = 0
        for tensor in tensors:
            size = tensor.numel()
            moved[id(tensor)] = packed.narrow(0, offset, size).reshape(tensor.shape)
            offset += size

    def transfer(value: object) -> object:
        identity = id(value)
        if identity in moved:
            return moved[identity]
        match value:
            case tuple() as named if hasattr(named, "_fields"):
                result = type(named)(*(transfer(item) for item in named))
            case tuple() as values:
                result = tuple(transfer(item) for item in values)
            case _:
                return value
        moved[identity] = result
        return result

    return cast(_TensorProduct, transfer(product))


__all__ = ["product_to"]
