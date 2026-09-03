"""Device placement for immutable tensor products."""

from __future__ import annotations

from typing import TypeVar, cast

import torch


_TensorProduct = TypeVar("_TensorProduct", bound=tuple)


def product_to(
    product: _TensorProduct,
    device: torch.device | str,
) -> _TensorProduct:
    """Move each distinct tensor in an immutable tuple product at most once."""

    target = torch.device(device)
    moved: dict[int, object] = {}

    def transfer(value: object) -> object:
        identity = id(value)
        if identity in moved:
            return moved[identity]
        match value:
            case torch.Tensor() as tensor:
                result = tensor.to(device=target)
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
