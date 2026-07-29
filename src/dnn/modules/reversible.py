"""Exact algebraic reversible composition from additive couplings."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

import torch


class UpdateOutput(NamedTuple):
    """Canonical updater result when an updater owns auxiliary losses."""

    values: torch.Tensor
    auxiliary_losses: Mapping[str, torch.Tensor]


class ReversibleCouplingOutput(NamedTuple):
    """Values and namespaced scalar losses returned by a coupling stack."""

    values: torch.Tensor
    auxiliary_losses: dict[str, torch.Tensor]


class ReversibleModule(torch.nn.Module, ABC):
    """A module whose inverse uses the same parameter object as its forward."""

    @abstractmethod
    def inverse(self, values: torch.Tensor) -> torch.Tensor:
        """Apply the algebraic inverse using the current shared parameters."""


def _coerce_auxiliary_losses(auxiliary: Any) -> dict[str, torch.Tensor]:
    """Normalize explicit maps and conventional ``*_loss`` records.

    An updater can return ``UpdateOutput`` with an explicit scalar-loss map.
    For compatibility with modules whose ``forward_with_aux`` method returns
    a tensor plus a diagnostic NamedTuple, scalar fields ending in ``_loss``
    are collected and non-loss diagnostics are ignored.
    """

    if auxiliary is None:
        return {}
    if isinstance(auxiliary, torch.Tensor):
        raw_losses: Mapping[str, Any] = {"loss": auxiliary}
    elif isinstance(auxiliary, Mapping):
        raw_losses = auxiliary
    elif hasattr(auxiliary, "_asdict"):
        raw_losses = {
            name: value
            for name, value in auxiliary._asdict().items()
            if name.endswith("_loss")
        }
    else:
        raise TypeError(
            "updater auxiliary output must be a scalar tensor, mapping, "
            "or NamedTuple with *_loss fields"
        )

    losses: dict[str, torch.Tensor] = {}
    for name, value in raw_losses.items():
        if not isinstance(name, str) or not name:
            raise TypeError("auxiliary loss names must be non-empty strings")
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"auxiliary loss {name!r} must be a tensor")
        if value.numel() != 1:
            raise ValueError(f"auxiliary loss {name!r} must be scalar")
        losses[name] = value
    return losses


def _run_update(
    updater: torch.nn.Module,
    values: torch.Tensor,
    *,
    collect_auxiliary_losses: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if collect_auxiliary_losses:
        forward_with_aux = getattr(updater, "forward_with_aux", None)
        raw_output = (
            forward_with_aux(values)
            if callable(forward_with_aux)
            else updater(values)
        )
    else:
        raw_output = updater(values)

    if isinstance(raw_output, torch.Tensor):
        return raw_output, {}
    if isinstance(raw_output, UpdateOutput):
        return (
            raw_output.values,
            _coerce_auxiliary_losses(raw_output.auxiliary_losses),
        )
    if (
        isinstance(raw_output, tuple)
        and len(raw_output) == 2
        and isinstance(raw_output[0], torch.Tensor)
    ):
        return raw_output[0], _coerce_auxiliary_losses(raw_output[1])
    raise TypeError(
        "an additive updater must return a tensor, UpdateOutput, or "
        "(tensor, auxiliary) pair"
    )


class AdditiveCouplingBlock(ReversibleModule):
    """Two-step additive coupling over equal vector partitions.

    For ``x = (a, b)`` the block computes

    ``b' = b + update_right(a)``
    ``a' = a + update_left(b')``

    Inversion subtracts the same updates in reverse order. The decoder is
    therefore the exact algebraic inverse of the encoder at initialization
    and throughout training; it is not a separately learned approximation.
    """

    def __init__(
        self,
        update_right: torch.nn.Module,
        update_left: torch.nn.Module,
        *,
        split_dim: int = -1,
    ) -> None:
        super().__init__()
        if not isinstance(update_right, torch.nn.Module):
            raise TypeError("update_right must be a torch module")
        if not isinstance(update_left, torch.nn.Module):
            raise TypeError("update_left must be a torch module")
        self.update_right = update_right
        self.update_left = update_left
        self.split_dim = int(split_dim)

    def _split(
        self,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if values.ndim == 0:
            raise ValueError("additive coupling requires a vector dimension")
        dimension = self.split_dim % values.ndim
        width = values.shape[dimension]
        if width <= 0 or width % 2:
            raise ValueError(
                "additive coupling requires a positive even split dimension"
            )
        first, second = torch.split(values, width // 2, dim=dimension)
        return first, second

    def _join(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat((first, second), dim=self.split_dim)

    @staticmethod
    def _checked_update(
        update: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if update.shape != reference.shape:
            raise ValueError(
                "additive coupling updates must preserve partition shape"
            )
        if update.dtype != reference.dtype:
            raise TypeError(
                "additive coupling updates must preserve partition dtype"
            )
        if update.device != reference.device:
            raise ValueError(
                "additive coupling updates must preserve partition device"
            )
        return update

    @staticmethod
    def _prefix_losses(
        prefix: str,
        losses: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return {
            f"{prefix}.{name}": value
            for name, value in losses.items()
        }

    def _forward(
        self,
        values: torch.Tensor,
        *,
        collect_auxiliary_losses: bool,
    ) -> ReversibleCouplingOutput:
        first, second = self._split(values)
        right_update, right_losses = _run_update(
            self.update_right,
            first,
            collect_auxiliary_losses=collect_auxiliary_losses,
        )
        second_updated = second + self._checked_update(
            right_update,
            second,
        )
        left_update, left_losses = _run_update(
            self.update_left,
            second_updated,
            collect_auxiliary_losses=collect_auxiliary_losses,
        )
        first_updated = first + self._checked_update(
            left_update,
            first,
        )
        losses = self._prefix_losses("right", right_losses)
        losses.update(self._prefix_losses("left", left_losses))
        return ReversibleCouplingOutput(
            self._join(first_updated, second_updated),
            losses,
        )

    def _inverse(
        self,
        values: torch.Tensor,
        *,
        collect_auxiliary_losses: bool,
    ) -> ReversibleCouplingOutput:
        first_updated, second_updated = self._split(values)
        left_update, left_losses = _run_update(
            self.update_left,
            second_updated,
            collect_auxiliary_losses=collect_auxiliary_losses,
        )
        first = first_updated - self._checked_update(
            left_update,
            first_updated,
        )
        right_update, right_losses = _run_update(
            self.update_right,
            first,
            collect_auxiliary_losses=collect_auxiliary_losses,
        )
        second = second_updated - self._checked_update(
            right_update,
            second_updated,
        )
        losses = self._prefix_losses("left", left_losses)
        losses.update(self._prefix_losses("right", right_losses))
        return ReversibleCouplingOutput(self._join(first, second), losses)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self._forward(
            values,
            collect_auxiliary_losses=False,
        ).values

    def forward_with_aux(
        self,
        values: torch.Tensor,
    ) -> ReversibleCouplingOutput:
        return self._forward(values, collect_auxiliary_losses=True)

    def inverse(self, values: torch.Tensor) -> torch.Tensor:
        return self._inverse(
            values,
            collect_auxiliary_losses=False,
        ).values

    def inverse_with_aux(
        self,
        values: torch.Tensor,
    ) -> ReversibleCouplingOutput:
        return self._inverse(values, collect_auxiliary_losses=True)


class ReversibleCouplingStack(ReversibleModule):
    """Build a reversible stack from two preconstructed updaters per block."""

    def __init__(
        self,
        update_pairs: Iterable[tuple[torch.nn.Module, torch.nn.Module]],
        *,
        split_dim: int = -1,
    ) -> None:
        super().__init__()
        blocks: list[AdditiveCouplingBlock] = []
        for index, pair in enumerate(update_pairs):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError(
                    f"update pair {index} must be a two-module tuple"
                )
            update_right, update_left = pair
            blocks.append(
                AdditiveCouplingBlock(
                    update_right,
                    update_left,
                    split_dim=split_dim,
                )
            )
        self.blocks = torch.nn.ModuleList(blocks)

    @staticmethod
    def _prefix_losses(
        block_index: int,
        losses: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return {
            f"block_{block_index}.{name}": value
            for name, value in losses.items()
        }

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            values = block(values)
        return values

    def forward_with_aux(
        self,
        values: torch.Tensor,
    ) -> ReversibleCouplingOutput:
        losses: dict[str, torch.Tensor] = {}
        for index, block in enumerate(self.blocks):
            output = block.forward_with_aux(values)
            values = output.values
            losses.update(
                self._prefix_losses(index, output.auxiliary_losses)
            )
        return ReversibleCouplingOutput(values, losses)

    def inverse(self, values: torch.Tensor) -> torch.Tensor:
        for block in reversed(self.blocks):
            values = block.inverse(values)
        return values

    def inverse_with_aux(
        self,
        values: torch.Tensor,
    ) -> ReversibleCouplingOutput:
        losses: dict[str, torch.Tensor] = {}
        for index in range(len(self.blocks) - 1, -1, -1):
            output = self.blocks[index].inverse_with_aux(values)
            values = output.values
            losses.update(
                self._prefix_losses(index, output.auxiliary_losses)
            )
        return ReversibleCouplingOutput(values, losses)
