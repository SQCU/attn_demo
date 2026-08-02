"""Ordinary AdamW with FP32 master parameters for low-precision models."""

from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import nn


class FP32MasterAdamW:
    """Run AdamW in FP32 and cast accumulated master motion to the model.

    Forward and backward retain the model's configured accelerator dtype.  The
    optimizer owns FP32 mirrors, FP32 first moments, and FP32 second moments.
    Sub-ULP updates therefore accumulate in the master parameters instead of
    being discarded independently at every BF16 optimizer step.
    """

    def __init__(
        self,
        parameters: Iterable[nn.Parameter],
        *,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
        fused: bool,
    ) -> None:
        self.model_parameters = tuple(
            parameter for parameter in parameters if parameter.requires_grad
        )
        self.master_parameters = tuple(
            nn.Parameter(
                parameter.detach().float().clone(),
                requires_grad=True,
            )
            for parameter in self.model_parameters
        )
        self.gradient_buffers = tuple(
            torch.empty_like(parameter)
            for parameter in self.master_parameters
        )
        self.optimizer = torch.optim.AdamW(
            self.master_parameters,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            fused=fused,
        )

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.optimizer.param_groups

    @torch.no_grad()
    def step(
        self,
        gradients: Iterable[torch.Tensor | None] | None = None,
    ) -> None:
        sources = (
            tuple(model.grad for model in self.model_parameters)
            if gradients is None
            else tuple(gradients)
        )
        live = tuple(
            (master, gradient, source)
            for master, gradient, source in zip(
                self.master_parameters,
                self.gradient_buffers,
                sources,
            )
            if source is not None
        )
        if live:
            torch._foreach_copy_(
                tuple(gradient for _, gradient, _ in live),
                tuple(source for _, _, source in live),
            )
        for master, gradient, source in zip(
            self.master_parameters,
            self.gradient_buffers,
            sources,
        ):
            if source is None:
                master.grad = None
            else:
                master.grad = gradient
        self.optimizer.step()
        torch._foreach_copy_(
            self.model_parameters,
            self.master_parameters,
        )

    @torch.no_grad()
    def zero_grad(self, *, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for parameter in self.model_parameters:
            if set_to_none:
                parameter.grad = None
            elif parameter.grad is not None:
                parameter.grad.zero_()

    @torch.no_grad()
    def refresh_model_parameters_(self) -> None:
        """Publish externally updated FP32 masters to model storage."""

        torch._foreach_copy_(
            self.model_parameters,
            self.master_parameters,
        )

    def state_dict(self) -> dict[str, object]:
        return {
            "format": "fp32_master_adamw_v1",
            "optimizer": self.optimizer.state_dict(),
            "master_parameters": tuple(
                parameter.detach().clone()
                for parameter in self.master_parameters
            ),
        }

    @torch.no_grad()
    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        for model, master, saved in zip(
            self.model_parameters,
            self.master_parameters,
            state["master_parameters"],
        ):
            master.copy_(saved)
            model.copy_(master)


__all__ = ["FP32MasterAdamW"]
