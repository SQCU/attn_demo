"""Ordinary AdamW with FP32 master parameters for low-precision models."""

from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

import torch
from torch import nn
from de_fault_transformer.factorized_projection import (
    Scalar2Of4OptimizerParameter,
)
from de_fault_transformer.train.fused_master_adamw import (
    FusedMasterAdamWBankState,
    fused_fp32_master_adamw_bank_step_,
    fused_master_adamw_bank_statistics,
    make_fused_master_adamw_bank_state,
    publish_fused_fp32_master_adamw_bank_,
    warmup_fused_fp32_master_adamw_bank,
)


class StructuredAdamWStatistics(NamedTuple):
    total: torch.Tensor
    strips: torch.Tensor
    bases: torch.Tensor
    exact_support_fraction: torch.Tensor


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
        scalar_2of4_parameters: tuple[
            Scalar2Of4OptimizerParameter,
            ...,
        ],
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
        parameter_indices = {
            id(parameter): index
            for index, parameter in enumerate(self.model_parameters)
        }
        self.scalar_2of4_parameters = scalar_2of4_parameters
        self.structured_indices = tuple(
            parameter_indices[id(specification.parameter)]
            for specification in scalar_2of4_parameters
        )
        structured_index_set = frozenset(self.structured_indices)
        self.ordinary_indices = tuple(
            index
            for index in range(len(self.master_parameters))
            if index not in structured_index_set
        )
        self.ordinary_master_parameters = tuple(
            self.master_parameters[index] for index in self.ordinary_indices
        )
        self.ordinary_model_parameters = tuple(
            self.model_parameters[index] for index in self.ordinary_indices
        )
        self.structured_master_parameters = tuple(
            self.master_parameters[index] for index in self.structured_indices
        )
        self.structured_model_parameters = tuple(
            self.model_parameters[index] for index in self.structured_indices
        )
        self.optimizer = torch.optim.AdamW(
            self.ordinary_master_parameters,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            fused=fused,
        )
        self.structured_state: FusedMasterAdamWBankState | None = None
        self.structured_step = 0
        self.pending_structured_state: Mapping[str, object] | None = None

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.optimizer.param_groups

    @torch.no_grad()
    def step(
        self,
        gradients: Iterable[torch.Tensor | None] | None = None,
        *,
        found_inf: torch.Tensor | None = None,
    ) -> None:
        """Apply one optimizer attempt, optionally skipped wholly on device.

        ``found_inf`` is a scalar accelerator tensor using PyTorch's fused
        optimizer convention: zero applies the update and one skips parameter,
        moment, weight-decay, and step-counter mutation.  Keeping that decision
        on the accelerator avoids turning ordinary finite training steps into
        host/device synchronization points.
        """

        if found_inf is not None:
            if self.scalar_2of4_parameters:
                raise RuntimeError(
                    "device-side nonfinite skipping is not implemented for "
                    "structured optimizer parameters"
                )
            if found_inf.ndim != 0 or found_inf.device.type == "cpu":
                raise ValueError(
                    "found_inf must be a scalar accelerator tensor"
                )
            if any(not bool(group["fused"]) for group in self.param_groups):
                raise RuntimeError(
                    "device-side nonfinite skipping requires fused AdamW"
                )
            found_inf = found_inf.to(dtype=torch.float32)
        sources = (
            tuple(model.grad for model in self.model_parameters)
            if gradients is None
            else tuple(gradients)
        )
        ordinary_sources = tuple(
            sources[index] for index in self.ordinary_indices
        )
        for master, source in zip(
            self.ordinary_master_parameters,
            ordinary_sources,
        ):
            if source is None:
                master.grad = None
                continue
            gradient = master.grad
            if (
                gradient is None
                or gradient.shape != master.shape
                or gradient.stride() != master.stride()
            ):
                gradient = torch.empty_like(master)
                master.grad = gradient
            gradient.copy_(source)
        if found_inf is not None:
            self.optimizer.found_inf = found_inf
        try:
            self.optimizer.step()
        finally:
            if found_inf is not None:
                del self.optimizer.found_inf
        if self.scalar_2of4_parameters:
            structured_gradients = tuple(
                sources[index] for index in self.structured_indices
            )
            if self.structured_state is None:
                self._bind_structured_state(structured_gradients)
            self.structured_step += 1
            group = self.optimizer.param_groups[0]
            fused_fp32_master_adamw_bank_step_(
                self.structured_state,
                step=self.structured_step,
                learning_rate=float(group["lr"]),
                betas=tuple(float(value) for value in group["betas"]),
                epsilon=float(group["eps"]),
                weight_decay=float(group["weight_decay"]),
            )
        torch._foreach_copy_(
            self.ordinary_model_parameters,
            self.ordinary_master_parameters,
        )

    @torch.no_grad()
    def _bind_structured_state(
        self,
        gradients: tuple[torch.Tensor, ...],
    ) -> None:
        self.structured_state = make_fused_master_adamw_bank_state(
            self.structured_master_parameters,
            gradients,
            self.structured_model_parameters,
            tuple(
                specification.weight
                for specification in self.scalar_2of4_parameters
            ),
            tuple(
                specification.snap_to_support
                for specification in self.scalar_2of4_parameters
            ),
            collect_statistics=True,
        )
        if self.pending_structured_state is not None:
            for destination, saved in zip(
                self.structured_state.first_moments,
                self.pending_structured_state["first_moments"],
            ):
                destination.copy_(saved)
            for destination, saved in zip(
                self.structured_state.second_moments,
                self.pending_structured_state["second_moments"],
            ):
                destination.copy_(saved)
            self.structured_state.normalization_energies.copy_(
                self.pending_structured_state["normalization_energies"]
            )
            self.structured_step = int(
                self.pending_structured_state["step"]
            )
            self.pending_structured_state = None

    @torch.no_grad()
    def prepare_structured_execution_(
        self,
        gradients: tuple[torch.Tensor, ...],
    ) -> None:
        if not self.scalar_2of4_parameters:
            return
        self._bind_structured_state(tuple(
            gradients[index] for index in self.structured_indices
        ))
        group = self.optimizer.param_groups[0]
        warmup_fused_fp32_master_adamw_bank(
            self.structured_state,
            learning_rate=float(group["lr"]),
            betas=tuple(float(value) for value in group["betas"]),
            epsilon=float(group["eps"]),
            weight_decay=float(group["weight_decay"]),
        )
        publish_fused_fp32_master_adamw_bank_(self.structured_state)

    @torch.no_grad()
    def structured_statistics(self) -> StructuredAdamWStatistics | None:
        if self.structured_state is None:
            return None
        raw = fused_master_adamw_bank_statistics(self.structured_state)
        normalized = raw[:, 0] / raw[:, 1].clamp_min(
            torch.finfo(torch.float32).eps
        )
        coefficients = self.structured_state.regularization_weights
        weighted = normalized * coefficients
        strips = weighted.new_zeros(())
        bases = weighted.new_zeros(())
        for index, specification in enumerate(
            self.scalar_2of4_parameters
        ):
            if specification.component == "strips":
                strips = strips + weighted[index]
            else:
                bases = bases + weighted[index]
        return StructuredAdamWStatistics(
            total=weighted.sum(),
            strips=strips,
            bases=bases,
            exact_support_fraction=(
                raw[:, 2].sum()
                / sum(
                    parameter.numel() // 4
                    for parameter in self.structured_master_parameters
                )
            ),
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
        if self.structured_state is not None:
            publish_fused_fp32_master_adamw_bank_(self.structured_state)

    def state_dict(self) -> dict[str, object]:
        return {
            "format": "fp32_master_adamw_v2_scalar_2of4",
            "optimizer": self.optimizer.state_dict(),
            "master_parameters": tuple(
                parameter.detach().clone()
                for parameter in self.master_parameters
            ),
            "structured_state": (
                None
                if self.structured_state is None
                else {
                    "step": self.structured_step,
                    "first_moments": tuple(
                        value.detach().clone()
                        for value in self.structured_state.first_moments
                    ),
                    "second_moments": tuple(
                        value.detach().clone()
                        for value in self.structured_state.second_moments
                    ),
                    "normalization_energies": (
                        self.structured_state.normalization_energies
                        .detach()
                        .clone()
                    ),
                }
            ),
        }

    @torch.no_grad()
    def load_state_dict(self, state: Mapping[str, object]) -> None:
        state_format = str(state["format"])
        if (
            state_format == "fp32_master_adamw_v1"
            and self.scalar_2of4_parameters
        ):
            raise RuntimeError(
                "scalar 2:4 optimizer parameters require a v2 optimizer state"
            )
        self.optimizer.load_state_dict(state["optimizer"])
        for model, master, saved in zip(
            self.model_parameters,
            self.master_parameters,
            state["master_parameters"],
        ):
            master.copy_(saved)
            model.copy_(master)
        self.pending_structured_state = (
            None
            if state_format == "fp32_master_adamw_v1"
            else state["structured_state"]
        )


__all__ = ["FP32MasterAdamW", "StructuredAdamWStatistics"]
