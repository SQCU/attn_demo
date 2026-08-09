"""One native FP32-master AdamW update with compiled device epilogues."""

from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

import torch
from torch import nn
from de_fault_transformer.factorized_projection import (
    Scalar2Of4OptimizerParameter,
)
from de_fault_transformer.train.fused_optimizer_epilogue import (
    FusedOptimizerEpilogue,
    FusedOptimizerEpilogueState,
    fused_optimizer_epilogue_statistics,
    fused_optimizer_epilogue_step_,
    make_fused_optimizer_epilogue_state,
    publish_fused_optimizer_epilogue_state_,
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
        fused_epilogues: tuple[FusedOptimizerEpilogue, ...] = (),
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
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
            for index in range(len(self.model_parameters))
            if index not in structured_index_set
        )
        self.fused_epilogues = fused_epilogues
        self.hyperparameters = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        self.fused_state: FusedOptimizerEpilogueState | None = None
        self.pending_fused_state: Mapping[str, object] | None = None

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return [self.hyperparameters]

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

        sources = (
            tuple(model.grad for model in self.model_parameters)
            if gradients is None
            else tuple(gradients)
        )
        if self.fused_state is None:
            self._bind_fused_state(sources)
        group = self.hyperparameters
        fused_optimizer_epilogue_step_(
            self.fused_state,
            learning_rate=float(group["lr"]),
            betas=tuple(float(value) for value in group["betas"]),
            epsilon=float(group["eps"]),
            weight_decay=float(group["weight_decay"]),
            found_inf=found_inf,
        )

    @torch.no_grad()
    def _bind_fused_state(
        self,
        gradients: tuple[torch.Tensor, ...],
    ) -> None:
        regularization_weights = [0.0] * len(self.model_parameters)
        snap_flags = [False] * len(self.model_parameters)
        for index, specification in zip(
            self.structured_indices,
            self.scalar_2of4_parameters,
            strict=True,
        ):
            regularization_weights[index] = specification.weight
            snap_flags[index] = specification.snap_to_support
        self.fused_state = make_fused_optimizer_epilogue_state(
            self.master_parameters,
            gradients,
            self.model_parameters,
            tuple(regularization_weights),
            tuple(snap_flags),
            self.fused_epilogues,
        )
        # Construction objects carry module parameters and destination tensors
        # only long enough to publish the fixed device descriptor bank.  The
        # update hot path owns only tensor operands after this point.
        self.fused_epilogues = ()
        if self.pending_fused_state is not None:
            for destination, saved in zip(
                self.fused_state.first_moments,
                self.pending_fused_state["first_moments"],
            ):
                destination.copy_(saved)
            for destination, saved in zip(
                self.fused_state.second_moments,
                self.pending_fused_state["second_moments"],
            ):
                destination.copy_(saved)
            self.fused_state.normalization_energies.copy_(
                self.pending_fused_state["normalization_energies"]
            )
            self.fused_state.step.copy_(self.pending_fused_state["step"])
            self.pending_fused_state = None

    @torch.no_grad()
    def prepare_fused_execution_(
        self,
        gradients: tuple[torch.Tensor, ...],
    ) -> None:
        self._bind_fused_state(tuple(gradients))
        publish_fused_optimizer_epilogue_state_(self.fused_state)

    @torch.no_grad()
    def structured_statistics(self) -> StructuredAdamWStatistics | None:
        if self.fused_state is None or not self.scalar_2of4_parameters:
            return None
        raw = fused_optimizer_epilogue_statistics(self.fused_state)
        selected = raw[list(self.structured_indices)]
        normalized = selected[:, 0] / selected[:, 1].clamp_min(
            torch.finfo(torch.float32).eps
        )
        coefficients = self.fused_state.regularization_weights[
            list(self.structured_indices)
        ]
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
                selected[:, 2].sum()
                / sum(
                    parameter.numel() // 4
                    for parameter in (
                        self.master_parameters[index]
                        for index in self.structured_indices
                    )
                )
            ),
        )

    @torch.no_grad()
    def zero_grad(self, *, set_to_none: bool = True) -> None:
        for parameter in self.model_parameters:
            if set_to_none:
                parameter.grad = None
            elif parameter.grad is not None:
                parameter.grad.zero_()

    @torch.no_grad()
    def refresh_model_parameters_(self) -> None:
        """Publish externally updated FP32 masters to model storage."""

        if self.fused_state is None:
            torch._foreach_copy_(self.model_parameters, self.master_parameters)
        else:
            publish_fused_optimizer_epilogue_state_(self.fused_state)

    def state_dict(self) -> dict[str, object]:
        return {
            "format": "fp32_master_adamw_v3_fused_epilogue",
            "hyperparameters": dict(self.hyperparameters),
            "master_parameters": tuple(
                parameter.detach().clone()
                for parameter in self.master_parameters
            ),
            "fused_state": (
                None
                if self.fused_state is None
                else {
                    "step": self.fused_state.step.detach().clone(),
                    "first_moments": tuple(
                        value.detach().clone()
                        for value in self.fused_state.first_moments
                    ),
                    "second_moments": tuple(
                        value.detach().clone()
                        for value in self.fused_state.second_moments
                    ),
                    "normalization_energies": (
                        self.fused_state.normalization_energies
                        .detach()
                        .clone()
                    ),
                }
            ),
        }

    @torch.no_grad()
    def load_state_dict(self, state: Mapping[str, object]) -> None:
        state_format = str(state["format"])
        if state_format == "fp32_master_adamw_v3_fused_epilogue":
            self.hyperparameters.update(state["hyperparameters"])
        for model, master, saved in zip(
            self.model_parameters,
            self.master_parameters,
            state["master_parameters"],
        ):
            master.copy_(saved)
            model.copy_(master)
        if state_format == "fp32_master_adamw_v3_fused_epilogue":
            self.pending_fused_state = state["fused_state"]
        else:
            self.pending_fused_state = self._migrate_legacy_state(
                state,
                state_format=state_format,
            )

    def _migrate_legacy_state(
        self,
        state: Mapping[str, object],
        *,
        state_format: str,
    ) -> Mapping[str, object]:
        """Map v1/v2 Adam moments into the model-wide epilogue bank."""

        first_moments = tuple(
            torch.zeros_like(master) for master in self.master_parameters
        )
        second_moments = tuple(
            torch.zeros_like(master) for master in self.master_parameters
        )
        normalization_energies = torch.stack(tuple(
            torch.linalg.vector_norm(master.detach()).square().clamp_min(
                torch.finfo(torch.float32).eps
            )
            if index in self.structured_indices
            else master.new_ones(())
            for index, master in enumerate(self.master_parameters)
        ))
        optimizer_state = state["optimizer"]
        group = optimizer_state["param_groups"][0]
        for name in ("lr", "betas", "eps", "weight_decay"):
            if name in group:
                self.hyperparameters[name] = group[name]
        legacy_indices = (
            tuple(range(len(self.model_parameters)))
            if state_format == "fp32_master_adamw_v1"
            else self.ordinary_indices
        )
        saved_parameter_ids = tuple(group["params"])
        saved_states = optimizer_state["state"]
        step = torch.zeros(
            (), dtype=torch.int64, device=self.master_parameters[0].device
        )
        for index, saved_id in zip(
            legacy_indices,
            saved_parameter_ids,
            strict=True,
        ):
            saved = saved_states.get(saved_id)
            if saved is None:
                continue
            first_moments[index].copy_(saved["exp_avg"])
            second_moments[index].copy_(saved["exp_avg_sq"])
            step.copy_(saved["step"])
        if state_format == "fp32_master_adamw_v2_scalar_2of4":
            structured = state["structured_state"]
            if structured is not None:
                for index, saved_first, saved_second in zip(
                    self.structured_indices,
                    structured["first_moments"],
                    structured["second_moments"],
                    strict=True,
                ):
                    first_moments[index].copy_(saved_first)
                    second_moments[index].copy_(saved_second)
                normalization_energies[list(self.structured_indices)].copy_(
                    structured["normalization_energies"]
                )
                step.fill_(structured["step"])
        return {
            "step": step,
            "first_moments": first_moments,
            "second_moments": second_moments,
            "normalization_energies": normalization_energies,
        }


__all__ = ["FP32MasterAdamW", "StructuredAdamWStatistics"]
