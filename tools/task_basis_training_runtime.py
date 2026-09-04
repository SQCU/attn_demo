"""Shared transaction mechanics for task-basis training policies."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import json
from pathlib import Path
from typing import NamedTuple, TextIO

import torch

from src.artifact_publication import flush_file_durable
from src.data.header import (
    TaskBasisMicrobatchSelection,
    uniform_task_basis_microbatch_selections,
)


class TrainingBatchGeometry(NamedTuple):
    microbatch_size: int
    batch_size: int
    physical_row_capacity: int


class TaskBasisTrainingBatch(NamedTuple):
    physical_microbatches: tuple[tuple[TaskBasisMicrobatchSelection, ...], ...]
    document_counts_by_source: Mapping[str, int]


class _GradientBucket(NamedTuple):
    parameters: tuple[torch.nn.Parameter, ...]
    accumulation: torch.Tensor
    views: tuple[torch.Tensor, ...]


class _FP32GradientAccumulator:
    """Accumulate each live leaf directly into its persistent FP32 bucket."""

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        *,
        bucket_bytes: int,
    ) -> None:
        self.parameters = tuple(
            parameter
            for parameter in parameters
            if parameter.requires_grad
        )
        maximum_coordinates = bucket_bytes // torch.empty(
            (),
            dtype=torch.float32,
        ).element_size()
        groups = []
        for dtype in dict.fromkeys(
            parameter.dtype for parameter in self.parameters
        ):
            current = []
            coordinate_count = 0
            for parameter in reversed(self.parameters):
                if parameter.dtype != dtype:
                    continue
                if current and (
                    coordinate_count + parameter.numel()
                    > maximum_coordinates
                ):
                    groups.append(tuple(current))
                    current = []
                    coordinate_count = 0
                current.append(parameter)
                coordinate_count += parameter.numel()
            if current:
                groups.append(tuple(current))
        self.buckets = tuple(self._bucket(group) for group in groups)
        views_by_parameter = {
            id(parameter): view
            for bucket in self.buckets
            for parameter, view in zip(
                bucket.parameters,
                bucket.views,
                strict=True,
            )
        }
        self._gradients = tuple(
            views_by_parameter[id(parameter)]
            for parameter in self.parameters
        )
        bucket_hooks = tuple(
            torch.autograd.graph.register_multi_grad_hook(
                bucket.parameters,
                self._bucket_hook(bucket.views),
                mode="all",
            )
            for bucket in self.buckets
        )
        clear_hooks = tuple(
            parameter.register_post_accumulate_grad_hook(self._clear_hook)
            for parameter in self.parameters
        )
        self.hook_handles = bucket_hooks + clear_hooks

    @staticmethod
    def _bucket(
        parameters: tuple[torch.nn.Parameter, ...],
    ) -> _GradientBucket:
        accumulation = torch.zeros(
            sum(parameter.numel() for parameter in parameters),
            dtype=torch.float32,
            device=parameters[0].device,
        )
        offset = 0
        views = []
        for parameter in parameters:
            extent = parameter.numel()
            views.append(
                accumulation.narrow(0, offset, extent).view(parameter.shape)
            )
            offset += extent
        return _GradientBucket(parameters, accumulation, tuple(views))

    @staticmethod
    def _bucket_hook(destinations: tuple[torch.Tensor, ...]):
        @torch.no_grad()
        def accumulate(
            gradients: Sequence[torch.Tensor | None],
        ) -> None:
            live = tuple(
                (destination, gradient)
                for destination, gradient in zip(
                    destinations,
                    gradients,
                    strict=True,
                )
                if gradient is not None
            )
            if live:
                torch._foreach_add_(
                    tuple(destination for destination, _ in live),
                    tuple(gradient for _, gradient in live),
                )

        return accumulate

    @staticmethod
    @torch.no_grad()
    def _clear_hook(parameter: torch.Tensor) -> None:
        parameter.grad = None

    def begin_microbatch(self, *, final: bool) -> None:
        """Retain the shared caller boundary; rank-local hooks need no phase."""

    def accumulate(self) -> None:
        """Gradients have already retired through their leaf hooks."""

    def finish(self) -> None:
        """Rank-local bucket accumulation has no deferred reduction."""

    def gradients(self) -> tuple[torch.Tensor, ...]:
        return self._gradients

    @torch.no_grad()
    def zero(self) -> None:
        torch._foreach_zero_(tuple(
            bucket.accumulation for bucket in self.buckets
        ))

    def norm_and_finiteness(self) -> tuple[torch.Tensor, torch.Tensor]:
        bucket_norms = torch.stack(torch._foreach_norm(tuple(
            bucket.accumulation for bucket in self.buckets
        )))
        gradient_norm = bucket_norms.square().sum().sqrt()
        return gradient_norm, torch.isfinite(gradient_norm)


class _FP32MasterAdamW:
    """Architecture-neutral FP32 AdamW state for model-dtype parameters."""

    def __init__(
        self,
        model: torch.nn.Module,
        gradients: Iterable[torch.Tensor],
        *,
        parameter_groups: Iterable[dict[str, object]] | None,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
    ) -> None:
        self.model_parameters = tuple(
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        self.gradients = tuple(gradients)
        self.master_parameters = tuple(
            torch.nn.Parameter(
                parameter.detach().to(torch.float32).clone(),
                requires_grad=False,
            )
            for parameter in self.model_parameters
        )
        if len(self.gradients) != len(self.master_parameters):
            raise ValueError(
                "optimizer gradients must correspond to every trainable "
                "parameter"
            )
        parameter_positions = {
            id(parameter): position
            for position, parameter in enumerate(self.model_parameters)
        }
        match parameter_groups:
            case None:
                optimizer_parameters = self.master_parameters
            case groups:
                optimizer_parameters = tuple(
                    {
                        **group,
                        "params": tuple(
                            self.master_parameters[
                                parameter_positions[id(parameter)]
                            ]
                            for parameter in group["params"]
                        ),
                    }
                    for group in groups
                )
        self.optimizer = torch.optim.AdamW(
            optimizer_parameters,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            fused=True,
        )
        for master, gradient in zip(
            self.master_parameters,
            self.gradients,
            strict=True,
        ):
            master.grad = gradient

    @torch.no_grad()
    def step(self, *, found_inf: torch.Tensor) -> None:
        self.optimizer.found_inf = found_inf
        self.optimizer.step()
        torch._foreach_copy_(
            self.model_parameters,
            self.master_parameters,
        )

    def state_dict(self) -> dict[str, object]:
        return self.optimizer.state_dict()


class FP32TrainingOptimizer(NamedTuple):
    gradient_accumulator: _FP32GradientAccumulator
    optimizer: _FP32MasterAdamW
    maximum_gradient_norm: float


class TrainingOutputPaths(NamedTuple):
    checkpoint_directory: Path
    telemetry_path: Path


def training_batch_geometry(
    training: Mapping[str, object],
    execution: Mapping[str, object],
) -> TrainingBatchGeometry:
    values = TrainingBatchGeometry(
        int(training["microbatch_size"]),
        int(training["batch_size"]),
        int(
            execution["task_basis_document_continuation"][
                "physical_row_capacity"
            ]
        ),
    )
    match values:
        case TrainingBatchGeometry(microbatch, batch, capacity) if (
            microbatch > 0
            and batch > 0
            and batch % microbatch == 0
            and capacity > 0
        ):
            return values
        case malformed:
            raise ValueError(
                "task-basis batch geometry requires positive sizes and an "
                "optimizer batch divisible by the physical microbatch: "
                f"{malformed!r}"
            )


def draw_task_basis_training_batch(
    population: Mapping[str, object],
    member_names: tuple[str, ...],
    presented_documents_by_source: Mapping[str, int],
    first_document_ordinal: int,
    geometry: TrainingBatchGeometry,
) -> TaskBasisTrainingBatch:
    selections = uniform_task_basis_microbatch_selections(
        population,
        member_names,
        presented_documents_by_source,
        first_document_ordinal,
        geometry.batch_size,
    )
    counts = {name: 0 for name in member_names}
    for selection in selections:
        counts[selection.member_name] += 1
    return TaskBasisTrainingBatch(
        tuple(
            selections[first : first + geometry.microbatch_size]
            for first in range(0, geometry.batch_size, geometry.microbatch_size)
        ),
        counts,
    )


def bind_fp32_training_optimizer(
    model: torch.nn.Module,
    parameters: Iterable[torch.nn.Parameter],
    optimizer_values: Mapping[str, object],
    *,
    parameter_groups: Iterable[dict[str, object]] | None = None,
) -> FP32TrainingOptimizer:
    accumulator = _FP32GradientAccumulator(
        tuple(parameters),
        bucket_bytes=int(
            optimizer_values["fp32_gradient_bucket_megabytes"]
        )
        * 1024
        * 1024,
    )
    optimizer = _FP32MasterAdamW(
        model,
        accumulator.gradients(),
        parameter_groups=parameter_groups,
        lr=float(optimizer_values["learning_rate"]),
        betas=tuple(float(value) for value in optimizer_values["betas"]),
        eps=float(optimizer_values["epsilon"]),
        weight_decay=float(optimizer_values["weight_decay"]),
    )
    return FP32TrainingOptimizer(
        accumulator,
        optimizer,
        float(optimizer_values["maximum_gradient_norm"]),
    )


def finalize_fp32_training_gradients_(
    training_optimizer: FP32TrainingOptimizer,
) -> torch.Tensor:
    accumulator = training_optimizer.gradient_accumulator
    accumulator.finish()
    gradient_norm, gradient_finite = accumulator.norm_and_finiteness()
    finite_scale = (
        gradient_norm.new_tensor(training_optimizer.maximum_gradient_norm)
        / gradient_norm.clamp_min(1.0e-12)
    ).clamp_max(1.0)
    torch._foreach_mul_(
        accumulator.gradients(),
        torch.where(
            gradient_finite,
            finite_scale,
            torch.ones_like(finite_scale),
        ),
    )
    return (~gradient_finite).to(torch.float32)


def apply_fp32_training_optimizer_step_(
    training_optimizer: FP32TrainingOptimizer,
    found_inf: torch.Tensor,
) -> None:
    training_optimizer.optimizer.step(found_inf=found_inf)


def training_telemetry_record(
    record_format: str,
    *,
    step: int,
    training_seconds: float,
    presented_documents: int,
    completed_documents: int,
    update_seconds: float,
    loss: float,
    previous: tuple[float, float] | None,
    **policy_fields: object,
) -> tuple[dict[str, object], tuple[float, float]]:
    observation = (training_seconds, loss)
    match previous:
        case None:
            derivative = 0.0
        case retained_seconds, retained_loss:
            derivative = (loss - retained_loss) / max(
                training_seconds - retained_seconds,
                1.0e-12,
            )
    return (
        {
            **policy_fields,
            "format": record_format,
            "step": step,
            "training_seconds": training_seconds,
            "presented_documents": presented_documents,
            "documents_per_second": completed_documents
            / max(update_seconds, 1.0e-12),
            "loss": loss,
            "d_loss_d_second": derivative,
        },
        observation,
    )


def telemetry_due(
    completed_step: int,
    cadence: int,
    terminal: bool,
    last_published_step: int | None,
) -> bool:
    """Publish cadence endpoints and the final completed update exactly once."""

    return (
        completed_step > 0
        and completed_step != last_published_step
        and (completed_step % cadence == 0 or terminal)
    )


def emit_training_telemetry(
    stream: TextIO,
    record: Mapping[str, object],
    *,
    echo: bool,
) -> None:
    line = json.dumps(record)
    stream.write(line + "\n")
    flush_file_durable(stream)
    if echo:
        print(line, flush=True)


def prepare_training_output_paths(
    repository_root: Path,
    configuration: Mapping[str, object],
) -> TrainingOutputPaths:
    paths = TrainingOutputPaths(
        repository_root / str(configuration["checkpoint"]["directory"]),
        repository_root / str(configuration["telemetry"]["path"]),
    )
    paths.checkpoint_directory.mkdir(parents=True, exist_ok=True)
    paths.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    return paths


def middle_checkpoint_due(
    saved: bool,
    training_seconds: float,
    maximum_training_seconds: float,
) -> bool:
    return not saved and training_seconds >= maximum_training_seconds * 0.5
