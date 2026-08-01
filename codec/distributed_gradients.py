"""High-precision gradient accumulation outside compiled model scopes."""

from __future__ import annotations

import torch
import torch.distributed as distributed


class FlatGradientSynchronizer:
    """Accumulate and average gradients in persistent flat reduction buffers.

    Model operands and the immediate autograd leaves retain their accelerator
    dtype.  After each microbatch, a fused foreach operation accumulates leaf
    gradients directly into ``reduction_dtype``.  Rank reduction, gradient
    diagnostics, and the optimizer therefore consume the high-precision sum
    instead of repeatedly rounding that sum into the model parameter dtype.
    """

    def __init__(
        self,
        parameters: object,
        *,
        world_size: int,
        reduction_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.parameters = tuple(
            parameter
            for parameter in parameters
            if parameter.requires_grad
        )
        self.world_size = world_size
        dtypes = tuple(
            dict.fromkeys(parameter.dtype for parameter in self.parameters)
        )
        self.buckets = tuple(
            self._bucket(
                tuple(
                    parameter
                    for parameter in self.parameters
                    if parameter.dtype == dtype
                ),
                reduction_dtype,
            )
            for dtype in dtypes
        )
        views_by_parameter = {
            id(parameter): view
            for parameters, _, views in self.buckets
            for parameter, view in zip(parameters, views)
        }
        self._gradients = tuple(
            views_by_parameter[id(parameter)]
            for parameter in self.parameters
        )

    @staticmethod
    def _bucket(
        parameters: tuple[torch.nn.Parameter, ...],
        reduction_dtype: torch.dtype,
    ) -> tuple[
        tuple[torch.nn.Parameter, ...],
        torch.Tensor,
        tuple[torch.Tensor, ...],
    ]:
        exemplar = parameters[0]
        coordinates = sum(parameter.numel() for parameter in parameters)
        accumulation = torch.zeros(
            coordinates,
            dtype=reduction_dtype,
            device=exemplar.device,
        )
        offset = 0
        accumulation_views = []
        for parameter in parameters:
            extent = parameter.numel()
            accumulation_views.append(
                accumulation.narrow(0, offset, extent).view(
                    parameter.shape
                )
            )
            offset += extent
        return (
            parameters,
            accumulation,
            tuple(accumulation_views),
        )

    @torch.no_grad()
    def accumulate(self) -> None:
        """Move one microbatch's leaf gradients into the reduction buffers."""

        for parameters, _, accumulation_views in self.buckets:
            live = tuple(
                (parameter.grad, view)
                for parameter, view in zip(parameters, accumulation_views)
                if parameter.grad is not None
            )
            if live:
                torch._foreach_add_(
                    tuple(view for _, view in live),
                    tuple(gradient for gradient, _ in live),
                )
            for parameter in parameters:
                parameter.grad = None

    @torch.no_grad()
    def synchronize(self) -> None:
        """Average accumulated gradients across ranks in reduction precision."""

        if self.world_size == 1:
            return
        for _, accumulation, _ in self.buckets:
            distributed.all_reduce(
                accumulation,
                op=distributed.ReduceOp.SUM,
            )
            accumulation.mul_(1.0 / self.world_size)

    def gradients(self) -> tuple[torch.Tensor, ...]:
        """Return FP reduction views aligned with the model parameter order."""

        return self._gradients

    @torch.no_grad()
    def install_model_gradients(self) -> None:
        """Materialize reduction results for a native-dtype optimizer."""

        for parameter, gradient in zip(self.parameters, self._gradients):
            parameter.grad = gradient.to(dtype=parameter.dtype)

    @torch.no_grad()
    def zero(self) -> None:
        """Clear model leaves and persistent accumulation state."""

        for parameters, accumulation, _ in self.buckets:
            accumulation.zero_()
            for parameter in parameters:
                parameter.grad = None

    def norm_and_finiteness(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Measure the exact high-precision gradient consumed by Adam."""

        exemplar = self._gradients[0]
        energy = torch.zeros(
            (),
            dtype=torch.float32,
            device=exemplar.device,
        )
        finite = torch.ones(
            (),
            dtype=torch.bool,
            device=exemplar.device,
        )
        for _, accumulation, _ in self.buckets:
            values = accumulation.float()
            energy = energy + values.square().sum()
            finite = finite & torch.isfinite(values).all()
        return energy.sqrt(), finite
