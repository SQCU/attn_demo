"""Rank-local gradient synchronization outside compiled model scopes."""

from __future__ import annotations

import torch
import torch.distributed as distributed


class FlatGradientSynchronizer:
    """Average dense gradients with one persistent flat buffer per dtype."""

    def __init__(
        self,
        parameters: object,
        *,
        world_size: int,
    ) -> None:
        trainable = tuple(
            parameter
            for parameter in parameters
            if parameter.requires_grad
        )
        dtypes = tuple(dict.fromkeys(parameter.dtype for parameter in trainable))
        self.world_size = world_size
        self.buckets: tuple[
            tuple[
                tuple[torch.nn.Parameter, ...],
                torch.Tensor,
                tuple[torch.Tensor, ...],
            ],
            ...,
        ] = tuple(
            self._bucket(
                tuple(parameter for parameter in trainable if parameter.dtype == dtype)
            )
            for dtype in dtypes
        )

    @staticmethod
    def _bucket(
        parameters: tuple[torch.nn.Parameter, ...],
    ) -> tuple[
        tuple[torch.nn.Parameter, ...],
        torch.Tensor,
        tuple[torch.Tensor, ...],
    ]:
        exemplar = parameters[0]
        buffer = torch.empty(
            sum(parameter.numel() for parameter in parameters),
            dtype=exemplar.dtype,
            device=exemplar.device,
        )
        offset = 0
        views = []
        for parameter in parameters:
            extent = parameter.numel()
            views.append(
                buffer.narrow(0, offset, extent).view_as(parameter)
            )
            offset += extent
        return parameters, buffer, tuple(views)

    def synchronize(self) -> None:
        if self.world_size == 1:
            return
        for parameters, buffer, views in self.buckets:
            live = tuple(
                (parameter.grad, view)
                for parameter, view in zip(parameters, views)
                if parameter.grad is not None
            )
            gradients = tuple(gradient for gradient, _ in live)
            destinations = tuple(view for _, view in live)
            buffer.zero_()
            torch._foreach_copy_(destinations, gradients)
            distributed.all_reduce(buffer, op=distributed.ReduceOp.SUM)
            buffer.mul_(1.0 / self.world_size)
            torch._foreach_copy_(gradients, destinations)
