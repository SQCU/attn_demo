"""Exact batched Euclidean distance transforms for bounded device rasters."""

from __future__ import annotations

from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Float32, Int64
import torch
from torch import Tensor

from quack.compile_utils import make_fake_tensor as fake_tensor
from quack.dsl import cute_op


_THREADS = 128


class ExactSquaredDistanceTransform:
    """Two separable min-plus passes over one flat batch of square masks."""

    def __init__(self, image_count: int, side: int) -> None:
        self.image_count = image_count
        self.side = side
        self.line_iterations = (side + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        features: cute.Tensor,
        workspace: cute.Tensor,
        output: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.horizontal(features, workspace).launch(
            grid=[self.image_count, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )
        self.vertical(workspace, output).launch(
            grid=[self.image_count, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def horizontal(
        self,
        features: cute.Tensor,
        workspace: cute.Tensor,
    ):
        thread, _, _ = cute.arch.thread_idx()
        image, _, _ = cute.arch.block_idx()
        side = Int64(self.side)
        image_base = Int64(image) * side * side
        for line_iteration in cutlass.range(
            self.line_iterations, unroll=1
        ):
            row = Int64(thread + line_iteration * _THREADS)
            if row < side:
                row_base = image_base + row * side
                for destination in cutlass.range(self.side, unroll=1):
                    best = Float32(1.0e20)
                    for source in cutlass.range(self.side, unroll=1):
                        if features[row_base + Int64(source)]:
                            delta = Int64(destination - source)
                            distance = Float32(delta * delta)
                            best = cutlass.min(best, distance)
                    workspace[row_base + Int64(destination)] = best

    @cute.kernel
    def vertical(
        self,
        workspace: cute.Tensor,
        output: cute.Tensor,
    ):
        thread, _, _ = cute.arch.thread_idx()
        image, _, _ = cute.arch.block_idx()
        side = Int64(self.side)
        image_base = Int64(image) * side * side
        for line_iteration in cutlass.range(
            self.line_iterations, unroll=1
        ):
            column = Int64(thread + line_iteration * _THREADS)
            if column < side:
                for destination in cutlass.range(self.side, unroll=1):
                    best = Float32(1.0e20)
                    for source in cutlass.range(self.side, unroll=1):
                        delta = Int64(destination - source)
                        distance = (
                            Float32(delta * delta)
                            + Float32(
                                workspace[
                                    image_base
                                    + Int64(source) * side
                                    + column
                                ]
                            )
                        )
                        best = cutlass.min(best, distance)
                    output[
                        image_base + Int64(destination) * side + column
                    ] = best


@lru_cache(maxsize=16)
def _compile_exact_squared_distance_transform(
    image_count: int,
    side: int,
):
    element_count = image_count * side * side
    features = fake_tensor(Boolean, (element_count,), divisibility=128)
    workspace = fake_tensor(Float32, (element_count,))
    output = fake_tensor(Float32, (element_count,))
    return cute.compile(
        ExactSquaredDistanceTransform(image_count, side),
        features,
        workspace,
        output,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cute_op(
    "attn_demo::exact_squared_distance_transform_out",
    mutates_args=("workspace", "output"),
    device_types="cuda",
)
def exact_squared_distance_transform_out(
    features: Tensor,
    workspace: Tensor,
    output: Tensor,
) -> None:
    side = features.shape[-1]
    image_count = features.numel() // (side * side)
    _compile_exact_squared_distance_transform(image_count, side)(
        features.reshape(-1),
        workspace.reshape(-1),
        output.reshape(-1),
    )


def exact_squared_distance_transform(features: Tensor) -> Tensor:
    """Return exact squared distance to true cells for every image."""

    workspace = torch.empty(
        features.shape, dtype=torch.float32, device=features.device
    )
    output = torch.empty_like(workspace)
    exact_squared_distance_transform_out(features, workspace, output)
    return output


__all__ = [
    "exact_squared_distance_transform",
    "exact_squared_distance_transform_out",
]
