"""Model-independent HumanSand NVFP4 weight packing boundary.

The model owns matrix geometry; this module owns only the numeric representation
and native SM120 packing contract.  Model-specific artifact modules must import
this packer instead of constructing a model×dtype implementation pair.
"""

from __future__ import annotations

import torch


class HumanSandNvfp4ProjectionPacker(torch.nn.Module):
    """Publish one logical matrix in forward or transpose row orientation."""

    def __init__(self, *, transpose: bool) -> None:
        super().__init__()
        self.transpose = bool(transpose)

    def forward(self, master: torch.Tensor) -> tuple[torch.Tensor, ...]:
        from dc_attention.hsand_nvfp4_sm120 import (
            interleave_hsand_scales,
            load_hsand_tensor_dispatcher,
        )
        from de_fault_transformer.hsand_nvfp4 import (
            HsandDeterministicFourOverSix,
            TorchHsandNvfp4WeightPacker,
        )

        load_hsand_tensor_dispatcher()
        row_oriented = (
            master.contiguous()
            if self.transpose
            else master.transpose(-2, -1).contiguous()
        )
        row_shape = tuple(int(value) for value in row_oriented.shape[:-1])
        packed = TorchHsandNvfp4WeightPacker().pack_row_oriented(
            row_oriented.reshape(-1, row_oriented.shape[-1]),
            row_shape=row_shape,
            recipe=HsandDeterministicFourOverSix(),
        )
        values, scales, global_amax, selected_route = packed.resident_tensors()
        expert_count = int(master.shape[0]) if master.ndim == 3 else 1
        output_width = int(row_oriented.shape[-2])
        linear_scales = scales.reshape(
            expert_count,
            output_width,
            int(row_oriented.shape[-1]) // 16,
        )
        interleaved = interleave_hsand_scales(
            linear_scales,
            input_width=int(row_oriented.shape[-1]),
        )
        return values, scales, global_amax, selected_route, interleaved


__all__ = ["HumanSandNvfp4ProjectionPacker"]
