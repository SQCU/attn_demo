"""Model-independent HumanSand NVFP4 weight packing boundary.

The model owns matrix geometry; this module owns only the numeric representation
and native SM120 packing contract.  Model-specific artifact modules must import
this packer instead of constructing a model×dtype implementation pair.
"""

from __future__ import annotations

import torch


def _hsand_runtime():
    from dc_attention.hsand_nvfp4_sm120 import (
        load_hsand_tensor_dispatcher,
        preflight_hsand_grouped_backward_workspace_bytes,
        preflight_hsand_grouped_linear_workspace_bytes,
    )

    load_hsand_tensor_dispatcher()
    return (
        preflight_hsand_grouped_linear_workspace_bytes,
        preflight_hsand_grouped_backward_workspace_bytes,
    )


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


class _HumanSandNvfp4LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        context,
        rows: torch.Tensor,
        master: torch.Tensor,
        bias: torch.Tensor | None,
        terminal_offsets: torch.Tensor,
        forward_packed: torch.Tensor,
        forward_scales: torch.Tensor,
        forward_amax: torch.Tensor,
        transpose_packed: torch.Tensor,
        transpose_scales: torch.Tensor,
        transpose_amax: torch.Tensor,
        workspace: torch.Tensor,
        controls: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.ops.dc_attention.hsand_grouped_linear(
            rows,
            forward_packed,
            forward_scales,
            forward_amax,
            terminal_offsets,
            workspace,
        )
        context.save_for_backward(
            rows,
            terminal_offsets,
            transpose_packed,
            transpose_scales,
            transpose_amax,
            workspace,
            controls,
        )
        context.master_shape = tuple(master.shape)
        context.has_bias = bias is not None
        return output if bias is None else output + bias.to(output.dtype)

    @staticmethod
    def backward(context, output_gradient: torch.Tensor):
        (
            rows,
            terminal_offsets,
            transpose_packed,
            transpose_scales,
            transpose_amax,
            workspace,
            controls,
        ) = context.saved_tensors
        rows_gradient, weight_gradient = torch.ops.dc_attention.hsand_grouped_backward(
            rows,
            output_gradient.to(torch.bfloat16).contiguous(),
            transpose_packed,
            transpose_scales,
            transpose_amax,
            terminal_offsets,
            workspace,
            controls,
        )
        bias_gradient = output_gradient.float().sum(dim=0) if context.has_bias else None
        return (
            rows_gradient,
            weight_gradient.reshape(context.master_shape).float(),
            bias_gradient,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class HumanSandNvfp4Linear(torch.nn.Module):
    """Factorized Hsand NVFP4 affine usable by any model architecture.

    ``master`` remains the model/checkpoint-owned logical BF16/FP32 weight;
    packed tensors are numeric-backend state and are republished explicitly.
    """

    def __init__(
        self,
        input_width: int,
        output_width: int,
        *,
        maximum_rows: int,
        bias: bool = False,
        device: torch.device | str | None = None,
        packed_forward: tuple[torch.Tensor, ...] | None = None,
        packed_transpose: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        super().__init__()
        self.master = torch.nn.Parameter(
            torch.empty(output_width, input_width, device=device, dtype=torch.float32)
        )
        self.bias = torch.nn.Parameter(
            torch.zeros(output_width, device=device, dtype=torch.float32),
            requires_grad=bias,
        ) if bias else None
        self._packer = HumanSandNvfp4ProjectionPacker(transpose=False)
        self._transpose_packer = HumanSandNvfp4ProjectionPacker(transpose=True)
        self._publish(
            self._packer(self.master) if packed_forward is None else packed_forward,
            self._transpose_packer(self.master)
            if packed_transpose is None
            else packed_transpose,
        )
        forward_workspace_bytes, backward_workspace_bytes = _hsand_runtime()
        probe_rows = torch.empty(
            maximum_rows, input_width, device=self.master.device, dtype=torch.bfloat16
        )
        probe_output = torch.empty(
            maximum_rows, output_width, device=self.master.device, dtype=torch.bfloat16
        )
        terminal = torch.zeros(1, device=self.master.device, dtype=torch.int32)
        workspace_bytes = max(
            forward_workspace_bytes(probe_rows, self.forward_packed),
            backward_workspace_bytes(
                probe_rows, probe_output, self.transpose_packed, terminal
            ),
        )
        self.register_buffer(
            "workspace",
            torch.empty(workspace_bytes, device=self.master.device, dtype=torch.uint8),
            persistent=False,
        )
        self.register_buffer(
            "controls",
            torch.zeros(2, device=self.master.device, dtype=torch.int64),
            persistent=False,
        )

    def _publish(
        self,
        forward: tuple[torch.Tensor, ...],
        transpose: tuple[torch.Tensor, ...],
    ) -> None:
        self._set_buffer("forward_packed", forward[0])
        self._set_buffer("forward_scales", forward[4])
        self._set_buffer("forward_amax", forward[2])
        self._set_buffer("transpose_packed", transpose[0])
        self._set_buffer("transpose_scales", transpose[4])
        self._set_buffer("transpose_amax", transpose[2])

    def _set_buffer(self, name: str, value: torch.Tensor) -> None:
        if name in self._buffers:
            self._buffers[name].copy_(value)
        else:
            self.register_buffer(name, value, persistent=False)

    @torch.no_grad()
    def republish_(self) -> None:
        self._publish(self._packer(self.master), self._transpose_packer(self.master))
        self.controls.add_(1)

    @torch.no_grad()
    def load_master_(self, weight: torch.Tensor) -> None:
        """Install a logical checkpoint weight and immediately republish it."""

        if tuple(weight.shape) != tuple(self.master.shape):
            raise ValueError(
                f"weight shape {tuple(weight.shape)} != {tuple(self.master.shape)}"
            )
        self.master.copy_(weight.to(device=self.master.device, dtype=torch.float32))
        self.republish_()

    @torch.no_grad()
    def bind_packed_(
        self,
        forward: tuple[torch.Tensor, ...],
        transpose: tuple[torch.Tensor, ...],
    ) -> None:
        """Bind checkpoint-owned packed payloads without a second quantization."""

        self._publish(forward, transpose)
        self.controls.add_(1)

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        shape = rows.shape
        flat = rows.reshape(-1, shape[-1]).to(torch.bfloat16).contiguous()
        terminal = torch.full(
            (1,), flat.shape[0], device=flat.device, dtype=torch.int32
        )
        return _HumanSandNvfp4LinearFunction.apply(
            flat,
            self.master,
            self.bias,
            terminal,
            self.forward_packed,
            self.forward_scales,
            self.forward_amax,
            self.transpose_packed,
            self.transpose_scales,
            self.transpose_amax,
            self.workspace,
            self.controls,
        ).reshape(*shape[:-1], self.master.shape[0])


class HumanSandNvfp4SwiGLU(torch.nn.Module):
    """Architecture-neutral gate/up/down Hsand FFN."""

    def __init__(
        self,
        hidden_width: int,
        intermediate_width: int,
        *,
        maximum_rows: int,
        device: torch.device | str | None = None,
        gate_up_forward: tuple[torch.Tensor, ...] | None = None,
        gate_up_transpose: tuple[torch.Tensor, ...] | None = None,
        down_forward: tuple[torch.Tensor, ...] | None = None,
        down_transpose: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        super().__init__()
        self.gate_up = HumanSandNvfp4Linear(
            hidden_width,
            intermediate_width * 2,
            maximum_rows=maximum_rows,
            device=device,
            packed_forward=gate_up_forward,
            packed_transpose=gate_up_transpose,
        )
        self.down = HumanSandNvfp4Linear(
            intermediate_width,
            hidden_width,
            maximum_rows=maximum_rows,
            device=device,
            packed_forward=down_forward,
            packed_transpose=down_transpose,
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up(hidden)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.down(torch.nn.functional.silu(gate) * up)


__all__ = [
    "HumanSandNvfp4ProjectionPacker",
    "HumanSandNvfp4Linear",
    "HumanSandNvfp4SwiGLU",
]
