"""Artifact-owned HumanSand affine projection for non-expert H3 roles."""

from __future__ import annotations

from itertools import starmap
from typing import NamedTuple

import torch

from codec.minimax_h3_artifact import (
    H3PackedStudentProjection,
    H3StudentProjectionMaster,
    H3StudentProjectionRole,
)
from src.dnn.modules.humansand_nvfp4 import HumanSandNvfp4ProjectionPacker


class H3HumanSandLinearArtifact(NamedTuple):
    projection: H3PackedStudentProjection
    bias: torch.Tensor


def _group_humansand_linear_payload(
    payload: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Give a single affine the explicit expert axis required by the native ABI."""

    return (payload[0].unsqueeze(0),) + payload[1:]


def _copy_humansand_linear_payload(
    destination: tuple[torch.Tensor, ...],
    payload: tuple[torch.Tensor, ...],
) -> None:
    tuple(
        starmap(
            torch.Tensor.copy_,
            zip(
                destination,
                (payload[0].reshape_as(destination[0]), payload[4], payload[2]),
                strict=True,
            ),
        )
    )


def construct_h3_humansand_linear_artifact(
    role: H3StudentProjectionRole,
    master: torch.Tensor,
    bias: torch.Tensor,
) -> H3HumanSandLinearArtifact:
    """Pack one affine master in independently executable forward/transposed charts."""

    owned = H3StudentProjectionMaster(role, master.float().contiguous())
    projection = H3PackedStudentProjection(
        role,
        owned.master,
        _group_humansand_linear_payload(
            HumanSandNvfp4ProjectionPacker(transpose=False)(owned.master)
        ),
        _group_humansand_linear_payload(
            HumanSandNvfp4ProjectionPacker(transpose=True)(owned.master)
        ),
    )
    return H3HumanSandLinearArtifact(projection, bias.float().contiguous())


class _H3HumanSandLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        context,
        rows: torch.Tensor,
        master: torch.Tensor,
        bias: torch.Tensor,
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
        context.master_shape = master.shape
        return output + bias.to(output.dtype)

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
        bias_gradient = output_gradient.float().sum(dim=0)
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


class ArtifactHumanSandH3Linear(torch.nn.Module):
    """Trainable affine whose W4 forward and transpose shadows follow its master."""

    def __init__(
        self,
        artifact: H3HumanSandLinearArtifact,
        maximum_rows: int,
    ) -> None:
        super().__init__()
        from dc_attention.hsand_nvfp4_sm120 import (
            load_hsand_tensor_dispatcher,
            preflight_hsand_grouped_backward_workspace_bytes,
            preflight_hsand_grouped_linear_workspace_bytes,
        )

        load_hsand_tensor_dispatcher()
        self.master = torch.nn.Parameter(artifact.projection.master)
        self.bias = torch.nn.Parameter(artifact.bias)
        self._publish_payload("forward", artifact.projection.forward)
        self._publish_payload("transpose", artifact.projection.transpose)
        shape_storage = torch.empty(
            1,
            device=self.master.device,
            dtype=torch.bfloat16,
        )
        input_rows = shape_storage.as_strided(
            (maximum_rows, self.master.shape[0]),
            (0, 0),
        )
        output_rows = shape_storage.as_strided(
            (maximum_rows, self.master.shape[1]),
            (0, 0),
        )
        terminal = torch.zeros(1, device=self.master.device, dtype=torch.int32)
        workspace_bytes = max(
            preflight_hsand_grouped_linear_workspace_bytes(
                input_rows,
                self.forward_packed,
            ),
            preflight_hsand_grouped_backward_workspace_bytes(
                input_rows,
                output_rows,
                self.transpose_packed,
                terminal,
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

    def _publish_payload(self, prefix: str, payload: tuple[torch.Tensor, ...]) -> None:
        self.register_buffer(f"{prefix}_packed", payload[0])
        self.register_buffer(f"{prefix}_scales", payload[4])
        self.register_buffer(f"{prefix}_amax", payload[2])

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        shape = hidden.shape
        rows = hidden.reshape(-1, shape[-1]).to(torch.bfloat16).contiguous()
        terminal = torch.full(
            (1,),
            rows.shape[0],
            device=rows.device,
            dtype=torch.int32,
        )
        output = _H3HumanSandLinear.apply(
            rows,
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
        )
        return output.reshape(*shape[:-1], output.shape[-1])

    @torch.no_grad()
    def refresh_low_precision_training_state_(self) -> None:
        payloads = (
            HumanSandNvfp4ProjectionPacker(transpose=False)(self.master),
            HumanSandNvfp4ProjectionPacker(transpose=True)(self.master),
        )
        destinations = (
            (self.forward_packed, self.forward_scales, self.forward_amax),
            (self.transpose_packed, self.transpose_scales, self.transpose_amax),
        )
        tuple(
            starmap(
                _copy_humansand_linear_payload,
                zip(destinations, payloads, strict=True),
            )
        )
        self.controls.add_(1)


class ArtifactHumanSandH3InferenceLinear(torch.nn.Module):
    """Forward-only affine without the training product's backward preflight."""

    def __init__(
        self,
        artifact: H3HumanSandLinearArtifact,
        maximum_rows: int,
    ) -> None:
        super().__init__()
        from dc_attention.hsand_nvfp4_sm120 import (
            load_hsand_tensor_dispatcher,
            preflight_hsand_grouped_linear_workspace_bytes,
        )

        load_hsand_tensor_dispatcher()
        self.register_buffer("bias", artifact.bias.to(torch.bfloat16))
        self.register_buffer("forward_packed", artifact.projection.forward[0])
        self.register_buffer("forward_scales", artifact.projection.forward[4])
        self.register_buffer("forward_amax", artifact.projection.forward[2])
        shape_storage = torch.empty(
            1,
            device=self.bias.device,
            dtype=torch.bfloat16,
        )
        input_rows = shape_storage.as_strided(
            (maximum_rows, artifact.projection.master.shape[0]),
            (0, 0),
        )
        workspace_bytes = preflight_hsand_grouped_linear_workspace_bytes(
            input_rows,
            self.forward_packed,
        )
        self.register_buffer(
            "workspace",
            torch.empty(workspace_bytes, device=self.bias.device, dtype=torch.uint8),
            persistent=False,
        )

    @torch.no_grad()
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        shape = hidden.shape
        rows = hidden.reshape(-1, shape[-1]).to(torch.bfloat16).contiguous()
        terminal = torch.full(
            (1,),
            rows.shape[0],
            device=rows.device,
            dtype=torch.int32,
        )
        output = torch.ops.dc_attention.hsand_grouped_linear(
            rows,
            self.forward_packed,
            self.forward_scales,
            self.forward_amax,
            terminal,
            self.workspace,
        )
        return (output + self.bias).reshape(*shape[:-1], output.shape[-1])


__all__ = [
    "ArtifactHumanSandH3InferenceLinear",
    "ArtifactHumanSandH3Linear",
    "H3HumanSandLinearArtifact",
    "construct_h3_humansand_linear_artifact",
]
