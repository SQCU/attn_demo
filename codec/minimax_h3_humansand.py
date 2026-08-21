"""Artifact-owned HumanSand Four-Over-Six execution for sparse H3 FFNs.

Every logical expert matrix is stored in input-output orientation.  Packing
publishes independent row-oriented forward and transpose operands once.  The
native execution module consumes those exact artifact tensors, while the FP32
logical matrices remain the sole optimizer-owned parameters and republish both
layouts after an update.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from codec.minimax_h3_artifact import (
    H3AcceptedCoordinateMap,
    H3AnalyticalCompilation,
    H3CompilationArtifact,
    H3CompilationObjectiveTrace,
    H3PackedStudentProjection,
    H3ProjectionPackingProgram,
    H3SparseExecutionSchedule,
    H3StudentProjectionMaster,
    H3StudentProjectionRole,
    construct_h3_compilation_artifact_from_projections,
)
from codec.minimax_h3_checkpoint import H3DeployedTeacherProjectionMap
from codec.minimax_h3_sparse_compiler import H3FFNCompilation
from src.dnn.modules.minimax_h3_sparse_ffn import (
    H3ConditionExpertRouter,
    H3ExpertRouting,
    H3SparseFFNOutput,
)


class H3HumanSandProjectionMetric(NamedTuple):
    forward_relative_mse: torch.Tensor
    transpose_relative_mse: torch.Tensor
    forward_max_abs: torch.Tensor
    transpose_max_abs: torch.Tensor
    forward_four_range_fraction: torch.Tensor
    transpose_four_range_fraction: torch.Tensor


class H3HumanSandFFNBlockArtifact(NamedTuple):
    gate_up: H3PackedStudentProjection
    down: H3PackedStudentProjection
    gate_up_bias: torch.Tensor


class H3HumanSandFFNArtifact(NamedTuple):
    projections: tuple[H3PackedStudentProjection, ...]
    main: tuple[H3HumanSandFFNBlockArtifact, ...]
    refiner: tuple[H3HumanSandFFNBlockArtifact, ...]
    metrics: tuple[H3HumanSandProjectionMetric, ...]


class H3HumanSandCompiledStudent(NamedTuple):
    compilation: H3CompilationArtifact
    ffn: H3HumanSandFFNArtifact


class H3HumanSandSwiGLUOperands(NamedTuple):
    gate_up_forward: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    down_forward: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    gate_up_transpose: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    down_transpose: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    workspace: torch.Tensor
    controls: torch.Tensor


class H3HumanSandGroupedForward(NamedTuple):
    """One grouped expert carrier and its exact row-major route referents."""

    output_shape: tuple[int, ...]
    routing: H3ExpertRouting
    grouped_slots: torch.Tensor
    grouped_output: torch.Tensor


class H3HumanSandProjectionPacker(torch.nn.Module):
    """Pack one input-output master in the authored forward or transpose chart."""

    def __init__(self, transpose: bool) -> None:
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


def construct_h3_humansand_packing_program(
    masters: tuple[H3StudentProjectionMaster, ...],
) -> H3ProjectionPackingProgram:
    """Author both physical orientations for every logical projection."""

    return H3ProjectionPackingProgram(
        tuple(H3HumanSandProjectionPacker(False) for _ in masters),
        tuple(H3HumanSandProjectionPacker(True) for _ in masters),
    )


def _packed_weight_from_payload(
    master: torch.Tensor,
    payload: tuple[torch.Tensor, ...],
    transpose: bool,
):
    from de_fault_transformer.hsand_nvfp4 import (
        HSAND_DETERMINISTIC_4OVER6,
        HsandNvfp4PackedWeight,
    )

    row_oriented = master if transpose else master.transpose(-2, -1)
    return HsandNvfp4PackedWeight(
        packed=payload[0].reshape(-1, payload[0].shape[-1]),
        block_scale_e4m3=payload[1].reshape(-1, payload[1].shape[-1]),
        global_amax=payload[2],
        selected_route=payload[3].reshape(-1, payload[3].shape[-1]),
        columns=int(row_oriented.shape[-1]),
        row_shape=tuple(int(value) for value in row_oriented.shape[:-1]),
        recipe_type=HSAND_DETERMINISTIC_4OVER6,
    )


def measure_h3_humansand_projection(
    projection: H3PackedStudentProjection,
) -> H3HumanSandProjectionMetric:
    """Measure both artifact layouts in the exact DFT Four-Over-Six chart."""

    from de_fault_transformer.hsand_nvfp4 import decode_hsand_nvfp4_packed_weight

    master = projection.master.float()
    forward = decode_hsand_nvfp4_packed_weight(
        _packed_weight_from_payload(master, projection.forward, False),
        dtype=torch.float32,
    ).transpose(-2, -1)
    transpose = decode_hsand_nvfp4_packed_weight(
        _packed_weight_from_payload(master, projection.transpose, True),
        dtype=torch.float32,
    )
    scale = master.square().mean().clamp_min(torch.finfo(master.dtype).tiny)
    forward_delta = forward - master
    transpose_delta = transpose - master
    return H3HumanSandProjectionMetric(
        forward_delta.square().mean() / scale,
        transpose_delta.square().mean() / scale,
        forward_delta.abs().amax(),
        transpose_delta.abs().amax(),
        (projection.forward[3] == 4).float().mean(),
        (projection.transpose[3] == 4).float().mean(),
    )


def _ffn_projection_masters(
    blocks: tuple[H3FFNCompilation, ...],
    stack: str,
) -> tuple[H3StudentProjectionMaster, ...]:
    masters = []
    for block_index, block in enumerate(blocks):
        weights = block.weights
        gate_up = torch.cat((weights.gate, weights.up), dim=1).transpose(1, 2)
        down = weights.down.transpose(1, 2)
        _experts, hidden, doubled_width = gate_up.shape
        width = doubled_width // 2
        provenance = torch.empty(0, dtype=torch.int64, device=gate_up.device)
        masters.extend(
            (
                H3StudentProjectionMaster(
                    H3StudentProjectionRole(
                        f"{stack}.{block_index}.ffn.gate_up",
                        stack,
                        block_index,
                        "swiglu_input",
                        provenance,
                        doubled_width,
                        hidden,
                    ),
                    gate_up.float().contiguous(),
                ),
                H3StudentProjectionMaster(
                    H3StudentProjectionRole(
                        f"{stack}.{block_index}.ffn.down",
                        stack,
                        block_index,
                        "swiglu_output",
                        provenance,
                        hidden,
                        width,
                    ),
                    down.float().contiguous(),
                ),
            )
        )
    return tuple(masters)


def construct_h3_humansand_ffn_artifact(
    main: tuple[H3FFNCompilation, ...],
    refiner: tuple[H3FFNCompilation, ...],
) -> H3HumanSandFFNArtifact:
    """Pack every sparse FFN block and retain its exact numerical receipt."""

    main_masters = _ffn_projection_masters(main, "main")
    refiner_masters = _ffn_projection_masters(refiner, "refiner")
    masters = main_masters + refiner_masters
    packing = construct_h3_humansand_packing_program(masters)
    projections = tuple(
        H3PackedStudentProjection(
            master.role,
            master.master,
            forward(master.master),
            transpose(master.master),
        )
        for master, forward, transpose in zip(
            masters,
            packing.forward_packers,
            packing.transpose_packers,
            strict=True,
        )
    )
    main_projection_count = 2 * len(main)
    main_projections = projections[:main_projection_count]
    refiner_projections = projections[main_projection_count:]
    main_blocks = tuple(
        H3HumanSandFFNBlockArtifact(
            main_projections[2 * index],
            main_projections[2 * index + 1],
            torch.cat(
                (block.weights.gate_bias, block.weights.up_bias),
                dim=1,
            ).float(),
        )
        for index, block in enumerate(main)
    )
    refiner_blocks = tuple(
        H3HumanSandFFNBlockArtifact(
            refiner_projections[2 * index],
            refiner_projections[2 * index + 1],
            torch.cat(
                (block.weights.gate_bias, block.weights.up_bias),
                dim=1,
            ).float(),
        )
        for index, block in enumerate(refiner)
    )
    metrics = tuple(measure_h3_humansand_projection(value) for value in projections)
    return H3HumanSandFFNArtifact(
        projections,
        main_blocks,
        refiner_blocks,
        metrics,
    )


def construct_h3_humansand_compiled_student(
    analysis: H3AnalyticalCompilation,
    teacher: H3DeployedTeacherProjectionMap,
    coordinate_maps: tuple[H3AcceptedCoordinateMap, ...],
    index_schedules: tuple[H3SparseExecutionSchedule, ...],
    objective_trace: H3CompilationObjectiveTrace,
) -> H3HumanSandCompiledStudent:
    """Publish the student with routes derived from its analytical birth."""

    ffn = construct_h3_humansand_ffn_artifact(
        analysis.ffn_blocks,
        analysis.refiner_ffn_blocks,
    )
    all_blocks = analysis.ffn_blocks + analysis.refiner_ffn_blocks
    route_schedules = tuple(
        H3SparseExecutionSchedule(
            (
                f"ffn.{block_index}.shared_plus_top"
                f"{analysis.ffn_topology.routed_per_token}_routed"
            ),
            torch.tensor(
                (2 * block_index, 2 * block_index + 1),
                device=block.routes.selected_experts.device,
                dtype=torch.int64,
            ),
            block.routes.selected_experts,
            block.routes.amplitudes.gather(
                1,
                block.routes.selected_experts,
            ),
        )
        for block_index, block in enumerate(all_blocks)
    )
    compilation = construct_h3_compilation_artifact_from_projections(
        analysis,
        teacher,
        coordinate_maps,
        ffn.projections,
        route_schedules,
        index_schedules,
        objective_trace,
    )
    return H3HumanSandCompiledStudent(compilation, ffn)


def _shape_probe(rows: int, width: int, device: torch.device) -> torch.Tensor:
    storage = torch.empty(1, dtype=torch.bfloat16, device=device)
    return storage.as_strided((rows, width), (0, 0))


class _H3HumanSandGroupedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(
        context,
        rows,
        gate_up_master,
        down_master,
        gate_up_bias,
        grouped_experts,
        terminal_offsets,
        operands,
    ):
        gate_up_forward_packed, gate_up_forward_scales, gate_up_forward_amax = (
            operands.gate_up_forward
        )
        down_forward_packed, down_forward_scales, down_forward_amax = (
            operands.down_forward
        )
        gate_up = torch.ops.dc_attention.hsand_grouped_linear(
            rows,
            gate_up_forward_packed,
            gate_up_forward_scales,
            gate_up_forward_amax,
            terminal_offsets,
            operands.workspace,
        )
        gate_up.add_(gate_up_bias.index_select(0, grouped_experts).to(gate_up.dtype))
        activated = torch.ops.dc_attention.hsand_silu_mul(gate_up)
        output = torch.ops.dc_attention.hsand_grouped_linear(
            activated,
            down_forward_packed,
            down_forward_scales,
            down_forward_amax,
            terminal_offsets,
            operands.workspace,
        )
        context.save_for_backward(
            rows,
            gate_up,
            activated,
            grouped_experts,
            terminal_offsets,
        )
        context.operands = operands
        return output

    @staticmethod
    def backward(context, output_gradient):
        (
            rows,
            gate_up,
            activated,
            grouped_experts,
            terminal_offsets,
        ) = context.saved_tensors
        operands = context.operands
        down_transpose_packed, down_transpose_scales, down_transpose_amax = (
            operands.down_transpose
        )
        activated_gradient, down_gradient = torch.ops.dc_attention.hsand_grouped_backward(
            activated,
            output_gradient.to(torch.bfloat16).contiguous(),
            down_transpose_packed,
            down_transpose_scales,
            down_transpose_amax,
            terminal_offsets,
            operands.workspace,
            operands.controls,
        )
        gate_up_gradient = torch.ops.dc_attention.hsand_silu_mul_backward(
            activated_gradient,
            gate_up,
        )
        gate_up_transpose_packed, gate_up_transpose_scales, gate_up_transpose_amax = (
            operands.gate_up_transpose
        )
        rows_gradient, gate_up_gradient_weight = (
            torch.ops.dc_attention.hsand_grouped_backward(
                rows,
                gate_up_gradient,
                gate_up_transpose_packed,
                gate_up_transpose_scales,
                gate_up_transpose_amax,
                terminal_offsets,
                operands.workspace,
                operands.controls,
            )
        )
        bias_gradient = torch.zeros(
            gate_up_gradient_weight.shape[0],
            gate_up_gradient.shape[1],
            device=gate_up_gradient.device,
            dtype=torch.float32,
        ).index_add_(0, grouped_experts, gate_up_gradient.float())
        return (
            rows_gradient,
            gate_up_gradient_weight.float(),
            down_gradient.float(),
            bias_gradient,
            None,
            None,
            None,
        )


class ArtifactHumanSandH3SparseSwiGLU(torch.nn.Module):
    """Selected sparse SwiGLU whose native operands come from one artifact."""

    def __init__(
        self,
        block: H3FFNCompilation,
        artifact: H3HumanSandFFNBlockArtifact,
        token_rank: int,
        maximum_selected_rows: int,
    ) -> None:
        super().__init__()
        from dc_attention.hsand_nvfp4_sm120 import (
            load_hsand_tensor_dispatcher,
            preflight_hsand_grouped_backward_workspace_bytes,
            preflight_hsand_grouped_linear_workspace_bytes,
        )

        load_hsand_tensor_dispatcher()
        self.gate_up_master = torch.nn.Parameter(artifact.gate_up.master)
        self.down_master = torch.nn.Parameter(artifact.down.master)
        self.gate_up_bias = torch.nn.Parameter(artifact.gate_up_bias)
        self.router = H3ConditionExpertRouter(
            hidden_width=block.weights.gate.shape[2],
            expert_count=block.weights.gate.shape[0],
            shared_experts=block.routes.shared_experts,
            routed_experts=block.routes.routed_candidates,
            routed_count=block.routes.routed_experts.shape[1],
            token_rank=token_rank,
        ).to(device=self.gate_up_master.device)
        self._publish_payload("gate_up_forward", artifact.gate_up.forward)
        self._publish_payload("gate_up_transpose", artifact.gate_up.transpose)
        self._publish_payload("down_forward", artifact.down.forward)
        self._publish_payload("down_transpose", artifact.down.transpose)
        experts, hidden, doubled_width = self.gate_up_master.shape
        width = doubled_width // 2
        hidden_rows = _shape_probe(maximum_selected_rows, hidden, self.gate_up_master.device)
        gate_rows = _shape_probe(maximum_selected_rows, doubled_width, self.gate_up_master.device)
        feature_rows = _shape_probe(maximum_selected_rows, width, self.gate_up_master.device)
        offsets = torch.zeros(
            experts, dtype=torch.int32, device=self.gate_up_master.device
        )
        self.register_buffer(
            "expert_ids",
            torch.arange(
                experts, dtype=torch.int64, device=self.gate_up_master.device
            ),
            persistent=False,
        )
        self.register_buffer(
            "terminal_offsets",
            offsets,
            persistent=False,
        )
        workspace_bytes = max(
            preflight_hsand_grouped_linear_workspace_bytes(
                hidden_rows, self.gate_up_forward_packed
            ),
            preflight_hsand_grouped_linear_workspace_bytes(
                feature_rows, self.down_forward_packed
            ),
            preflight_hsand_grouped_backward_workspace_bytes(
                feature_rows, hidden_rows, self.down_transpose_packed, offsets
            ),
            preflight_hsand_grouped_backward_workspace_bytes(
                hidden_rows, gate_rows, self.gate_up_transpose_packed, offsets
            ),
        )
        self.register_buffer(
            "workspace",
            torch.empty(workspace_bytes, dtype=torch.uint8, device=self.gate_up_master.device),
            persistent=False,
        )
        self.register_buffer(
            "controls",
            torch.zeros(2, dtype=torch.int64, device=self.gate_up_master.device),
            persistent=False,
        )

    def _publish_payload(self, prefix: str, payload: tuple[torch.Tensor, ...]) -> None:
        self.register_buffer(f"{prefix}_packed", payload[0])
        self.register_buffer(f"{prefix}_linear_scales", payload[1])
        self.register_buffer(f"{prefix}_amax", payload[2])
        self.register_buffer(f"{prefix}_route", payload[3])
        self.register_buffer(f"{prefix}_scales", payload[4])

    def grouped_forward(
        self,
        hidden: torch.Tensor,
        condition_logits: torch.Tensor,
        condition_amplitudes: torch.Tensor,
    ) -> H3HumanSandGroupedForward:
        """Run training expert math with training-owned terminal storage."""

        return self.grouped_forward_into(
            hidden,
            condition_logits,
            condition_amplitudes,
            self.terminal_offsets,
        )

    def grouped_forward_into(
        self,
        hidden: torch.Tensor,
        condition_logits: torch.Tensor,
        condition_amplitudes: torch.Tensor,
        terminal_offsets: torch.Tensor,
    ) -> H3HumanSandGroupedForward:
        """Run native expert math into one execution product's resident storage."""

        shape = hidden.shape
        flat = hidden.reshape(-1, shape[-1])
        routing = self.router(
            flat,
            condition_logits.reshape(flat.shape[0], -1),
            condition_amplitudes.reshape(flat.shape[0], -1),
        )
        route_count = int(routing.selected_experts.shape[1])
        flat_experts = routing.selected_experts.reshape(-1)
        sort_order = torch.argsort(flat_experts, stable=True)
        source_rows = torch.div(sort_order, route_count, rounding_mode="floor")
        grouped_rows = flat.to(torch.bfloat16).index_select(0, source_rows).contiguous()
        grouped_experts = flat_experts.index_select(0, sort_order)
        torch.searchsorted(
            grouped_experts,
            self.expert_ids,
            out_int32=True,
            right=True,
            out=terminal_offsets,
        )
        operands = H3HumanSandSwiGLUOperands(
            (
                self.gate_up_forward_packed,
                self.gate_up_forward_scales,
                self.gate_up_forward_amax,
            ),
            (
                self.down_forward_packed,
                self.down_forward_scales,
                self.down_forward_amax,
            ),
            (
                self.gate_up_transpose_packed,
                self.gate_up_transpose_scales,
                self.gate_up_transpose_amax,
            ),
            (
                self.down_transpose_packed,
                self.down_transpose_scales,
                self.down_transpose_amax,
            ),
            self.workspace,
            self.controls,
        )
        grouped_output = _H3HumanSandGroupedSwiGLU.apply(
            grouped_rows,
            self.gate_up_master,
            self.down_master,
            self.gate_up_bias,
            grouped_experts,
            terminal_offsets,
            operands,
        )
        return H3HumanSandGroupedForward(
            tuple(shape), routing, sort_order, grouped_output
        )

    def forward(
        self,
        hidden: torch.Tensor,
        condition_logits: torch.Tensor,
        condition_amplitudes: torch.Tensor,
    ) -> H3SparseFFNOutput:
        grouped = self.grouped_forward(
            hidden, condition_logits, condition_amplitudes
        )
        route_count = int(grouped.routing.selected_experts.shape[1])
        flat_rows = grouped.routing.selected_experts.shape[0]
        selected = torch.empty_like(grouped.grouped_output).index_copy(
            0,
            grouped.grouped_slots,
            grouped.grouped_output,
        ).reshape(flat_rows, route_count, grouped.output_shape[-1])
        output = (selected * grouped.routing.amplitudes[:, :, None]).sum(dim=1)
        return H3SparseFFNOutput(
            output.reshape(grouped.output_shape), grouped.routing
        )

    @torch.no_grad()
    def refresh_low_precision_training_state_(self) -> None:
        packers = (H3HumanSandProjectionPacker(False), H3HumanSandProjectionPacker(True))
        gate_payloads = tuple(packer(self.gate_up_master) for packer in packers)
        down_payloads = tuple(packer(self.down_master) for packer in packers)
        for prefix, payload in (
            ("gate_up_forward", gate_payloads[0]),
            ("gate_up_transpose", gate_payloads[1]),
            ("down_forward", down_payloads[0]),
            ("down_transpose", down_payloads[1]),
        ):
            for suffix, source in zip(
                ("packed", "linear_scales", "amax", "route", "scales"),
                payload,
                strict=True,
            ):
                getattr(self, f"{prefix}_{suffix}").copy_(source)
        self.controls.add_(1)


class ArtifactHumanSandH3InferenceSwiGLU(torch.nn.Module):
    """Forward-only H3 expert module with one fused route settlement."""

    def __init__(
        self,
        source: ArtifactHumanSandH3SparseSwiGLU,
        maximum_selected_rows: int,
    ) -> None:
        super().__init__()
        from dc_attention.hsand_nvfp4_sm120 import load_hsand_tensor_dispatcher

        load_hsand_tensor_dispatcher()
        self.source = source
        route_count = (
            source.router.shared_experts.numel() + source.router.routed_count
        )
        token_capacity = maximum_selected_rows // route_count
        hidden = source.gate_up_master.shape[1]
        device = source.gate_up_master.device
        self.register_buffer(
            "inverse_positions",
            torch.empty(
                maximum_selected_rows,
                dtype=torch.int32,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "terminal_offsets",
            torch.empty_like(source.terminal_offsets),
            persistent=False,
        )
        self.register_buffer(
            "settled_output",
            torch.empty(
                token_capacity,
                hidden,
                dtype=torch.bfloat16,
                device=device,
            ),
            persistent=False,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        condition_logits: torch.Tensor,
        condition_amplitudes: torch.Tensor,
    ) -> H3SparseFFNOutput:
        from dc_attention.hsand_nvfp4_sm120 import hsand_route_combine_into

        grouped = self.source.grouped_forward_into(
            hidden,
            condition_logits,
            condition_amplitudes,
            self.terminal_offsets,
        )
        tokens, route_count = grouped.routing.selected_experts.shape
        output = self.settled_output[:tokens]
        hsand_route_combine_into(
            grouped.grouped_output,
            grouped.routing.amplitudes,
            grouped.grouped_slots,
            self.inverse_positions[: tokens * route_count],
            output,
        )
        return H3SparseFFNOutput(
            output.reshape(grouped.output_shape), grouped.routing
        )


class ArtifactHumanSandH3MeasuredSwiGLU(
    ArtifactHumanSandH3InferenceSwiGLU
):
    """Forward-only settlement plus a compact per-route contribution tape."""

    def __init__(
        self,
        source: ArtifactHumanSandH3SparseSwiGLU,
        maximum_selected_rows: int,
    ) -> None:
        super().__init__(source, maximum_selected_rows)
        route_count = (
            source.router.shared_experts.numel() + source.router.routed_count
        )
        token_capacity = maximum_selected_rows // route_count
        self.register_buffer(
            "route_energy",
            torch.empty(
                token_capacity,
                route_count,
                dtype=torch.float32,
                device=source.gate_up_master.device,
            ),
            persistent=False,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        condition_logits: torch.Tensor,
        condition_amplitudes: torch.Tensor,
    ) -> H3SparseFFNOutput:
        from dc_attention.hsand_nvfp4_sm120 import (
            hsand_route_combine_measured_into,
        )

        grouped = self.source.grouped_forward_into(
            hidden,
            condition_logits,
            condition_amplitudes,
            self.terminal_offsets,
        )
        tokens, route_count = grouped.routing.selected_experts.shape
        output = self.settled_output[:tokens]
        hsand_route_combine_measured_into(
            grouped.grouped_output,
            grouped.routing.amplitudes,
            grouped.grouped_slots,
            self.inverse_positions[: tokens * route_count],
            output,
            self.route_energy[:tokens],
        )
        return H3SparseFFNOutput(
            output.reshape(grouped.output_shape), grouped.routing
        )


__all__ = [
    "ArtifactHumanSandH3InferenceSwiGLU",
    "ArtifactHumanSandH3MeasuredSwiGLU",
    "ArtifactHumanSandH3SparseSwiGLU",
    "H3HumanSandFFNArtifact",
    "H3HumanSandFFNBlockArtifact",
    "H3HumanSandCompiledStudent",
    "H3HumanSandProjectionMetric",
    "H3HumanSandProjectionPacker",
    "H3HumanSandSwiGLUOperands",
    "H3HumanSandGroupedForward",
    "construct_h3_humansand_ffn_artifact",
    "construct_h3_humansand_compiled_student",
    "construct_h3_humansand_packing_program",
    "measure_h3_humansand_projection",
]
