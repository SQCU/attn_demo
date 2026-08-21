"""Measure the committed H3 HumanSand artifact through its deployment ABI.

The program intentionally exercises a sixteen-expert one-block fixture instead
of constructing the complete 50-block student.  The fixture preserves the
deployed two-shared-plus-top-6 route cardinality and H3's 5376-by-896 expert
geometry while bounding metric residency.  Its report distinguishes fixture
residency from the authoritative 160-routed-plus-two-shared architecture.
"""

from __future__ import annotations

import json
import math
import time

import torch

from codec.minimax_h3_attention_compiler import (
    compile_h3_attention_support_homotopy,
)
from codec.minimax_h3_humansand import (
    ArtifactHumanSandH3InferenceSwiGLU,
    ArtifactHumanSandH3MeasuredSwiGLU,
    ArtifactHumanSandH3SparseSwiGLU,
    construct_h3_humansand_ffn_artifact,
)
from codec.minimax_h3_measurement import (
    allocate_h3_canonical_measurement_workspace,
    capture_h3_canonical_measurement,
    construct_h3_canonical_measurement_program,
    execute_h3_canonical_measurement,
)
from codec.minimax_h3_sparse_compiler import (
    H3AtomSignatures,
    H3CompiledRoutes,
    H3FFNCompilation,
    H3SparseFFNWeights,
    MINIMAX_H3_SPARSE_FFN_TOPOLOGY,
)
from src.dnn.modules.minimax_h3_sparse_ffn import reference_selected_h3_swiglu


def _attention_support_schedule(device: torch.device) -> tuple[dict, ...]:
    """Publish the authored homotopy without constructing a dense S-by-S field."""

    homotopy = compile_h3_attention_support_homotopy(
        torch.tensor((0.0, 0.5, 1.0), device=device)
    )
    return tuple(
        {
            "retained_fraction": float(fraction),
            "measurement": "native measured indexer sparse tape",
        }
        for fraction in homotopy.retained_fractions
    )


def _h3_block(device: torch.device) -> H3FFNCompilation:
    topology = MINIMAX_H3_SPARSE_FFN_TOPOLOGY
    routed_experts = 14
    experts = routed_experts + topology.shared_expert_count
    hidden = topology.hidden_width
    width = topology.expert_width
    gate = torch.randn(experts, width, hidden, device=device) * hidden**-0.5
    up = torch.randn(experts, width, hidden, device=device) * hidden**-0.5
    down = torch.randn(experts, hidden, width, device=device) * width**-0.5
    gate_bias = torch.randn(experts, width, device=device) * 0.01
    up_bias = torch.randn(experts, width, device=device) * 0.01
    atom_order = torch.arange(experts * width, dtype=torch.int64, device=device)
    weights = H3SparseFFNWeights(
        gate,
        up,
        gate_bias,
        up_bias,
        down,
        atom_order,
        1,
    )
    signatures = H3AtomSignatures(
        torch.empty(0, device=device),
        torch.empty(0, device=device),
        torch.empty(0, device=device),
    )
    shared = torch.arange(
        routed_experts,
        experts,
        dtype=torch.int64,
        device=device,
    )
    routed_candidates = torch.arange(
        routed_experts,
        dtype=torch.int64,
        device=device,
    )
    selected_routed = torch.arange(
        topology.routed_per_token,
        dtype=torch.int64,
        device=device,
    )[None, :]
    selected = torch.cat((shared, selected_routed[0]))[None, :]
    routes = H3CompiledRoutes(
        shared,
        routed_candidates,
        selected_routed,
        selected,
        torch.ones_like(selected, dtype=torch.float32),
        torch.empty(0, device=device),
    )
    return H3FFNCompilation(weights, weights, signatures, routes)


def _elapsed_milliseconds(call, repetitions: int) -> float:
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repetitions):
        call()
    end.record()
    torch.cuda.synchronize()
    return float(begin.elapsed_time(end)) / repetitions


def _captured_milliseconds(call, repetitions: int) -> float:
    """Capture one already-constructed static call and time graph replay."""

    for _ in range(2):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        call()
    graph.replay()
    torch.cuda.synchronize()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repetitions):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return float(begin.elapsed_time(end)) / repetitions


def _deployed_architecture_metrics() -> dict:
    topology = MINIMAX_H3_SPARSE_FFN_TOPOLOGY
    return {
        "routed_experts": topology.routed_expert_count,
        "shared_expert_equivalents": topology.shared_expert_count,
        "routed_experts_per_token": topology.routed_per_token,
        "active_expert_equivalents_per_token": topology.expert_counts.active,
        "hidden": topology.hidden_width,
        "expert_width": topology.expert_width,
        "resident_ffn_projection_parameters_50_blocks": (
            50 * topology.projection_parameter_counts.resident_per_block
        ),
        "active_ffn_projection_parameters_50_blocks": (
            50 * topology.projection_parameter_counts.active_per_block
        ),
    }


def _projection_metrics(artifact) -> tuple[dict, ...]:
    return tuple(
        {
            "forward_relative_mse": float(metric.forward_relative_mse),
            "transpose_relative_mse": float(metric.transpose_relative_mse),
            "forward_max_abs": float(metric.forward_max_abs),
            "transpose_max_abs": float(metric.transpose_max_abs),
            "four_over_six_forward_four_range_fraction": float(
                metric.forward_four_range_fraction
            ),
            "four_over_six_transpose_four_range_fraction": float(
                metric.transpose_four_range_fraction
            ),
        }
        for metric in artifact.metrics
    )


def _numerical_metrics(
    output_delta: torch.Tensor,
    reference: torch.Tensor,
    hidden_gradient_cosine: torch.Tensor,
    module: ArtifactHumanSandH3SparseSwiGLU,
) -> dict:
    return {
        "output_relative_mse": float(
            (
                output_delta.square().mean()
                / reference.float().square().mean().clamp_min(
                    torch.finfo(torch.float32).tiny
                )
            ).detach()
        ),
        "output_max_abs": float(output_delta.abs().amax().detach()),
        "hidden_gradient_cosine": float(hidden_gradient_cosine.detach()),
        "gate_up_gradient_norm": float(module.gate_up_master.grad.norm()),
        "down_gradient_norm": float(module.down_master.grad.norm()),
        "bias_gradient_norm": float(module.gate_up_bias.grad.norm()),
    }


def main() -> None:
    torch.manual_seed(20260820)
    device = torch.device("cuda:0")
    tokens = 8
    block = _h3_block(device)
    pack_started = time.perf_counter()
    artifact = construct_h3_humansand_ffn_artifact((block,), ())
    pack_seconds = time.perf_counter() - pack_started
    module = ArtifactHumanSandH3SparseSwiGLU(
        block,
        artifact.main[0],
        token_rank=16,
        maximum_selected_rows=(
            tokens * MINIMAX_H3_SPARSE_FFN_TOPOLOGY.expert_counts.active
        ),
    )
    hidden = torch.randn(tokens, 5_376, device=device, requires_grad=True)
    logits = torch.zeros(tokens, 16, device=device)
    logits[:, : MINIMAX_H3_SPARSE_FFN_TOPOLOGY.routed_per_token] = torch.arange(
        MINIMAX_H3_SPARSE_FFN_TOPOLOGY.routed_per_token,
        0,
        -1,
        device=device,
    )
    amplitudes = torch.ones(tokens, 16, device=device)
    inference_module = ArtifactHumanSandH3InferenceSwiGLU(
        module,
        tokens * MINIMAX_H3_SPARSE_FFN_TOPOLOGY.expert_counts.active,
    )
    measured_module = ArtifactHumanSandH3MeasuredSwiGLU(
        module,
        tokens * MINIMAX_H3_SPARSE_FFN_TOPOLOGY.expert_counts.active,
    )

    native = module(hidden, logits, amplitudes)
    with torch.no_grad():
        inference = inference_module(hidden, logits, amplitudes)
        measured = measured_module(hidden, logits, amplitudes)
    reference_hidden = hidden.detach().clone().requires_grad_(True)
    reference_routing = module.router(reference_hidden, logits, amplitudes)
    reference = reference_selected_h3_swiglu(
        reference_hidden,
        reference_routing.selected_experts,
        reference_routing.amplitudes,
        block.weights.gate,
        block.weights.up,
        block.weights.gate_bias,
        block.weights.up_bias,
        block.weights.down,
    )
    output_delta = native.hidden.float() - reference.float()
    native.hidden.float().square().mean().backward()
    reference.float().square().mean().backward()
    hidden_gradient_cosine = torch.nn.functional.cosine_similarity(
        hidden.grad.flatten().float(),
        reference_hidden.grad.flatten().float(),
        dim=0,
    )
    training_latency_ms = _elapsed_milliseconds(
        lambda: module(hidden.detach(), logits, amplitudes).hidden,
        20,
    )
    inference_latency_ms = _captured_milliseconds(
        lambda: inference_module(hidden.detach(), logits, amplitudes).hidden,
        20,
    )
    measured_latency_ms = _captured_milliseconds(
        lambda: measured_module(hidden.detach(), logits, amplitudes).hidden,
        20,
    )

    metric_sqrt = torch.full(
        (hidden.shape[1],),
        1.0 / math.sqrt(hidden.shape[1]),
        dtype=torch.float32,
        device=device,
    )
    metric_program = construct_h3_canonical_measurement_program(
        metric_sqrt,
        64,
        20260820,
    )
    metric_workspace = allocate_h3_canonical_measurement_workspace(
        hidden,
        point_capacity=tokens,
        output_width=hidden.shape[1],
        sketch_width=64,
    )
    zero = torch.zeros_like(reference, dtype=torch.float32)
    unit = torch.ones_like(reference, dtype=torch.float32)
    paired = execute_h3_canonical_measurement(
        zero,
        unit,
        reference.detach(),
        zero,
        unit,
        measured.hidden.detach(),
        metric_program,
        metric_workspace,
    )
    capture_h3_canonical_measurement(
        zero,
        unit,
        reference.detach(),
        zero,
        unit,
        measured.hidden.detach(),
        metric_program,
        metric_workspace,
    )
    metric_latency_ms = _elapsed_milliseconds(
        metric_workspace.executable.graph.replay,
        100,
    )
    route_count = int(native.routing.selected_experts.shape[1])
    active_flops = (
        6
        * tokens
        * route_count
        * MINIMAX_H3_SPARSE_FFN_TOPOLOGY.hidden_width
        * MINIMAX_H3_SPARSE_FFN_TOPOLOGY.expert_width
    )
    report = {
        "environment": {
            "device": torch.cuda.get_device_name(device),
            "capability": torch.cuda.get_device_capability(device),
            "torch": torch.__version__,
        },
        "deployed_architecture": _deployed_architecture_metrics(),
        "measurement_fixture": {
            "resident_experts": 16,
            "active_experts_per_token": route_count,
            "tokens": tokens,
        },
        "packing": {
            "seconds": pack_seconds,
            "projections": _projection_metrics(artifact),
        },
        "numerics": _numerical_metrics(
            output_delta,
            reference,
            hidden_gradient_cosine,
            module,
        ),
        "fused_settlement": {
            "ordinary_max_abs_from_training_settlement": float(
                (inference.hidden.float() - native.hidden.float())
                .abs()
                .amax()
                .detach()
            ),
            "measured_max_abs_from_training_settlement": float(
                (measured.hidden.float() - native.hidden.float())
                .abs()
                .amax()
                .detach()
            ),
            "route_energy_mean": float(
                measured_module.route_energy[:tokens].mean()
            ),
            "dense_router_logits_retained": "logits" in native.routing._fields,
        },
        "common_output_frame": {
            "sketch_width": paired.teacher_sketch.shape[1],
            "tape_bytes": (
                paired.teacher_sketch.numel() * paired.teacher_sketch.element_size()
                + paired.student_sketch.numel() * paired.student_sketch.element_size()
                + paired.moments.numel() * paired.moments.element_size()
            ),
            "mean_squared_pair_error": float(paired.moments[:, 0].mean()),
            "graph_latency_ms": metric_latency_ms,
        },
        "performance": {
            "training_settlement_latency_ms": training_latency_ms,
            "fused_inference_graph_latency_ms": inference_latency_ms,
            "fused_measured_graph_latency_ms": measured_latency_ms,
            "active_tflops": active_flops / (inference_latency_ms * 1.0e9),
        },
        "attention_indexer_homotopy": _attention_support_schedule(device),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
