"""Measure the committed H3 HumanSand artifact through its deployment ABI.

The program intentionally exercises one H3-width expert bank instead of
constructing the complete 50-block student.  It measures both physical weight
charts, the selected-expert SwiGLU forward, its native backward, and the whole
module latency while retaining H3's 5376-by-896 fine-grained expert geometry.
"""

from __future__ import annotations

import json
import time

import torch

from codec.minimax_h3_humansand import (
    ArtifactHumanSandH3SparseSwiGLU,
    construct_h3_humansand_ffn_artifact,
)
from codec.minimax_h3_sparse_compiler import (
    H3AtomSignatures,
    H3CompiledRoutes,
    H3FFNCompilation,
    H3SparseFFNWeights,
)
from src.dnn.modules.minimax_h3_sparse_ffn import reference_selected_h3_swiglu


def _h3_block(device: torch.device) -> H3FFNCompilation:
    experts = 8
    hidden = 5_376
    width = 896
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
    shared = torch.tensor((0, 1), dtype=torch.int64, device=device)
    routed_candidates = torch.arange(2, experts, dtype=torch.int64, device=device)
    routed_experts = torch.tensor(((2, 3),), dtype=torch.int64, device=device)
    selected = torch.cat((shared, routed_experts[0]))[None, :]
    routes = H3CompiledRoutes(
        shared,
        routed_candidates,
        routed_experts,
        selected,
        torch.ones_like(selected, dtype=torch.float32),
        torch.empty(0, device=device),
    )
    return H3FFNCompilation(weights, weights, signatures, routes, torch.ones((), device=device))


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
        maximum_routed_rows=tokens * 4,
    )
    hidden = torch.randn(tokens, 5_376, device=device, requires_grad=True)
    logits = torch.zeros(tokens, 8, device=device)
    logits[:, 2] = 2.0
    logits[:, 3] = 1.0
    amplitudes = torch.ones(tokens, 8, device=device)

    native = module(hidden, logits, amplitudes)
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
    latency_ms = _elapsed_milliseconds(
        lambda: module(hidden.detach(), logits, amplitudes).hidden,
        20,
    )
    route_count = int(native.routing.selected_experts.shape[1])
    active_flops = 6 * tokens * route_count * 5_376 * 896
    projection_metrics = tuple(
        {
            "forward_relative_mse": float(metric.forward_relative_mse),
            "transpose_relative_mse": float(metric.transpose_relative_mse),
            "forward_max_abs": float(metric.forward_max_abs),
            "transpose_max_abs": float(metric.transpose_max_abs),
            "forward_route4_fraction": float(metric.forward_route4_fraction),
            "transpose_route4_fraction": float(metric.transpose_route4_fraction),
        }
        for metric in artifact.metrics
    )
    report = {
        "environment": {
            "device": torch.cuda.get_device_name(device),
            "capability": torch.cuda.get_device_capability(device),
            "torch": torch.__version__,
        },
        "geometry": {
            "experts": 8,
            "active_experts_per_token": route_count,
            "tokens": tokens,
            "hidden": 5_376,
            "expert_width": 896,
        },
        "packing": {
            "seconds": pack_seconds,
            "projections": projection_metrics,
        },
        "numerics": {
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
        },
        "performance": {
            "latency_ms": latency_ms,
            "active_tflops": active_flops / (latency_ms * 1.0e9),
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
