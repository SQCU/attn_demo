"""Measure the committed H3 HumanSand artifact through its deployment ABI.

The program intentionally exercises a sixteen-expert one-block fixture instead
of constructing the complete 50-block student.  The fixture preserves the
deployed two-shared-plus-top-6 route cardinality and H3's 5376-by-896 expert
geometry while bounding metric residency.  Its report distinguishes fixture
residency from the authoritative 160-routed-plus-two-shared architecture.
"""

from __future__ import annotations

import json
import time

import torch

from codec.minimax_h3_attention_compiler import (
    compile_h3_attention_support_homotopy,
    dense_attention_far_field_targets,
    h3_attention_flex_mask,
)
from codec.minimax_h3_humansand import (
    ArtifactHumanSandH3SparseSwiGLU,
    construct_h3_humansand_ffn_artifact,
)
from codec.minimax_h3_sparse_compiler import (
    H3AtomSignatures,
    H3CompiledRoutes,
    H3FFNCompilation,
    H3SparseFFNWeights,
    MINIMAX_H3_SPARSE_FFN_TOPOLOGY,
)
from src.dnn.modules.minimax_h3_sparse_ffn import reference_selected_h3_swiglu


def _attention_support_metrics(device: torch.device) -> tuple[dict, ...]:
    sequence = 256
    positions = torch.arange(sequence, device=device)
    distance = (positions[:, None] - positions[None, :]).abs()
    local = distance <= 8
    mandatory = torch.eye(sequence, dtype=torch.bool, device=device)
    probabilities = torch.softmax(
        torch.randn(2, 4, sequence, sequence, device=device),
        dim=-1,
    )
    homotopy = compile_h3_attention_support_homotopy(
        torch.tensor((0.0, 0.5, 1.0), device=device)
    )
    supports = tuple(
        dense_attention_far_field_targets(
            probabilities,
            local,
            mandatory,
            fraction,
        )
        for fraction in homotopy.retained_fractions
    )
    return tuple(
        {
            "retained_fraction": float(support.retained_fraction),
            "minimum_index_count": int(support.selected_counts.amin()),
            "mean_index_count": float(support.selected_counts.float().mean()),
            "maximum_index_count": int(support.selected_counts.amax()),
            "flex_mask_density": float(
                h3_attention_flex_mask(support).float().mean()
            ),
            "far_field_mass_regret": float(
                torch.where(
                    support.far_field_mass > 0,
                    1.0
                    - support.selected_mass
                    / support.far_field_mass.clamp_min(
                        torch.finfo(support.far_field_mass.dtype).tiny
                    ),
                    torch.zeros_like(support.far_field_mass),
                ).mean()
            ),
        }
        for support in supports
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
        "performance": {
            "latency_ms": latency_ms,
            "active_tflops": active_flops / (latency_ms * 1.0e9),
        },
        "attention_support_homotopy": _attention_support_metrics(device),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
