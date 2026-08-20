"""Analytical dense-H3-to-fine-grained-MoE FFN compiler.

This module implements the function-preserving birth and the first
condition-spectral route assignment.  It operates on extracted teacher
tensors, never on parameter names or a live Diffusers module.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from codec.minimax_h3_teacher import H3AdaLNFamily, H3TeacherFFN


def _combined_expert_count(variable_count: int, shared_count: int) -> int:
    return variable_count + shared_count


class H3SparseFFNTopology(NamedTuple):
    """The one admitted H3 fine-grained MoE geometry."""

    hidden_width: int
    teacher_width: int
    expert_width: int
    routed_expert_count: int
    shared_expert_count: int
    routed_per_token: int

    @property
    def total_expert_count(self) -> int:
        return _combined_expert_count(
            self.routed_expert_count,
            self.shared_expert_count,
        )

    @property
    def active_expert_count(self) -> int:
        return _combined_expert_count(
            self.routed_per_token,
            self.shared_expert_count,
        )

    @property
    def projection_parameters_per_expert(self) -> int:
        return 3 * self.hidden_width * self.expert_width

    @property
    def resident_projection_parameters_per_block(self) -> int:
        return self.total_expert_count * self.projection_parameters_per_expert

    @property
    def active_projection_parameters_per_block(self) -> int:
        return self.active_expert_count * self.projection_parameters_per_expert


MINIMAX_H3_SPARSE_FFN_TOPOLOGY = H3SparseFFNTopology(
    hidden_width=5_376,
    teacher_width=14_336,
    expert_width=896,
    routed_expert_count=160,
    shared_expert_count=2,
    routed_per_token=6,
)


class H3AtomSignatures(NamedTuple):
    """Down-aware value and tangent energy of every teacher SwiGLU atom."""

    value_energy: torch.Tensor
    jvp_energy: torch.Tensor
    combined: torch.Tensor


class H3SparseFFNWeights(NamedTuple):
    """Expert-major tensors consumed by the sparse SwiGLU execution ABI."""

    gate: torch.Tensor
    up: torch.Tensor
    gate_bias: torch.Tensor
    up_bias: torch.Tensor
    down: torch.Tensor
    atom_order: torch.Tensor
    routed_copies_per_atom: int


class H3CompiledRoutes(NamedTuple):
    """Fixed-width condition routes with independent, unnormalized amplitudes."""

    shared_experts: torch.Tensor
    routed_candidates: torch.Tensor
    routed_experts: torch.Tensor
    selected_experts: torch.Tensor
    amplitudes: torch.Tensor
    utility: torch.Tensor


class H3FFNCompilation(NamedTuple):
    """One block's analytical birth and permanently sparse route schedule."""

    anchor_weights: H3SparseFFNWeights
    weights: H3SparseFFNWeights
    signatures: H3AtomSignatures
    routes: H3CompiledRoutes


class H3SelectedDesign(NamedTuple):
    """One chart-local dense design over only its bounded expert union."""

    values: torch.Tensor
    active_experts: torch.Tensor


class H3DownRefit(NamedTuple):
    """Jointly fitted output chunk for one bounded expert union."""

    active_experts: torch.Tensor
    down: torch.Tensor


def _silu_derivative(value: torch.Tensor) -> torch.Tensor:
    sigmoid = torch.sigmoid(value)
    return sigmoid * (1.0 + value * (1.0 - sigmoid))


def h3_swiglu_atom_signatures(
    normalized_probes: torch.Tensor,
    jvp_directions: torch.Tensor,
    family: H3AdaLNFamily,
    ffn: H3TeacherFFN,
    output_projection: torch.Tensor,
    value_weight: torch.Tensor,
    jvp_weight: torch.Tensor,
) -> H3AtomSignatures:
    """Measure each nonlinear atom over the complete condition base.

    ``normalized_probes`` is ``[conditions, probes, hidden]`` and
    ``jvp_directions`` is ``[conditions, probes, directions, hidden]``.
    The output projector keeps contribution calculations in a retained
    residual/J space instead of materializing a hidden-by-hidden operator.
    """

    input_scale = 1.0 + family.scale_ffn
    modulated = (
        normalized_probes * input_scale[:, None, :]
        + family.shift_ffn[:, None, :]
    )
    gate = torch.einsum("cph,jh->cpj", modulated, ffn.gate_weight)
    up = torch.einsum("cph,jh->cpj", modulated, ffn.up_weight)
    activated = torch.nn.functional.silu(gate) * up

    gated_down_projection = torch.einsum(
        "ch,hj,hr->cjr",
        family.gate_ffn,
        ffn.down_weight,
        output_projection,
    )
    output_energy = gated_down_projection.square().sum(dim=-1)
    value_energy = activated.square().mean(dim=1) * output_energy

    modulated_directions = jvp_directions * input_scale[:, None, None, :]
    gate_jvp = torch.einsum(
        "cpqh,jh->cpqj",
        modulated_directions,
        ffn.gate_weight,
    )
    up_jvp = torch.einsum(
        "cpqh,jh->cpqj",
        modulated_directions,
        ffn.up_weight,
    )
    activation_jvp = (
        _silu_derivative(gate)[:, :, None, :] * gate_jvp * up[:, :, None, :]
        + torch.nn.functional.silu(gate)[:, :, None, :] * up_jvp
    )
    jvp_energy = activation_jvp.square().mean(dim=(1, 2)) * output_energy
    combined = value_weight * value_energy + jvp_weight * jvp_energy
    return H3AtomSignatures(value_energy, jvp_energy, combined)


def spectral_balanced_atom_order(
    signatures: H3AtomSignatures,
    retained_modes: int,
) -> torch.Tensor:
    """Order atoms by their leading condition-varying spectral coordinate."""

    atom_fields = signatures.combined.transpose(0, 1)
    centered = atom_fields - atom_fields.mean(dim=0, keepdim=True)
    scale = centered.square().mean(dim=0, keepdim=True).clamp_min(
        torch.finfo(centered.dtype).tiny
    ).sqrt()
    standardized = centered / scale
    _, _, right = torch.linalg.svd(standardized, full_matrices=False)
    mode_count = min(retained_modes, right.shape[0])
    modes = right[:mode_count].transpose(0, 1)
    embedding = standardized @ modes
    mode_scale = torch.pow(
        torch.tensor(0.25, device=embedding.device, dtype=embedding.dtype),
        torch.arange(mode_count, device=embedding.device, dtype=embedding.dtype),
    )
    ordering_coordinate = embedding @ mode_scale
    return torch.argsort(ordering_coordinate, stable=True)


def partition_of_unity_swiglu_birth(
    ffn: H3TeacherFFN,
    atom_order: torch.Tensor,
    topology: H3SparseFFNTopology,
    shared_atom_blocks: torch.Tensor,
) -> H3SparseFFNWeights:
    """Create the routed bank and isolated shared expert-equivalents.

    The 160 routed experts form ten copies of the teacher's sixteen width-896
    atom blocks.  Each isolated shared block is an eleventh copy of its source
    block.  Down columns are divided by ten or eleven accordingly, so summing
    the complete analytical parameterization reproduces the dense FFN.  That
    identity is a compiler fact; the executable route is always two shared
    plus six routed experts.
    """

    teacher_width = ffn.gate_weight.shape[0]
    experts_per_copy = teacher_width // topology.expert_width
    routed_copies_per_atom = topology.routed_expert_count // experts_per_copy
    ordered_gate = ffn.gate_weight.index_select(0, atom_order).reshape(
        experts_per_copy,
        topology.expert_width,
        -1,
    )
    ordered_up = ffn.up_weight.index_select(0, atom_order).reshape(
        experts_per_copy,
        topology.expert_width,
        -1,
    )
    ordered_down = ffn.down_weight.index_select(1, atom_order).reshape(
        ffn.down_weight.shape[0],
        experts_per_copy,
        topology.expert_width,
    ).permute(1, 0, 2)
    shared_membership = torch.nn.functional.one_hot(
        shared_atom_blocks,
        num_classes=experts_per_copy,
    ).sum(dim=0).to(ordered_down.dtype)
    split_count = routed_copies_per_atom + shared_membership
    routed_gate = ordered_gate.repeat(routed_copies_per_atom, 1, 1)
    routed_up = ordered_up.repeat(routed_copies_per_atom, 1, 1)
    routed_down = (
        ordered_down[None, :, :, :] / split_count[None, :, None, None]
    ).expand(routed_copies_per_atom, -1, -1, -1).reshape(
        topology.routed_expert_count,
        ordered_down.shape[1],
        topology.expert_width,
    )
    shared_gate = ordered_gate.index_select(0, shared_atom_blocks)
    shared_up = ordered_up.index_select(0, shared_atom_blocks)
    shared_down = ordered_down.index_select(0, shared_atom_blocks) / (
        routed_copies_per_atom + 1
    )
    return H3SparseFFNWeights(
        gate=torch.cat((routed_gate, shared_gate), dim=0),
        up=torch.cat((routed_up, shared_up), dim=0),
        gate_bias=torch.zeros(
            topology.total_expert_count,
            topology.expert_width,
            device=ffn.gate_weight.device,
            dtype=ffn.gate_weight.dtype,
        ),
        up_bias=torch.zeros(
            topology.total_expert_count,
            topology.expert_width,
            device=ffn.up_weight.device,
            dtype=ffn.up_weight.dtype,
        ),
        down=torch.cat((routed_down, shared_down), dim=0),
        atom_order=atom_order,
        routed_copies_per_atom=routed_copies_per_atom,
    )


def transplant_adaln_chart_centers(
    anchor: H3SparseFFNWeights,
    family: H3AdaLNFamily,
    expert_conditions: torch.Tensor,
) -> H3SparseFFNWeights:
    """Fold each chart center's input affine map and output gate into experts."""

    input_scale = 1.0 + family.scale_ffn.index_select(0, expert_conditions)
    input_shift = family.shift_ffn.index_select(0, expert_conditions)
    output_gate = family.gate_ffn.index_select(0, expert_conditions)
    gate = anchor.gate * input_scale[:, None, :]
    up = anchor.up * input_scale[:, None, :]
    gate_bias = torch.einsum("ewh,eh->ew", anchor.gate, input_shift)
    up_bias = torch.einsum("ewh,eh->ew", anchor.up, input_shift)
    down = anchor.down * output_gate[:, :, None]
    return H3SparseFFNWeights(
        gate,
        up,
        gate_bias,
        up_bias,
        down,
        anchor.atom_order,
        anchor.routed_copies_per_atom,
    )


def persistent_shared_atom_blocks(
    signatures: H3AtomSignatures,
    atom_order: torch.Tensor,
    topology: H3SparseFFNTopology,
) -> torch.Tensor:
    """Select shared source blocks by worst-condition retained energy."""

    ordered = signatures.combined.index_select(1, atom_order).reshape(
        signatures.combined.shape[0],
        topology.teacher_width // topology.expert_width,
        topology.expert_width,
    )
    persistent = ordered.sum(dim=-1).amin(dim=0)
    return torch.argsort(persistent, descending=True, stable=True)[
        : topology.shared_expert_count
    ]


def compile_condition_routes(
    signatures: H3AtomSignatures,
    weights: H3SparseFFNWeights,
    condition_coordinate: torch.Tensor,
    topology: H3SparseFFNTopology,
    shared_atom_blocks: torch.Tensor,
    variant_locality_weight: torch.Tensor,
) -> H3CompiledRoutes:
    """Initialize shared and routed referents from condition-local utility."""

    _, _, expert_width = weights.down.shape
    experts_per_copy = topology.teacher_width // topology.expert_width
    ordered = signatures.combined.index_select(1, weights.atom_order)
    base_utility = ordered.reshape(
        ordered.shape[0],
        experts_per_copy,
        expert_width,
    ).sum(dim=-1)
    routed_utility = base_utility.repeat(1, weights.routed_copies_per_atom)

    coordinate_min = condition_coordinate.amin()
    coordinate_span = (condition_coordinate.amax() - coordinate_min).clamp_min(
        torch.finfo(condition_coordinate.dtype).tiny
    )
    normalized_coordinate = (condition_coordinate - coordinate_min) / coordinate_span
    variant_centers = torch.linspace(
        0.0,
        1.0,
        weights.routed_copies_per_atom,
        device=condition_coordinate.device,
        dtype=condition_coordinate.dtype,
    )
    locality = 1.0 - (
        normalized_coordinate[:, None] - variant_centers[None, :]
    ).abs()
    locality = locality.clamp_min(0.0).repeat_interleave(experts_per_copy, dim=1)
    routed_utility = routed_utility + variant_locality_weight * locality
    shared_utility = base_utility.index_select(1, shared_atom_blocks)
    utility = torch.cat((routed_utility, shared_utility), dim=1)
    shared_experts = torch.arange(
        topology.routed_expert_count,
        topology.total_expert_count,
        device=utility.device,
        dtype=torch.int64,
    )
    routed_candidates = torch.arange(
        topology.routed_expert_count,
        device=utility.device,
        dtype=torch.int64,
    )
    routed_experts = torch.argsort(
        routed_utility,
        dim=1,
        descending=True,
        stable=True,
    )[:, : topology.routed_per_token]
    selected_experts = torch.cat(
        (
            shared_experts[None, :].expand(utility.shape[0], -1),
            routed_experts,
        ),
        dim=1,
    )
    amplitudes = torch.ones(
        utility.shape,
        device=utility.device,
        dtype=utility.dtype,
    )
    return H3CompiledRoutes(
        shared_experts,
        routed_candidates,
        routed_experts,
        selected_experts,
        amplitudes,
        utility,
    )


def selected_expert_design(
    hidden: torch.Tensor,
    selected_experts: torch.Tensor,
    amplitudes: torch.Tensor,
    weights: H3SparseFFNWeights,
) -> H3SelectedDesign:
    """Build the linear design used to jointly refit expert down projections."""

    gate_weight = weights.gate.index_select(0, selected_experts.reshape(-1)).reshape(
        *selected_experts.shape,
        weights.gate.shape[1],
        weights.gate.shape[2],
    )
    up_weight = weights.up.index_select(0, selected_experts.reshape(-1)).reshape_as(
        gate_weight
    )
    gate = torch.einsum("nh,nkwh->nkw", hidden, gate_weight)
    up = torch.einsum("nh,nkwh->nkw", hidden, up_weight)
    selected_gate_bias = weights.gate_bias.index_select(
        0,
        selected_experts.reshape(-1),
    ).reshape(*selected_experts.shape, weights.gate.shape[1])
    selected_up_bias = weights.up_bias.index_select(
        0,
        selected_experts.reshape(-1),
    ).reshape_as(selected_gate_bias)
    gate = gate + selected_gate_bias
    up = up + selected_up_bias
    features = torch.nn.functional.silu(gate) * up * amplitudes[:, :, None]
    active_experts, local_experts = torch.unique(
        selected_experts,
        sorted=True,
        return_inverse=True,
    )
    one_hot = torch.nn.functional.one_hot(
        local_experts,
        num_classes=active_experts.shape[0],
    ).to(features.dtype)
    values = torch.einsum("nke,nkw->new", one_hot, features).reshape(
        hidden.shape[0],
        -1,
    )
    return H3SelectedDesign(values, active_experts)


def joint_refit_expert_down_chunk(
    hidden: torch.Tensor,
    selected_experts: torch.Tensor,
    amplitudes: torch.Tensor,
    target_output_chunk: torch.Tensor,
    weights: H3SparseFFNWeights,
    ridge: torch.Tensor,
) -> H3DownRefit:
    """Globally refit one output chunk for every selected expert at once."""

    design = selected_expert_design(hidden, selected_experts, amplitudes, weights)
    gram = design.values.transpose(0, 1) @ design.values
    cross = design.values.transpose(0, 1) @ target_output_chunk
    regularized = gram + ridge * torch.eye(
        gram.shape[0],
        device=gram.device,
        dtype=gram.dtype,
    )
    solution = torch.linalg.solve(regularized, cross)
    down = solution.reshape(
        design.active_experts.shape[0],
        weights.gate.shape[1],
        target_output_chunk.shape[1],
    ).permute(0, 2, 1)
    return H3DownRefit(design.active_experts, down)


def compile_h3_sparse_ffn(
    normalized_probes: torch.Tensor,
    jvp_directions: torch.Tensor,
    family: H3AdaLNFamily,
    ffn: H3TeacherFFN,
    output_projection: torch.Tensor,
    condition_coordinate: torch.Tensor,
    topology: H3SparseFFNTopology,
    retained_modes: int,
    value_weight: torch.Tensor,
    jvp_weight: torch.Tensor,
    variant_locality_weight: torch.Tensor,
) -> H3FFNCompilation:
    """Compile one teacher FFN into an exact birth and sparse route prior."""

    signatures = h3_swiglu_atom_signatures(
        normalized_probes,
        jvp_directions,
        family,
        ffn,
        output_projection,
        value_weight,
        jvp_weight,
    )
    order = spectral_balanced_atom_order(signatures, retained_modes)
    shared_atom_blocks = persistent_shared_atom_blocks(signatures, order, topology)
    anchor_weights = partition_of_unity_swiglu_birth(
        ffn,
        order,
        topology,
        shared_atom_blocks,
    )
    routes = compile_condition_routes(
        signatures,
        anchor_weights,
        condition_coordinate,
        topology,
        shared_atom_blocks,
        variant_locality_weight,
    )
    experts_per_copy = topology.teacher_width // topology.expert_width
    variant_centers = torch.linspace(
        condition_coordinate.amin(),
        condition_coordinate.amax(),
        anchor_weights.routed_copies_per_atom,
        device=condition_coordinate.device,
        dtype=condition_coordinate.dtype,
    )
    variant_conditions = (
        variant_centers[:, None] - condition_coordinate[None, :]
    ).abs().argsort(dim=1, stable=True)[:, 0]
    routed_conditions = variant_conditions.repeat_interleave(experts_per_copy)
    shared_condition = (
        condition_coordinate - condition_coordinate.mean()
    ).abs().argsort(stable=True)[0]
    shared_conditions = shared_condition.expand(topology.shared_expert_count)
    expert_conditions = torch.cat((routed_conditions, shared_conditions))
    weights = transplant_adaln_chart_centers(
        anchor_weights,
        family,
        expert_conditions,
    )
    return H3FFNCompilation(
        anchor_weights,
        weights,
        signatures,
        routes,
    )


__all__ = [
    "H3AtomSignatures",
    "H3CompiledRoutes",
    "H3FFNCompilation",
    "H3DownRefit",
    "H3SelectedDesign",
    "H3SparseFFNWeights",
    "H3SparseFFNTopology",
    "MINIMAX_H3_SPARSE_FFN_TOPOLOGY",
    "compile_condition_routes",
    "compile_h3_sparse_ffn",
    "h3_swiglu_atom_signatures",
    "joint_refit_expert_down_chunk",
    "partition_of_unity_swiglu_birth",
    "persistent_shared_atom_blocks",
    "selected_expert_design",
    "spectral_balanced_atom_order",
    "transplant_adaln_chart_centers",
]
