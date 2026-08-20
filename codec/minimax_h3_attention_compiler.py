"""Bidirectional local-plus-indexed attention targets for MiniMax-H3."""

from __future__ import annotations

from typing import NamedTuple

import torch

from codec.minimax_h3_affine_compiler import joint_affine_refit


class H3AttentionSupport(NamedTuple):
    """Construction-time local support and dense-teacher far-field labels."""

    local_mask: torch.Tensor
    far_field_utility: torch.Tensor
    selected_indices: torch.Tensor
    selected_utility: torch.Tensor
    selected_mass: torch.Tensor
    far_field_mass: torch.Tensor


class H3AttentionDistillation(NamedTuple):
    """Indexer and selected-attention shadow objectives."""

    indexer_cross_entropy: torch.Tensor
    selected_mass_regret: torch.Tensor
    output_error: torch.Tensor
    jvp_error: torch.Tensor


class H3AttentionProjectionRefit(NamedTuple):
    """AdaLN-free QKV/output projections fitted jointly on declared charts."""

    query_weight: torch.Tensor
    query_bias: torch.Tensor
    key_weight: torch.Tensor
    key_bias: torch.Tensor
    value_weight: torch.Tensor
    value_bias: torch.Tensor
    output_weight: torch.Tensor
    output_bias: torch.Tensor
    input_residual: torch.Tensor
    output_residual: torch.Tensor


def refit_adaln_free_attention_projections(
    student_normalized_inputs: torch.Tensor,
    teacher_normalized_inputs: torch.Tensor,
    student_attention_features: torch.Tensor,
    teacher_attention_features: torch.Tensor,
    condition_indices: torch.Tensor,
    family,
    attention,
) -> H3AttentionProjectionRefit:
    """Collapse exact attention charts into ordinary student projections.

    The student designs may already contain the embedding-boundary timestep
    carrier.  The returned residuals certify what cannot be transferred by
    the closed-form affine refit and therefore belongs to sparse warmup.
    """

    scale = 1.0 + family.scale_attention.index_select(0, condition_indices)
    shift = family.shift_attention.index_select(0, condition_indices)
    modulated = teacher_normalized_inputs * scale + shift
    query_target = torch.nn.functional.linear(modulated, attention.to_q.weight)
    key_target = torch.nn.functional.linear(modulated, attention.to_k.weight)
    value_target = torch.nn.functional.linear(modulated, attention.to_v.weight)
    qkv_target = torch.cat((query_target, key_target, value_target), dim=-1)
    qkv = joint_affine_refit(
        student_normalized_inputs,
        qkv_target,
    )
    query_width = query_target.shape[-1]
    key_width = key_target.shape[-1]
    value_width = value_target.shape[-1]
    query_weight, key_weight, value_weight = qkv.weight.split(
        (query_width, key_width, value_width),
        dim=0,
    )
    query_bias, key_bias, value_bias = qkv.bias.split(
        (query_width, key_width, value_width),
        dim=0,
    )

    output_linear = torch.nn.functional.linear(
        teacher_attention_features,
        attention.to_out[0].weight,
        attention.to_out[0].bias,
    )
    output_target = (
        family.gate_attention.index_select(0, condition_indices) * output_linear
    )
    output = joint_affine_refit(
        student_attention_features,
        output_target,
    )
    return H3AttentionProjectionRefit(
        query_weight,
        query_bias,
        key_weight,
        key_bias,
        value_weight,
        value_bias,
        output.weight,
        output.bias,
        qkv.residual,
        output.residual,
    )


def h3_bidirectional_local_mask(
    position_ids: torch.Tensor,
    modality_ids: torch.Tensor,
    modality_radii: torch.Tensor,
    cross_modal_support: torch.Tensor,
    mandatory_mask: torch.Tensor,
) -> torch.Tensor:
    """Construct topology-local support from H3's declared ``(t,h,w)`` rows."""

    delta = (
        position_ids[:, None, :].to(torch.int64)
        - position_ids[None, :, :].to(torch.int64)
    ).abs()
    radii = modality_radii.index_select(0, modality_ids)[:, None, :]
    geometric = (delta <= radii).all(dim=-1)
    modality_pairs = cross_modal_support[
        modality_ids[:, None],
        modality_ids[None, :],
    ]
    same_modality = modality_ids[:, None] == modality_ids[None, :]
    return mandatory_mask | (geometric & (same_modality | modality_pairs))


def dense_attention_far_field_targets(
    dense_probabilities: torch.Tensor,
    local_mask: torch.Tensor,
    mandatory_mask: torch.Tensor,
    index_topk: int,
) -> H3AttentionSupport:
    """Compile dense bidirectional attention into local support plus top-k labels."""

    utility = dense_probabilities.float().mean(dim=1)
    excluded = local_mask | mandatory_mask
    far_field_utility = utility.masked_fill(excluded[None, :, :], 0.0)
    selected_indices = torch.argsort(
        far_field_utility,
        dim=-1,
        descending=True,
        stable=True,
    )[..., :index_topk]
    selected_utility = far_field_utility.gather(-1, selected_indices)
    far_field_mass = far_field_utility.sum(dim=-1)
    selected_mass = selected_utility.sum(dim=-1)
    return H3AttentionSupport(
        local_mask,
        far_field_utility,
        selected_indices,
        selected_utility,
        selected_mass,
        far_field_mass,
    )


def h3_attention_shadow_objective(
    indexer_scores: torch.Tensor,
    selected_output: torch.Tensor,
    dense_output: torch.Tensor,
    selected_jvp: torch.Tensor,
    dense_jvp: torch.Tensor,
    support: H3AttentionSupport,
    output_projection: torch.Tensor,
    indexer_weight: torch.Tensor,
    output_weight: torch.Tensor,
    jvp_weight: torch.Tensor,
) -> H3AttentionDistillation:
    """Train the indexer and selected branch while dense attention is authoritative."""

    target_mass = support.far_field_utility.sum(dim=-1, keepdim=True).clamp_min(
        torch.finfo(support.far_field_utility.dtype).tiny
    )
    target_distribution = support.far_field_utility / target_mass
    indexer_cross_entropy = -(
        target_distribution * torch.log_softmax(indexer_scores.float(), dim=-1)
    ).sum(dim=-1).mean()
    selected_mass_regret = torch.where(
        support.far_field_mass > 0,
        1.0
        - support.selected_mass
        / support.far_field_mass.clamp_min(
            torch.finfo(support.far_field_mass.dtype).tiny
        ),
        torch.zeros_like(support.far_field_mass),
    ).mean()
    output_delta = (selected_output - dense_output) @ output_projection
    jvp_delta = torch.einsum(
        "...h,hr->...r",
        selected_jvp - dense_jvp,
        output_projection,
    )
    output_error = output_delta.float().square().mean()
    jvp_error = jvp_delta.float().square().mean()
    return H3AttentionDistillation(
        indexer_weight * indexer_cross_entropy,
        selected_mass_regret,
        output_weight * output_error,
        jvp_weight * jvp_error,
    )


__all__ = [
    "H3AttentionDistillation",
    "H3AttentionProjectionRefit",
    "H3AttentionSupport",
    "dense_attention_far_field_targets",
    "h3_attention_shadow_objective",
    "h3_bidirectional_local_mask",
    "refit_adaln_free_attention_projections",
]
