"""Construction-scheduled composition of the MiniMax-H3 sparse trainer."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import NamedTuple

import torch

from codec.minimax_h3_attention_compiler import (
    H3AttentionProjectionRefit,
    refit_adaln_free_attention_projections,
)
from codec.minimax_h3_btrm import (
    H3BTRMArchive,
    H3BTRMHeadUpdate,
    H3BTRMObjectives,
    H3MaskedTrajectoryProgram,
    H3MaskedTrajectoryRollout,
    LinearH3BTRMHeads,
    online_h3_btrm_objectives,
    online_newton_btrm_head_step,
    run_masked_h3_trajectory,
)
from codec.minimax_h3_output_compiler import (
    H3OutputProjectionRefit,
    refit_adaln_free_output_heads,
)
from codec.minimax_h3_sparse_compiler import H3FFNCompilation, compile_h3_sparse_ffn
from codec.minimax_h3_task import H3TaskProgram
from codec.minimax_h3_teacher import (
    H3AdaLNFamily,
    evaluate_h3_adaln_family,
    extract_diffusers_h3_block,
    extract_diffusers_h3_ffn,
    identity_h3_adaln_family,
)
from codec.minimax_h3_warmup import (
    H3FactorizedRoleState,
    H3FactorizedRoleStep,
    H3PackedMasterUpdate,
    apply_h3_master_update,
    factorized_h3_role_step,
    lift_retained_matrix_direction,
)
from src.dnn.modules import (
    AdaLNFreeH3SparseBlock,
    AdaLNFreeSparseH3Denoiser,
    CompiledH3SparseSwiGLU,
    CompiledH3BidirectionalSparseAttention,
    H3ConditionExpertRouter,
    H3FourierTimestepCarrier,
    SparseH3TokenRefiner,
)


class H3CompilerBlockOperands(NamedTuple):
    """All sampled operands for one block's deterministic compilation."""

    normalized_probes: torch.Tensor
    jvp_directions: torch.Tensor
    output_projection: torch.Tensor
    attention_student_inputs: torch.Tensor
    attention_teacher_inputs: torch.Tensor
    attention_student_features: torch.Tensor
    attention_teacher_features: torch.Tensor
    attention_condition_indices: torch.Tensor


class H3CompilationArtifact(NamedTuple):
    """The immutable teacher-analysis result consumed by student construction."""

    task: H3TaskProgram
    adaln_families: tuple[H3AdaLNFamily, ...]
    ffn_blocks: tuple[H3FFNCompilation, ...]
    attention_refits: tuple[H3AttentionProjectionRefit, ...]
    refiner_ffn_blocks: tuple[H3FFNCompilation, ...]
    refiner_attention_refits: tuple[H3AttentionProjectionRefit, ...]
    output_refit: H3OutputProjectionRefit


class H3OutputCompilerOperands(NamedTuple):
    """Captured designs for eliminating the final output AdaLN."""

    student_normalized_inputs: torch.Tensor
    teacher_hidden: torch.Tensor
    timestep_indices: torch.Tensor


class H3AttentionOperationBinding(NamedTuple):
    """One layer's already-selected indexer, rotary, and sparse attention ops."""

    indexer: Callable
    rotary: Callable
    selected_attention: Callable


class H3WarmupForward(NamedTuple):
    """One whole-model objective and detached publication evidence."""

    objective: torch.Tensor
    evidence: object


class H3WarmupRoleBatch(NamedTuple):
    """Per-draw retained observations for one semantic matrix role."""

    matrix_gradient_rows: torch.Tensor
    input_rows: torch.Tensor
    output_cotangents: torch.Tensor
    task_rows: torch.Tensor
    fit_mass: torch.Tensor


class H3WarmupRoleProgram(NamedTuple):
    """Every fixed operand and operation for one master matrix."""

    input_projection: torch.Tensor
    output_projection: torch.Tensor
    constraint_rows: torch.Tensor
    quadratic_factors: torch.Tensor
    tolerances: torch.Tensor
    confidence_radii: torch.Tensor
    ridge: torch.Tensor
    damping: torch.Tensor
    noise_variance: torch.Tensor
    learning_rate: torch.Tensor
    pack_operation: Callable[[torch.Tensor], object]


class H3WarmupRoleRuntime(NamedTuple):
    """Owned FP32 master, packed payload, and factorized optimizer state."""

    master: torch.Tensor
    packed: object
    statistics: H3FactorizedRoleState


class H3WarmupProgram(NamedTuple):
    """One fixed whole-model forward/capture program and its semantic roles."""

    task: H3TaskProgram
    forward_operation: Callable[[object], H3WarmupForward]
    gradient_capture_operation: Callable[
        [H3WarmupForward, object], tuple[H3WarmupRoleBatch, ...]
    ]
    roles: tuple[H3WarmupRoleProgram, ...]


class H3WarmupRuntime(NamedTuple):
    roles: tuple[H3WarmupRoleRuntime, ...]


class H3WarmupStep(NamedTuple):
    """Published result of one fixed-call-graph sparse warmup update."""

    forward: H3WarmupForward
    role_steps: tuple[H3FactorizedRoleStep, ...]
    runtime: H3WarmupRuntime


class H3BTRMProgram(NamedTuple):
    """Trajectory, feature, archive-mixture, and online-head program."""

    trajectory: H3MaskedTrajectoryProgram
    feature_operation: Callable[[H3MaskedTrajectoryRollout], torch.Tensor]
    partition_head_weights: torch.Tensor
    student_head_weights: torch.Tensor
    head_ridge: torch.Tensor
    head_learning_rate: torch.Tensor
    student_update_operation: Callable[[torch.Tensor, object], tuple[object, object]]


class H3BTRMRuntime(NamedTuple):
    heads: LinearH3BTRMHeads
    archive: H3BTRMArchive
    student: object


class H3BTRMStep(NamedTuple):
    """One complete online BTRM game step before the student role update."""

    rollout: H3MaskedTrajectoryRollout
    features: torch.Tensor
    objectives: H3BTRMObjectives
    head_update: H3BTRMHeadUpdate
    student_evidence: object
    runtime: H3BTRMRuntime


class H3TrainerState(NamedTuple):
    """All mutable owners advanced only by construction-scheduled calls."""

    student: object
    warmup: H3WarmupRuntime
    btrm: H3BTRMRuntime


class H3TrainerCallResult(NamedTuple):
    state: H3TrainerState
    evidence: object


class H3TrainerCall(NamedTuple):
    """One fixed operation and operand product in the trainer call graph."""

    operation: Callable[[H3TrainerState, object], H3TrainerCallResult]
    operands: object


class H3TrainerProgram(NamedTuple):
    calls: tuple[H3TrainerCall, ...]


class H3TrainerRun(NamedTuple):
    state: H3TrainerState
    evidence: tuple[object, ...]


def compile_diffusers_h3_student_birth(
    model,
    task: H3TaskProgram,
    time_embeddings: torch.Tensor,
    block_operands: tuple[H3CompilerBlockOperands, ...],
    refiner_operands: tuple[H3CompilerBlockOperands, ...],
    output_operands: H3OutputCompilerOperands,
    condition_coordinate: torch.Tensor,
    expert_count: int,
    expert_width: int,
    shared_count: int,
    routed_count: int,
    retained_modes: int,
    value_weight: torch.Tensor,
    jvp_weight: torch.Tensor,
    variant_locality_weight: torch.Tensor,
) -> H3CompilationArtifact:
    """Compile all official Diffusers H3 denoiser blocks in declared order."""

    extracted = tuple(
        extract_diffusers_h3_block(block)
        for block in model.transformer_blocks
    )
    families = tuple(
        evaluate_h3_adaln_family(time_embeddings, block)
        for block in extracted
    )
    compiled = tuple(
        compile_h3_sparse_ffn(
            operands.normalized_probes,
            operands.jvp_directions,
            family,
            block.ffn,
            operands.output_projection,
            condition_coordinate,
            expert_count,
            expert_width,
            shared_count,
            routed_count,
            retained_modes,
            value_weight,
            jvp_weight,
            variant_locality_weight,
        )
        for block, family, operands in zip(
            extracted,
            families,
            block_operands,
            strict=True,
        )
    )
    attention_refits = tuple(
        refit_adaln_free_attention_projections(
            operands.attention_student_inputs,
            operands.attention_teacher_inputs,
            operands.attention_student_features,
            operands.attention_teacher_features,
            operands.attention_condition_indices,
            family,
            block.attention,
        )
        for block, family, operands in zip(
            extracted,
            families,
            block_operands,
            strict=True,
        )
    )
    refiner_ffns = tuple(
        extract_diffusers_h3_ffn(block)
        for block in model.token_refiner.refiner_blocks
    )
    refiner_families = tuple(
        identity_h3_adaln_family(ffn) for ffn in refiner_ffns
    )
    refiner_compiled = tuple(
        compile_h3_sparse_ffn(
            operands.normalized_probes,
            operands.jvp_directions,
            family,
            ffn,
            operands.output_projection,
            torch.zeros(
                1,
                device=ffn.gate_weight.device,
                dtype=ffn.gate_weight.dtype,
            ),
            expert_count,
            expert_width,
            shared_count,
            routed_count,
            retained_modes,
            value_weight,
            jvp_weight,
            variant_locality_weight,
        )
        for ffn, family, operands in zip(
            refiner_ffns,
            refiner_families,
            refiner_operands,
            strict=True,
        )
    )
    refiner_attention_refits = tuple(
        refit_adaln_free_attention_projections(
            operands.attention_student_inputs,
            operands.attention_teacher_inputs,
            operands.attention_student_features,
            operands.attention_teacher_features,
            operands.attention_condition_indices,
            family,
            block.attn,
        )
        for block, family, operands in zip(
            model.token_refiner.refiner_blocks,
            refiner_families,
            refiner_operands,
            strict=True,
        )
    )
    output_refit = refit_adaln_free_output_heads(
        output_operands.student_normalized_inputs,
        output_operands.teacher_hidden,
        time_embeddings,
        output_operands.timestep_indices,
        model,
    )
    return H3CompilationArtifact(
        task,
        families,
        compiled,
        attention_refits,
        refiner_compiled,
        refiner_attention_refits,
        output_refit,
    )


def construct_h3_sparse_ffn_modules(
    artifact: H3CompilationArtifact,
    token_rank: int,
    expert_operation: Callable[..., torch.Tensor],
) -> tuple[CompiledH3SparseSwiGLU, ...]:
    """Consume the immutable compilation result for one single-purpose model."""

    return _construct_sparse_ffn_modules(
        artifact.ffn_blocks,
        token_rank,
        expert_operation,
    )


def construct_h3_sparse_refiner_ffn_modules(
    artifact: H3CompilationArtifact,
    token_rank: int,
    expert_operation: Callable[..., torch.Tensor],
) -> tuple[CompiledH3SparseSwiGLU, ...]:
    """Construct the two plain-refiner sparse FFNs from identity charts."""

    return _construct_sparse_ffn_modules(
        artifact.refiner_ffn_blocks,
        token_rank,
        expert_operation,
    )


def _construct_sparse_ffn_modules(
    blocks: tuple[H3FFNCompilation, ...],
    token_rank: int,
    expert_operation: Callable[..., torch.Tensor],
) -> tuple[CompiledH3SparseSwiGLU, ...]:
    return tuple(
        CompiledH3SparseSwiGLU(
            block.weights.gate.clone(),
            block.weights.up.clone(),
            block.weights.gate_bias.clone(),
            block.weights.up_bias.clone(),
            block.weights.down.clone(),
            H3ConditionExpertRouter(
                hidden_width=block.weights.gate.shape[2],
                expert_count=block.weights.gate.shape[0],
                shared_experts=block.routes.shared_experts,
                routed_experts=block.routes.routed_candidates,
                routed_count=block.routes.routed_experts.shape[1],
                token_rank=token_rank,
            ),
            expert_operation,
        )
        for block in blocks
    )


def construct_h3_sparse_attention_modules(
    teacher,
    artifact: H3CompilationArtifact,
    bindings: tuple[H3AttentionOperationBinding, ...],
) -> tuple[CompiledH3BidirectionalSparseAttention, ...]:
    """Bind analytical projection refits to DCA selected-attention programs."""

    return tuple(
        CompiledH3BidirectionalSparseAttention(
            query=_linear_from_refit(refit.query_weight, refit.query_bias),
            key=_linear_from_refit(refit.key_weight, refit.key_bias),
            value=_linear_from_refit(refit.value_weight, refit.value_bias),
            query_norm=copy.deepcopy(block.attn.norm_q),
            key_norm=copy.deepcopy(block.attn.norm_k),
            output=_linear_from_refit(refit.output_weight, refit.output_bias),
            heads=int(block.attn.heads),
            indexer_operation=binding.indexer,
            rotary_operation=binding.rotary,
            selected_attention_operation=binding.selected_attention,
        )
        for block, refit, binding in zip(
            teacher.transformer_blocks,
            artifact.attention_refits,
            bindings,
            strict=True,
        )
    )


def construct_h3_sparse_refiner_attention_modules(
    teacher,
    artifact: H3CompilationArtifact,
    bindings: tuple[H3AttentionOperationBinding, ...],
) -> tuple[CompiledH3BidirectionalSparseAttention, ...]:
    """Bind sparse attention to the two unconditioned text-refiner blocks."""

    return tuple(
        CompiledH3BidirectionalSparseAttention(
            query=_linear_from_refit(refit.query_weight, refit.query_bias),
            key=_linear_from_refit(refit.key_weight, refit.key_bias),
            value=_linear_from_refit(refit.value_weight, refit.value_bias),
            query_norm=copy.deepcopy(block.attn.norm_q),
            key_norm=copy.deepcopy(block.attn.norm_k),
            output=_linear_from_refit(refit.output_weight, refit.output_bias),
            heads=int(block.attn.heads),
            indexer_operation=binding.indexer,
            rotary_operation=binding.rotary,
            selected_attention_operation=binding.selected_attention,
        )
        for block, refit, binding in zip(
            teacher.token_refiner.refiner_blocks,
            artifact.refiner_attention_refits,
            bindings,
            strict=True,
        )
    )


def construct_h3_sparse_text_refiner(
    teacher,
    artifact: H3CompilationArtifact,
    sparse_ffns: tuple[CompiledH3SparseSwiGLU, ...],
    sparse_attention_modules: tuple[torch.nn.Module, ...],
) -> SparseH3TokenRefiner:
    """Construct the identity-chart sparse replacement for the text refiner."""

    hidden_width = artifact.refiner_ffn_blocks[0].weights.gate.shape[2]
    blocks = tuple(
        AdaLNFreeH3SparseBlock(
            hidden_width,
            float(teacher_block.norm1.eps),
            attention,
            ffn,
        )
        for teacher_block, attention, ffn in zip(
            teacher.token_refiner.refiner_blocks,
            sparse_attention_modules,
            sparse_ffns,
            strict=True,
        )
    )
    for student_block, teacher_block in zip(
        blocks,
        teacher.token_refiner.refiner_blocks,
        strict=True,
    ):
        with torch.no_grad():
            student_block.norm_attention.weight.copy_(teacher_block.norm1.weight)
            student_block.norm_ffn.weight.copy_(teacher_block.norm2.weight)
    final_norm = copy.deepcopy(teacher.token_refiner.final_norm)
    return SparseH3TokenRefiner(
        blocks,
        tuple(block.routes.utility for block in artifact.refiner_ffn_blocks),
        tuple(block.routes.amplitudes for block in artifact.refiner_ffn_blocks),
        final_norm,
    )


def _linear_from_refit(
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.nn.Linear:
    """Construct exactly one affine owner from a compiler tensor product."""

    projection = torch.nn.Linear(
        weight.shape[1],
        weight.shape[0],
        bias=True,
        device=weight.device,
        dtype=weight.dtype,
    )
    with torch.no_grad():
        projection.weight.copy_(weight)
        projection.bias.copy_(bias)
    return projection


def construct_h3_sparse_denoiser(
    teacher,
    artifact: H3CompilationArtifact,
    sparse_ffns: tuple[CompiledH3SparseSwiGLU, ...],
    sparse_attention_modules: tuple[torch.nn.Module, ...],
    sparse_text_refiner: SparseH3TokenRefiner,
    timestep_carrier_scale: float,
) -> AdaLNFreeSparseH3Denoiser:
    """Build the single-purpose AdaLN-free student from one compilation result."""

    hidden_width = artifact.ffn_blocks[0].weights.gate.shape[2]
    blocks = tuple(
        AdaLNFreeH3SparseBlock(
            hidden_width,
            float(teacher_block.norm1.eps),
            sparse_attention,
            sparse_ffn,
        )
        for teacher_block, sparse_attention, sparse_ffn in zip(
            teacher.transformer_blocks,
            sparse_attention_modules,
            sparse_ffns,
            strict=True,
        )
    )
    for student_block, teacher_block in zip(
        blocks,
        teacher.transformer_blocks,
        strict=True,
    ):
        with torch.no_grad():
            student_block.norm_attention.weight.copy_(teacher_block.norm1.weight)
            student_block.norm_ffn.weight.copy_(teacher_block.norm2.weight)

    output_norm = torch.nn.RMSNorm(
        hidden_width,
        eps=float(teacher.norm_out.norm.eps),
    )
    with torch.no_grad():
        output_norm.weight.copy_(teacher.norm_out.norm.weight)
    return AdaLNFreeSparseH3Denoiser(
        video_input=copy.deepcopy(teacher.proj_in),
        audio_input=copy.deepcopy(teacher.audio_proj_in),
        text_input=copy.deepcopy(teacher.context_embedder),
        text_refiner=sparse_text_refiner,
        timestep_carrier=H3FourierTimestepCarrier(
            artifact.task.timestep_features.shape[1],
            hidden_width,
            timestep_carrier_scale,
        ),
        blocks=blocks,
        condition_logits=tuple(
            block.routes.utility for block in artifact.ffn_blocks
        ),
        condition_amplitudes=tuple(
            block.routes.amplitudes for block in artifact.ffn_blocks
        ),
        output_norm=output_norm,
        video_output=_linear_from_refit(
            artifact.output_refit.video_weight,
            artifact.output_refit.video_bias,
        ),
        audio_output=_linear_from_refit(
            artifact.output_refit.audio_weight,
            artifact.output_refit.audio_bias,
        ),
    )


def run_h3_warmup_step(
    batch: object,
    program: H3WarmupProgram,
    runtime: H3WarmupRuntime,
) -> H3WarmupStep:
    """Execute one model/capture/update/repack sequence with no phase branching."""

    forward = program.forward_operation(batch)
    role_batches = program.gradient_capture_operation(forward, batch)
    role_steps = []
    next_roles = []
    for role_program, role_runtime, role_batch in zip(
        program.roles,
        runtime.roles,
        role_batches,
        strict=True,
    ):
        role_step = factorized_h3_role_step(
            role_batch.matrix_gradient_rows,
            role_batch.input_rows,
            role_batch.output_cotangents,
            role_batch.task_rows,
            role_batch.fit_mass,
            role_runtime.statistics,
            program.task,
            role_program.input_projection,
            role_program.output_projection,
            role_program.constraint_rows,
            role_program.quadratic_factors,
            role_program.tolerances,
            role_program.confidence_radii,
            role_program.ridge,
            role_program.damping,
            role_program.noise_variance,
        )
        lifted = lift_retained_matrix_direction(
            role_step.direction,
            role_program.input_projection,
            role_program.output_projection,
        )
        packed = apply_h3_master_update(
            role_runtime.master,
            lifted,
            role_program.learning_rate,
            role_program.pack_operation,
        )
        role_steps.append(role_step)
        next_roles.append(
            H3WarmupRoleRuntime(
                packed.master,
                packed.packed,
                role_step.state,
            )
        )
    return H3WarmupStep(
        forward,
        tuple(role_steps),
        H3WarmupRuntime(tuple(next_roles)),
    )


def run_h3_btrm_step(
    initial_state: torch.Tensor,
    partitions: torch.Tensor,
    generations: torch.Tensor,
    archive_indices: torch.Tensor,
    program: H3BTRMProgram,
    runtime: H3BTRMRuntime,
) -> H3BTRMStep:
    """Execute every mask, form both game losses, and update online heads."""

    rollout = run_masked_h3_trajectory(initial_state, program.trajectory)
    features = program.feature_operation(rollout)
    objectives = online_h3_btrm_objectives(
        features,
        partitions,
        generations,
        archive_indices,
        runtime.archive,
        runtime.heads,
        program.partition_head_weights,
        program.trajectory.pairs,
        program.student_head_weights,
    )
    sampled_features = runtime.archive.features.index_select(0, archive_indices)
    sampled_partitions = runtime.archive.partitions.index_select(0, archive_indices)
    head_features = torch.cat((sampled_features, features.detach()), dim=0)
    head_partitions = torch.cat((sampled_partitions, partitions), dim=0)
    head_update = online_newton_btrm_head_step(
        head_features,
        head_partitions,
        runtime.heads,
        program.partition_head_weights,
        program.trajectory.pairs,
        program.head_ridge,
        program.head_learning_rate,
    )
    student_evidence, next_student = program.student_update_operation(
        objectives.student,
        runtime.student,
    )
    next_runtime = H3BTRMRuntime(
        runtime.heads,
        objectives.archive,
        next_student,
    )
    return H3BTRMStep(
        rollout,
        features,
        objectives,
        head_update,
        student_evidence,
        next_runtime,
    )


def run_h3_trainer_program(
    initial_state: H3TrainerState,
    program: H3TrainerProgram,
) -> H3TrainerRun:
    """Interpret the single construction-authored sequence of trainer calls."""

    state = initial_state
    evidence = []
    for call in program.calls:
        result = call.operation(state, call.operands)
        state = result.state
        evidence.append(result.evidence)
    return H3TrainerRun(state, tuple(evidence))


__all__ = [
    "H3BTRMProgram",
    "H3BTRMRuntime",
    "H3BTRMStep",
    "H3CompilationArtifact",
    "H3AttentionOperationBinding",
    "H3CompilerBlockOperands",
    "H3OutputCompilerOperands",
    "H3TrainerCall",
    "H3TrainerCallResult",
    "H3TrainerProgram",
    "H3TrainerRun",
    "H3TrainerState",
    "H3WarmupForward",
    "H3WarmupProgram",
    "H3WarmupRoleBatch",
    "H3WarmupRoleProgram",
    "H3WarmupRoleRuntime",
    "H3WarmupRuntime",
    "H3WarmupStep",
    "compile_diffusers_h3_student_birth",
    "construct_h3_sparse_ffn_modules",
    "construct_h3_sparse_refiner_ffn_modules",
    "construct_h3_sparse_denoiser",
    "construct_h3_sparse_attention_modules",
    "construct_h3_sparse_refiner_attention_modules",
    "construct_h3_sparse_text_refiner",
    "run_h3_btrm_step",
    "run_h3_trainer_program",
    "run_h3_warmup_step",
]
