"""Construction-scheduled composition of the MiniMax-H3 sparse trainer."""

from __future__ import annotations

import copy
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
    construct_h3_compilation_artifact,
)
from codec.minimax_h3_attention_compiler import (
    H3AttentionSupportHomotopy,
    refit_adaln_free_attention_projections,
)
from codec.minimax_h3_btrm import (
    H3BTRMArchive,
    H3BTRMFeatureMap,
    H3BTRMHeadUpdate,
    H3BTRMObjectives,
    H3DenoisingContext,
    H3MaskedTrajectoryProgram,
    H3ProjectedMaskedTrajectoryRollout,
    LinearH3BTRMHeads,
    online_h3_btrm_objectives,
    online_newton_btrm_head_step,
    run_projected_masked_h3_trajectory,
)
from codec.minimax_h3_output_compiler import (
    refit_adaln_free_output_heads,
)
from codec.minimax_h3_humansand import (
    ArtifactHumanSandH3InferenceSwiGLU,
    ArtifactHumanSandH3MeasuredSwiGLU,
    ArtifactHumanSandH3SparseSwiGLU,
    H3HumanSandFFNArtifact,
    H3HumanSandFFNBlockArtifact,
)
from codec.minimax_h3_humansand_attention import (
    H3HumanSandAttentionArtifact,
    H3HumanSandOutputArtifact,
    construct_h3_humansand_attention_modules,
)
from codec.minimax_h3_humansand_linear import ArtifactHumanSandH3Linear
from codec.minimax_h3_humansand_output import (
    ArtifactHumanSandH3FinalProjection,
    ArtifactHumanSandH3InferenceDenoiser,
    ArtifactHumanSandH3MeasuredDenoiser,
    ArtifactHumanSandH3MeasuredFinalProjection,
    H3FinalProjectionPoint,
)
from codec.minimax_h3_measurement import H3FinalProjectionMeasurementProgram
from codec.minimax_h3_sparse_compiler import (
    H3FFNCompilation,
    MINIMAX_H3_SPARSE_FFN_TOPOLOGY,
    compile_h3_sparse_ffn,
)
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
    apply_h3_master_update,
    factorized_h3_role_step,
    lift_retained_matrix_direction,
)
from src.dnn.modules.minimax_h3_sparse_attention import (
    CompiledH3BidirectionalSparseAttention,
    H3SparseAttentionBackend,
)
from src.dnn.modules.minimax_h3_sparse_ffn import (
    AdaLNFreeH3SparseBlock,
    CompiledH3SparseSwiGLU,
    H3ConditionExpertRouter,
    H3FourierTimestepCarrier,
)
from src.dnn.modules.minimax_h3_sparse_model import (
    AdaLNFreeSparseH3Denoiser,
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


class H3OutputCompilerOperands(NamedTuple):
    """Captured designs for eliminating the final output AdaLN."""

    student_normalized_inputs: torch.Tensor
    teacher_hidden: torch.Tensor
    timestep_indices: torch.Tensor


class H3StudentBirthPlan(NamedTuple):
    """Task coordinates, attention homotopy, and compilation weights."""

    task: H3TaskProgram
    time_embeddings: torch.Tensor
    attention_support: H3AttentionSupportHomotopy
    retained_modes: int
    value_weight: torch.Tensor
    jvp_weight: torch.Tensor
    variant_locality_weight: torch.Tensor


class H3StudentBackends(NamedTuple):
    """One jointly constructed backend product for the complete student."""

    main_experts: tuple[torch.nn.Module, ...]
    refiner_experts: tuple[torch.nn.Module, ...]
    main_attention: tuple[H3SparseAttentionBackend, ...]
    refiner_attention: tuple[H3SparseAttentionBackend, ...]
    role_packers: tuple[torch.nn.Module, ...]


class H3HumanSandStudentBackends(NamedTuple):
    """Attention-only backend product for artifact-owned HumanSand FFNs."""

    main_attention: tuple[H3SparseAttentionBackend, ...]
    refiner_attention: tuple[H3SparseAttentionBackend, ...]


class H3WarmupRoleBatch(NamedTuple):
    """Per-draw retained observations for one semantic matrix role."""

    matrix_gradient_rows: torch.Tensor
    input_rows: torch.Tensor
    output_cotangents: torch.Tensor
    task_rows: torch.Tensor
    fit_mass: torch.Tensor


class H3WarmupObservation(NamedTuple):
    """One whole-model objective, evidence, and its captured semantic roles."""

    objective: torch.Tensor
    evidence: tuple[torch.Tensor, ...]
    roles: tuple[H3WarmupRoleBatch, ...]


class H3WarmupRoleProgram(NamedTuple):
    """Every fixed numerical operand for one semantic master-matrix role."""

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


class H3WarmupRoleRuntime(NamedTuple):
    """Owned FP32 master, packed payload, and factorized optimizer state."""

    master: torch.Tensor
    packed: tuple[torch.Tensor, ...]
    statistics: H3FactorizedRoleState


class H3WarmupProgram(NamedTuple):
    """Data-only task and semantic-role update schedule."""

    task: H3TaskProgram
    roles: tuple[H3WarmupRoleProgram, ...]
    packers: tuple[torch.nn.Module, ...]


class H3WarmupRuntime(NamedTuple):
    roles: tuple[H3WarmupRoleRuntime, ...]


class H3WarmupStep(NamedTuple):
    """Published result of one fixed-call-graph sparse warmup update."""

    observation: H3WarmupObservation
    role_steps: tuple[H3FactorizedRoleStep, ...]
    runtime: H3WarmupRuntime


class H3BTRMProgram(NamedTuple):
    """Concrete trajectory, teacher, feature map, and online-head program."""

    trajectory: H3MaskedTrajectoryProgram
    teacher_policy: torch.nn.Module
    feature_map: H3BTRMFeatureMap
    partition_head_weights: torch.Tensor
    student_head_weights: torch.Tensor
    head_ridge: torch.Tensor
    head_learning_rate: torch.Tensor


class H3BTRMRuntime(NamedTuple):
    heads: LinearH3BTRMHeads
    archive: H3BTRMArchive


class H3BTRMStep(NamedTuple):
    """One complete online BTRM game step before the student role update."""

    rollout: H3ProjectedMaskedTrajectoryRollout
    features: torch.Tensor
    objectives: H3BTRMObjectives
    head_update: H3BTRMHeadUpdate
    runtime: H3BTRMRuntime


def construct_h3_btrm_program(
    trajectory: H3MaskedTrajectoryProgram,
    teacher_policy: torch.nn.Module,
    state_width: int,
    retained_width: int,
    feature_radius: float,
    partition_head_weights: torch.Tensor,
    student_head_weights: torch.Tensor,
    head_ridge: torch.Tensor,
    head_learning_rate: torch.Tensor,
) -> H3BTRMProgram:
    """Bind trajectory-derived features and one resident teacher exactly once."""

    return H3BTRMProgram(
        trajectory, teacher_policy,
        H3BTRMFeatureMap(state_width, retained_width, trajectory, feature_radius),
        partition_head_weights, student_head_weights, head_ridge, head_learning_rate,
    )


def construct_h3_warmup_program(
    task: H3TaskProgram,
    roles: tuple[H3WarmupRoleProgram, ...],
    backends: H3StudentBackends,
) -> H3WarmupProgram:
    """Bind every semantic role to the one jointly constructed backend product."""

    return H3WarmupProgram(task, roles, backends.role_packers)


def compile_diffusers_h3_student_birth(
    model,
    plan: H3StudentBirthPlan,
    block_operands: tuple[H3CompilerBlockOperands, ...],
    refiner_operands: tuple[H3CompilerBlockOperands, ...],
    output_operands: H3OutputCompilerOperands,
) -> H3AnalyticalCompilation:
    """Compile all official Diffusers H3 denoiser blocks in declared order."""

    extracted = tuple(
        extract_diffusers_h3_block(block)
        for block in model.transformer_blocks
    )
    families = tuple(
        evaluate_h3_adaln_family(plan.time_embeddings, block)
        for block in extracted
    )
    compiled = tuple(
        compile_h3_sparse_ffn(
            operands.normalized_probes,
            operands.jvp_directions,
            family,
            block.ffn,
            operands.output_projection,
            plan.task.log_snr,
            MINIMAX_H3_SPARSE_FFN_TOPOLOGY,
            plan.retained_modes,
            plan.value_weight,
            plan.jvp_weight,
            plan.variant_locality_weight,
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
            MINIMAX_H3_SPARSE_FFN_TOPOLOGY,
            plan.retained_modes,
            plan.value_weight,
            plan.jvp_weight,
            plan.variant_locality_weight,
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
        plan.time_embeddings,
        output_operands.timestep_indices,
        model,
    )
    return H3AnalyticalCompilation(
        plan.task,
        MINIMAX_H3_SPARSE_FFN_TOPOLOGY,
        plan.attention_support,
        families,
        compiled,
        attention_refits,
        refiner_compiled,
        refiner_attention_refits,
        output_refit,
    )


def construct_h3_sparse_ffn_modules(
    blocks: tuple[H3FFNCompilation, ...],
    token_rank: int,
    expert_backends: tuple[torch.nn.Module, ...],
) -> tuple[CompiledH3SparseSwiGLU, ...]:
    """Construct any compiled main-stack or identity-chart refiner FFN tuple."""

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
            expert_backend,
        )
        for block, expert_backend in zip(blocks, expert_backends, strict=True)
    )


def construct_h3_humansand_ffn_modules(
    blocks: tuple[H3FFNCompilation, ...],
    artifacts: tuple[H3HumanSandFFNBlockArtifact, ...],
    token_rank: int,
    maximum_selected_rows: int,
) -> tuple[ArtifactHumanSandH3SparseSwiGLU, ...]:
    """Bind sparse FFN semantics to their artifact-owned native operands."""

    return tuple(
        ArtifactHumanSandH3SparseSwiGLU(
            block,
            artifact,
            token_rank,
            maximum_selected_rows,
        )
        for block, artifact in zip(blocks, artifacts, strict=True)
    )


def construct_h3_humansand_inference_ffn_modules(
    training_modules: tuple[ArtifactHumanSandH3SparseSwiGLU, ...],
    maximum_selected_rows: int,
) -> tuple[ArtifactHumanSandH3InferenceSwiGLU, ...]:
    """Bind every FP4 expert carrier to fused inference settlement buffers."""

    return tuple(
        ArtifactHumanSandH3InferenceSwiGLU(module, maximum_selected_rows)
        for module in training_modules
    )


def construct_h3_humansand_measured_ffn_modules(
    training_modules: tuple[ArtifactHumanSandH3SparseSwiGLU, ...],
    maximum_selected_rows: int,
) -> tuple[ArtifactHumanSandH3MeasuredSwiGLU, ...]:
    """Bind every FP4 carrier to fused settlement and route-energy tapes."""

    return tuple(
        ArtifactHumanSandH3MeasuredSwiGLU(module, maximum_selected_rows)
        for module in training_modules
    )


def construct_h3_sparse_attention_modules(
    teacher,
    artifact: H3AnalyticalCompilation,
    backends: tuple[H3SparseAttentionBackend, ...],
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
            backend=backend,
        )
        for block, refit, backend in zip(
            teacher.transformer_blocks,
            artifact.attention_refits,
            backends,
            strict=True,
        )
    )


def construct_h3_sparse_refiner_attention_modules(
    teacher,
    artifact: H3AnalyticalCompilation,
    backends: tuple[H3SparseAttentionBackend, ...],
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
            backend=backend,
        )
        for block, refit, backend in zip(
            teacher.token_refiner.refiner_blocks,
            artifact.refiner_attention_refits,
            backends,
            strict=True,
        )
    )


def construct_h3_sparse_text_refiner(
    teacher,
    artifact: H3AnalyticalCompilation,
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
    artifact: H3AnalyticalCompilation,
    sparse_ffns: tuple[CompiledH3SparseSwiGLU, ...],
    sparse_attention_modules: tuple[torch.nn.Module, ...],
    sparse_text_refiner: SparseH3TokenRefiner,
    video_output: torch.nn.Module,
    audio_output: torch.nn.Module,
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
        video_output=video_output,
        audio_output=audio_output,
    )


def construct_h3_sparse_student(
    teacher,
    artifact: H3CompilationArtifact,
    backends: H3StudentBackends,
    token_rank: int,
    timestep_carrier_scale: float,
) -> AdaLNFreeSparseH3Denoiser:
    """Construct the entire student from one artifact and one backend product."""

    analysis = artifact.analysis
    main_ffns = construct_h3_sparse_ffn_modules(
        analysis.ffn_blocks,
        token_rank,
        backends.main_experts,
    )
    refiner_ffns = construct_h3_sparse_ffn_modules(
        analysis.refiner_ffn_blocks,
        token_rank,
        backends.refiner_experts,
    )
    main_attention = construct_h3_sparse_attention_modules(
        teacher,
        analysis,
        backends.main_attention,
    )
    refiner_attention = construct_h3_sparse_refiner_attention_modules(
        teacher,
        analysis,
        backends.refiner_attention,
    )
    text_refiner = construct_h3_sparse_text_refiner(
        teacher,
        analysis,
        refiner_ffns,
        refiner_attention,
    )
    return construct_h3_sparse_denoiser(
        teacher,
        analysis,
        main_ffns,
        main_attention,
        text_refiner,
        _linear_from_refit(
            analysis.output_refit.video_weight,
            analysis.output_refit.video_bias,
        ),
        _linear_from_refit(
            analysis.output_refit.audio_weight,
            analysis.output_refit.audio_bias,
        ),
        timestep_carrier_scale,
    )


def construct_h3_humansand_sparse_student(
    teacher,
    artifact: H3CompilationArtifact,
    human_sand: H3HumanSandFFNArtifact,
    human_sand_attention: H3HumanSandAttentionArtifact,
    human_sand_output: H3HumanSandOutputArtifact,
    backends: H3HumanSandStudentBackends,
    token_rank: int,
    maximum_selected_rows: int,
    maximum_attention_rows: int,
    timestep_carrier_scale: float,
) -> AdaLNFreeSparseH3Denoiser:
    """Construct H3 with packed FP4 FFN and attention projection payloads."""

    analysis = artifact.analysis
    main_ffns = construct_h3_humansand_ffn_modules(
        analysis.ffn_blocks,
        human_sand.main,
        token_rank,
        maximum_selected_rows,
    )
    refiner_ffns = construct_h3_humansand_ffn_modules(
        analysis.refiner_ffn_blocks,
        human_sand.refiner,
        token_rank,
        maximum_selected_rows,
    )
    main_attention = construct_h3_humansand_attention_modules(
        tuple(teacher.transformer_blocks),
        human_sand_attention.main,
        backends.main_attention,
        maximum_attention_rows,
    )
    refiner_attention = construct_h3_humansand_attention_modules(
        tuple(teacher.token_refiner.refiner_blocks),
        human_sand_attention.refiner,
        backends.refiner_attention,
        maximum_attention_rows,
    )
    text_refiner = construct_h3_sparse_text_refiner(
        teacher,
        analysis,
        refiner_ffns,
        refiner_attention,
    )
    return construct_h3_sparse_denoiser(
        teacher,
        analysis,
        main_ffns,
        main_attention,
        text_refiner,
        ArtifactHumanSandH3Linear(human_sand_output.video, maximum_attention_rows),
        ArtifactHumanSandH3Linear(human_sand_output.audio, maximum_attention_rows),
        timestep_carrier_scale,
    )


def construct_h3_humansand_inference_denoiser(
    source: AdaLNFreeSparseH3Denoiser,
    artifact: H3HumanSandOutputArtifact,
    video_point_capacity: int,
    audio_point_capacity: int,
) -> ArtifactHumanSandH3InferenceDenoiser:
    """Bind one trained body to the row-selected ordinary output product."""

    return ArtifactHumanSandH3InferenceDenoiser(
        source,
        ArtifactHumanSandH3FinalProjection(
            artifact,
            video_point_capacity,
            audio_point_capacity,
        ),
    )


def construct_h3_humansand_measured_denoiser(
    source: AdaLNFreeSparseH3Denoiser,
    artifact: H3HumanSandOutputArtifact,
    video_program: H3FinalProjectionMeasurementProgram,
    audio_program: H3FinalProjectionMeasurementProgram,
    video_point: H3FinalProjectionPoint,
    audio_point: H3FinalProjectionPoint,
) -> ArtifactHumanSandH3MeasuredDenoiser:
    """Bind the distinct row-selected output measurement product once."""

    return ArtifactHumanSandH3MeasuredDenoiser(
        source,
        ArtifactHumanSandH3MeasuredFinalProjection(
            artifact,
            video_program,
            audio_program,
        ),
        video_point,
        audio_point,
    )


def run_h3_warmup_step(
    observation: H3WarmupObservation,
    program: H3WarmupProgram,
    runtime: H3WarmupRuntime,
) -> H3WarmupStep:
    """Apply one already-captured warmup observation to every resident role."""

    role_steps = []
    next_roles = []
    for role_program, role_runtime, role_batch, packer in zip(
        program.roles,
        runtime.roles,
        observation.roles,
        program.packers,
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
            packer,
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
        observation,
        tuple(role_steps),
        H3WarmupRuntime(tuple(next_roles)),
    )


def run_h3_btrm_step(
    initial_state: torch.Tensor,
    context: H3DenoisingContext,
    student_policy: torch.nn.Module,
    partitions: torch.Tensor,
    generations: torch.Tensor,
    archive_indices: torch.Tensor,
    archive_slots: torch.Tensor,
    program: H3BTRMProgram,
    runtime: H3BTRMRuntime,
) -> H3BTRMStep:
    """Execute every mask, form both game losses, and update online heads."""

    rollout = run_projected_masked_h3_trajectory(
        initial_state,
        context,
        program.trajectory,
        program.teacher_policy,
        student_policy,
        program.feature_map,
    )
    features = program.feature_map(rollout)
    objectives = online_h3_btrm_objectives(
        features,
        partitions,
        generations,
        archive_indices,
        archive_slots,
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
    next_runtime = H3BTRMRuntime(
        runtime.heads,
        objectives.archive,
    )
    return H3BTRMStep(
        rollout,
        features,
        objectives,
        head_update,
        next_runtime,
    )


__all__ = [
    "H3AcceptedCoordinateMap",
    "H3AnalyticalCompilation",
    "H3BTRMProgram",
    "H3BTRMRuntime",
    "H3BTRMStep",
    "H3CompilationArtifact",
    "H3CompilationObjectiveTrace",
    "H3CompilerBlockOperands",
    "H3OutputCompilerOperands",
    "H3PackedStudentProjection",
    "H3ProjectionPackingProgram",
    "H3SparseExecutionSchedule",
    "H3StudentBirthPlan",
    "H3StudentBackends",
    "H3HumanSandStudentBackends",
    "H3StudentProjectionMaster",
    "H3StudentProjectionRole",
    "H3WarmupObservation",
    "H3WarmupProgram",
    "H3WarmupRoleBatch",
    "H3WarmupRoleProgram",
    "H3WarmupRoleRuntime",
    "H3WarmupRuntime",
    "H3WarmupStep",
    "compile_diffusers_h3_student_birth",
    "construct_h3_compilation_artifact",
    "construct_h3_btrm_program",
    "construct_h3_warmup_program",
    "construct_h3_sparse_ffn_modules",
    "construct_h3_humansand_ffn_modules",
    "construct_h3_humansand_inference_denoiser",
    "construct_h3_humansand_inference_ffn_modules",
    "construct_h3_humansand_measured_denoiser",
    "construct_h3_humansand_measured_ffn_modules",
    "construct_h3_humansand_sparse_student",
    "construct_h3_sparse_denoiser",
    "construct_h3_sparse_attention_modules",
    "construct_h3_sparse_refiner_attention_modules",
    "construct_h3_sparse_text_refiner",
    "construct_h3_sparse_student",
    "run_h3_btrm_step",
    "run_h3_warmup_step",
]
