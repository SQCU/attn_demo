"""Vertical analytical-to-HumanSand birth for the sparse H3 campaign."""

from __future__ import annotations

from functools import partial
from itertools import starmap
from typing import NamedTuple

import torch

from codec.minimax_h3_artifact import (
    H3AcceptedCoordinateMap,
    H3AnalyticalCompilation,
    H3CompilationArtifact,
    H3CompilationObjectiveTrace,
    H3SparseExecutionSchedule,
)
from codec.minimax_h3_checkpoint import H3DeployedTeacherProjectionMap
from codec.minimax_h3_humansand import (
    H3HumanSandCompiledStudent,
    construct_h3_humansand_compiled_student,
)
from codec.minimax_h3_humansand_attention import (
    H3HumanSandAttentionArtifact,
    H3HumanSandOutputArtifact,
    construct_h3_humansand_attention_artifact,
    construct_h3_humansand_output_artifact,
)
from codec.minimax_h3_nursery import (
    H3ExpertLifecycle,
    construct_h3_expert_lifecycle,
)
from codec.minimax_h3_quantization_compiler import (
    H3SwiGLUGauge,
    apply_exact_swiglu_gauge_to_compilation,
)
from codec.minimax_h3_trainer import (
    H3CompilerBlockOperands,
    H3OutputCompilerOperands,
    H3StudentBirthPlan,
    compile_diffusers_h3_student_birth,
)


class H3HumanSandBirthProgram(NamedTuple):
    """Every numerical choice made before checkpoint traversal begins."""

    analytical: H3StudentBirthPlan
    main_gauges: tuple[H3SwiGLUGauge, ...]
    refiner_gauges: tuple[H3SwiGLUGauge, ...]
    index_schedules: tuple[H3SparseExecutionSchedule, ...]
    objective_trace: H3CompilationObjectiveTrace


class H3HumanSandBirth(NamedTuple):
    """The gauged analytical result and its packed executable publication."""

    analysis: H3AnalyticalCompilation
    compiled: H3HumanSandCompiledStudent
    attention: H3HumanSandAttentionArtifact
    output: H3HumanSandOutputArtifact
    main_lifecycles: tuple[H3ExpertLifecycle, ...]
    refiner_lifecycles: tuple[H3ExpertLifecycle, ...]


def _gauged_h3_analysis(
    analysis: H3AnalyticalCompilation,
    main_gauges: tuple[H3SwiGLUGauge, ...],
    refiner_gauges: tuple[H3SwiGLUGauge, ...],
) -> H3AnalyticalCompilation:
    main = tuple(
        starmap(
            apply_exact_swiglu_gauge_to_compilation,
            zip(analysis.ffn_blocks, main_gauges, strict=True),
        )
    )
    refiner = tuple(
        starmap(
            apply_exact_swiglu_gauge_to_compilation,
            zip(
                analysis.refiner_ffn_blocks,
                refiner_gauges,
                strict=True,
            ),
        )
    )


def _h3_birth_lifecycles(
    blocks,
    generation: torch.Tensor,
) -> tuple[H3ExpertLifecycle, ...]:
    return tuple(
        map(
            partial(construct_h3_expert_lifecycle, generation=generation),
            blocks,
        )
    )
    return H3AnalyticalCompilation(
        analysis.task,
        analysis.ffn_topology,
        analysis.attention_support,
        analysis.adaln_families,
        main,
        analysis.attention_refits,
        refiner,
        analysis.refiner_attention_refits,
        analysis.output_refit,
    )


def h3_swiglu_coordinate_maps(
    main_gauges: tuple[H3SwiGLUGauge, ...],
    refiner_gauges: tuple[H3SwiGLUGauge, ...],
) -> tuple[H3AcceptedCoordinateMap, ...]:
    """Publish exact gauges with the two packed FFN roles they transform."""

    gauges = main_gauges + refiner_gauges
    return tuple(
        H3AcceptedCoordinateMap(
            "swiglu_expert_channel_scale",
            torch.tensor(
                (2 * index, 2 * index + 1),
                device=gauge.expert_permutation.device,
                dtype=torch.int64,
            ),
            (
                gauge.expert_permutation,
                gauge.channel_permutation,
                gauge.up_scale,
            ),
        )
        for index, gauge in enumerate(gauges)
    )


def compile_h3_humansand_birth(
    teacher_model,
    teacher_projections: H3DeployedTeacherProjectionMap,
    block_operands: tuple[H3CompilerBlockOperands, ...],
    refiner_operands: tuple[H3CompilerBlockOperands, ...],
    output_operands: H3OutputCompilerOperands,
    program: H3HumanSandBirthProgram,
) -> H3HumanSandBirth:
    """Compile, regauge, pack, and publish one executable sparse student birth."""

    analytical = compile_diffusers_h3_student_birth(
        teacher_model,
        program.analytical,
        block_operands,
        refiner_operands,
        output_operands,
    )
    analysis = _gauged_h3_analysis(
        analytical,
        program.main_gauges,
        program.refiner_gauges,
    )
    compiled = construct_h3_humansand_compiled_student(
        analysis,
        teacher_projections,
        h3_swiglu_coordinate_maps(
            program.main_gauges,
            program.refiner_gauges,
        ),
        program.index_schedules,
        program.objective_trace,
    )
    attention = construct_h3_humansand_attention_artifact(
        analysis.attention_refits,
        analysis.refiner_attention_refits,
    )
    output = construct_h3_humansand_output_artifact(analysis.output_refit)
    compilation = compiled.compilation
    compiled = H3HumanSandCompiledStudent(
        H3CompilationArtifact(
            compilation.analysis,
            compilation.teacher,
            compilation.coordinate_maps,
            compilation.projections + attention.projections + output.projections,
            compilation.route_schedules,
            compilation.index_schedules,
            compilation.objective_trace,
        ),
        compiled.ffn,
    )
    generation = torch.zeros(
        (),
        device=analysis.ffn_blocks[0].routes.utility.device,
        dtype=torch.int64,
    )
    return H3HumanSandBirth(
        analysis,
        compiled,
        attention,
        output,
        _h3_birth_lifecycles(
            tuple(block.routes for block in analysis.ffn_blocks),
            generation,
        ),
        _h3_birth_lifecycles(
            tuple(block.routes for block in analysis.refiner_ffn_blocks),
            generation,
        ),
    )


__all__ = [
    "H3HumanSandBirth",
    "H3HumanSandBirthProgram",
    "compile_h3_humansand_birth",
    "h3_swiglu_coordinate_maps",
]
