"""Finite, accelerator-resident measurement programs for sparse H3.

One constructor owns every random frame, capacity, and execution order.  The
denoiser graph publishes compact sufficient statistics; moment, cube, and
topological consumers operate on those immutable products rather than retaining
residual streams or reconstructing dense attention matrices.
"""

from __future__ import annotations

from itertools import product
from typing import NamedTuple

import torch
import triton

from src.dnn.modules.minimax_h3_measurement_epilogue import (
    H3CanonicalPairMeasurement,
    h3_canonical_pair_measurement_out,
    h3_final_projection_pair_measurement_out,
    h3_row_squared_norm_out,
)

from codec.minimax_h3_task import (
    H3DiagonalScaleContract,
    H3NormalizedPoint,
    H3TaskProgram,
)


class H3MeasurementGraph:
    """One CUDA graph executable bound to one immutable measurement schedule."""

    __slots__ = ("graph",)

    def __init__(self) -> None:
        self.graph = torch.cuda.CUDAGraph()


class H3CanonicalMeasurementProgram(NamedTuple):
    """Declared output metric and persisted one-sparse JL frame."""

    metric_sqrt: torch.Tensor
    sketch_buckets: torch.Tensor
    sketch_signs: torch.Tensor


class H3CanonicalMeasurementWorkspace(NamedTuple):
    """Caller-owned partials, compact products, count, and captured executable."""

    partial_sketches: torch.Tensor
    partial_moments: torch.Tensor
    sketches: torch.Tensor
    moments: torch.Tensor
    logical_point_count: torch.Tensor
    executable: H3MeasurementGraph


class H3FinalProjectionMeasurementProgram(NamedTuple):
    """Task-authored clean-coordinate operands plus one fixed output frame."""

    canonical: H3CanonicalMeasurementProgram
    teacher_state_to_clean: torch.Tensor
    teacher_prediction_to_clean: torch.Tensor
    student_clean_mean: torch.Tensor
    sketch_width: int


class H3CubicalContrastProgram(NamedTuple):
    """Every positive-dimensional face of one fixed mask hypercube."""

    face_codes: torch.Tensor
    face_dimensions: torch.Tensor
    contrast: torch.Tensor


class H3CubicalContrastWorkspace(NamedTuple):
    """Projected endpoint carrier and all mixed-difference products."""

    endpoints: torch.Tensor
    contrasts: torch.Tensor
    squared_norms: torch.Tensor
    executable: H3MeasurementGraph


class H3SketchMomentBlock(NamedTuple):
    """A mergeable weighted mass, mean, and centered Gram block."""

    mass: torch.Tensor
    mean: torch.Tensor
    centered_gram: torch.Tensor


class H3SparseRouteTape(NamedTuple):
    """Exact route witnesses without dense expert logits."""

    expert_ids: torch.Tensor
    amplitudes: torch.Tensor
    logical_row_count: torch.Tensor


class H3RouteIncidenceStatistics(NamedTuple):
    """Per-layer expert loads and pairwise route coactivation."""

    load: torch.Tensor
    coactivation: torch.Tensor


def construct_h3_canonical_measurement_program(
    metric_sqrt: torch.Tensor,
    sketch_width: int,
    seed: int,
) -> H3CanonicalMeasurementProgram:
    """Construct one persisted CountSketch without a runtime RNG dependency."""

    coordinates = torch.arange(
        metric_sqrt.numel(),
        dtype=torch.int64,
        device=metric_sqrt.device,
    )
    modulus = 2_147_483_647
    bucket_hash = torch.remainder(
        coordinates * 1_103_515_245 + int(seed) * 12_345 + 97,
        modulus,
    )
    sign_hash = torch.remainder(
        coordinates * 214_013 + int(seed) * 2_531_011 + 1,
        modulus,
    )
    buckets = torch.remainder(bucket_hash, int(sketch_width)).to(torch.int32)
    signs = torch.where(
        torch.remainder(sign_hash, 2) == 0,
        torch.ones_like(coordinates, dtype=torch.float32),
        -torch.ones_like(coordinates, dtype=torch.float32),
    )
    return H3CanonicalMeasurementProgram(
        metric_sqrt.reshape(-1).float(),
        buckets,
        signs,
    )


def construct_h3_final_projection_measurement_program(
    task: H3TaskProgram,
    scale_contract: H3DiagonalScaleContract,
    task_rows: torch.Tensor,
    modality_ids: torch.Tensor,
    metric_sqrt: torch.Tensor,
    sketch_width: int,
    seed: int,
) -> H3FinalProjectionMeasurementProgram:
    """Bind one projection capacity to the task's sole coefficient authority."""

    point_count = task_rows.numel()
    output_width = metric_sqrt.numel()
    selected_mean = scale_contract.clean_mean.index_select(
        0,
        modality_ids,
    ).reshape(point_count, -1)
    return H3FinalProjectionMeasurementProgram(
        construct_h3_canonical_measurement_program(
            metric_sqrt,
            sketch_width,
            seed,
        ),
        task.teacher_state_to_clean.index_select(0, task_rows).float().contiguous(),
        task.teacher_prediction_to_clean.index_select(
            0,
            task_rows,
        ).float().contiguous(),
        selected_mean.expand(point_count, output_width).float().contiguous(),
        int(sketch_width),
    )


def allocate_h3_canonical_measurement_workspace(
    reference: torch.Tensor,
    *,
    point_capacity: int,
    output_width: int,
    sketch_width: int,
) -> H3CanonicalMeasurementWorkspace:
    """Allocate graph-stable output buffers for one capacity class."""

    tile_count = triton.cdiv(output_width, 1024)
    device = reference.device
    return H3CanonicalMeasurementWorkspace(
        partial_sketches=torch.empty(
            2,
            point_capacity,
            tile_count,
            sketch_width,
            dtype=torch.float32,
            device=device,
        ),
        partial_moments=torch.empty(
            point_capacity,
            tile_count,
            5,
            dtype=torch.float32,
            device=device,
        ),
        sketches=torch.empty(
            2,
            point_capacity,
            sketch_width,
            dtype=torch.float32,
            device=device,
        ),
        moments=torch.empty(
            point_capacity,
            5,
            dtype=torch.float32,
            device=device,
        ),
        logical_point_count=torch.full(
            (1,), point_capacity, dtype=torch.int64, device=device
        ),
        executable=H3MeasurementGraph(),
    )


def execute_h3_canonical_measurement(
    teacher_base: torch.Tensor,
    teacher_scale: torch.Tensor,
    teacher_prediction: torch.Tensor,
    student_base: torch.Tensor,
    student_scale: torch.Tensor,
    student_prediction: torch.Tensor,
    program: H3CanonicalMeasurementProgram,
    workspace: H3CanonicalMeasurementWorkspace,
) -> H3CanonicalPairMeasurement:
    """Execute the fixed canonical-output epilogue into resident buffers."""

    return h3_canonical_pair_measurement_out(
        teacher_base,
        teacher_scale,
        teacher_prediction,
        student_base,
        student_scale,
        student_prediction,
        program.metric_sqrt,
        program.sketch_buckets,
        program.sketch_signs,
        workspace.logical_point_count,
        workspace.partial_sketches,
        workspace.partial_moments,
        workspace.sketches,
        workspace.moments,
    )


def execute_h3_final_projection_measurement(
    noisy_state: torch.Tensor,
    teacher_prediction: torch.Tensor,
    student_prediction: torch.Tensor,
    normalized_point: H3NormalizedPoint,
    published_student_prediction: torch.Tensor,
    program: H3FinalProjectionMeasurementProgram,
    workspace: H3CanonicalMeasurementWorkspace,
) -> H3CanonicalPairMeasurement:
    """Publish one final prediction and its common-output sufficient statistics."""

    canonical = program.canonical
    return h3_final_projection_pair_measurement_out(
        noisy_state,
        teacher_prediction,
        student_prediction,
        normalized_point.centered_state,
        normalized_point.skip,
        normalized_point.residual_scale,
        program.teacher_state_to_clean,
        program.teacher_prediction_to_clean,
        program.student_clean_mean,
        canonical.metric_sqrt,
        canonical.sketch_buckets,
        canonical.sketch_signs,
        published_student_prediction,
        workspace.logical_point_count,
        workspace.partial_sketches,
        workspace.partial_moments,
        workspace.sketches,
        workspace.moments,
    )


def capture_h3_canonical_measurement(
    teacher_base: torch.Tensor,
    teacher_scale: torch.Tensor,
    teacher_prediction: torch.Tensor,
    student_base: torch.Tensor,
    student_scale: torch.Tensor,
    student_prediction: torch.Tensor,
    program: H3CanonicalMeasurementProgram,
    workspace: H3CanonicalMeasurementWorkspace,
) -> H3CanonicalPairMeasurement:
    """Warm and capture one stable-address measurement executable."""

    with torch.no_grad():
        result = execute_h3_canonical_measurement(
            teacher_base,
            teacher_scale,
            teacher_prediction,
            student_base,
            student_scale,
            student_prediction,
            program,
            workspace,
        )
        with torch.cuda.graph(
            workspace.executable.graph,
            capture_error_mode="thread_local",
        ):
            result = execute_h3_canonical_measurement(
                teacher_base,
                teacher_scale,
                teacher_prediction,
                student_base,
                student_scale,
                student_prediction,
                program,
                workspace,
            )
    return result


def construct_h3_cubical_contrast_program(
    window_length: int,
    *,
    device: torch.device,
) -> H3CubicalContrastProgram:
    """Compile all mask-cube mixed differences into one fixed matrix."""

    mask_count = 1 << window_length
    codes = []
    dimensions = []
    rows = []
    for code in product((0, 1, 2), repeat=window_length):
        free = tuple(index for index, value in enumerate(code) if value == 2)
        if not free:
            continue
        row = []
        for mask in range(mask_count):
            matches = all(
                value == 2 or ((mask >> index) & 1) == value
                for index, value in enumerate(code)
            )
            parity = sum((mask >> index) & 1 for index in free)
            row.append((1.0 if parity % 2 == 0 else -1.0) if matches else 0.0)
        codes.append(code)
        dimensions.append(len(free))
        rows.append(row)
    return H3CubicalContrastProgram(
        face_codes=torch.tensor(codes, dtype=torch.int8, device=device),
        face_dimensions=torch.tensor(
            dimensions, dtype=torch.int8, device=device
        ),
        contrast=torch.tensor(rows, dtype=torch.float32, device=device),
    )


def allocate_h3_cubical_contrast_workspace(
    reference: torch.Tensor,
    program: H3CubicalContrastProgram,
    *,
    point_capacity: int,
    sketch_width: int,
) -> H3CubicalContrastWorkspace:
    """Allocate one endpoint/face arena for k <= 4 mask campaigns."""

    mask_count = program.contrast.shape[1]
    face_count = program.contrast.shape[0]
    device = reference.device
    return H3CubicalContrastWorkspace(
        endpoints=torch.empty(
            mask_count,
            point_capacity,
            sketch_width,
            dtype=torch.float32,
            device=device,
        ),
        contrasts=torch.empty(
            face_count,
            point_capacity,
            sketch_width,
            dtype=torch.float32,
            device=device,
        ),
        squared_norms=torch.empty(
            face_count,
            point_capacity,
            dtype=torch.float32,
            device=device,
        ),
        executable=H3MeasurementGraph(),
    )


def execute_h3_cubical_contrasts(
    program: H3CubicalContrastProgram,
    workspace: H3CubicalContrastWorkspace,
) -> torch.Tensor:
    """Apply every mixed-difference contrast and publish its squared norm."""

    torch.mm(
        program.contrast,
        workspace.endpoints.reshape(workspace.endpoints.shape[0], -1),
        out=workspace.contrasts.reshape(program.contrast.shape[0], -1),
    )
    h3_row_squared_norm_out(
        workspace.contrasts,
        workspace.squared_norms,
    )
    return workspace.squared_norms


def capture_h3_cubical_contrasts(
    program: H3CubicalContrastProgram,
    workspace: H3CubicalContrastWorkspace,
) -> torch.Tensor:
    """Warm and capture the immutable cube contrast schedule."""

    with torch.no_grad():
        result = execute_h3_cubical_contrasts(program, workspace)
        with torch.cuda.graph(
            workspace.executable.graph,
            capture_error_mode="thread_local",
        ):
            result = execute_h3_cubical_contrasts(program, workspace)
    return result


def h3_sketch_moment_block(
    sketches: torch.Tensor,
    weights: torch.Tensor,
) -> H3SketchMomentBlock:
    """Form a numerically centered Gram after the hot capture has completed."""

    mass = weights.sum()
    mean = torch.einsum("n,nr->r", weights, sketches) / mass.clamp_min(
        torch.finfo(sketches.dtype).tiny
    )
    centered = sketches - mean
    centered_gram = torch.einsum(
        "n,nr,ns->rs", weights, centered, centered
    )
    return H3SketchMomentBlock(mass, mean, centered_gram)


def merge_h3_sketch_moment_blocks(
    left: H3SketchMomentBlock,
    right: H3SketchMomentBlock,
) -> H3SketchMomentBlock:
    """Chan-merge two immutable blocks without subtracting raw second moments."""

    mass = left.mass + right.mass
    delta = right.mean - left.mean
    mean = left.mean + right.mass / mass.clamp_min(
        torch.finfo(left.mean.dtype).tiny
    ) * delta
    correction = left.mass * right.mass / mass.clamp_min(
        torch.finfo(left.mean.dtype).tiny
    )
    gram = (
        left.centered_gram
        + right.centered_gram
        + correction * torch.outer(delta, delta)
    )
    return H3SketchMomentBlock(mass, mean, gram)


def allocate_h3_sparse_route_tape(
    reference: torch.Tensor,
    *,
    layer_count: int,
    row_capacity: int,
    active_experts: int,
) -> H3SparseRouteTape:
    """Allocate the exact bounded route relation for one capacity class."""

    device = reference.device
    return H3SparseRouteTape(
        expert_ids=torch.empty(
            layer_count,
            row_capacity,
            active_experts,
            dtype=torch.int16,
            device=device,
        ),
        amplitudes=torch.empty(
            layer_count,
            row_capacity,
            active_experts,
            dtype=torch.float16,
            device=device,
        ),
        logical_row_count=torch.full(
            (1,), row_capacity, dtype=torch.int64, device=device
        ),
    )


def record_h3_sparse_routes(
    routes: tuple,
    tape: H3SparseRouteTape,
) -> H3SparseRouteTape:
    """Copy a construction-fixed route tuple into its compact witness arena."""

    for layer, route in enumerate(routes):
        tape.expert_ids[layer].copy_(route.selected_experts)
        tape.amplitudes[layer].copy_(route.amplitudes)
    return tape


def h3_route_incidence_statistics(
    tape: H3SparseRouteTape,
    expert_count: int,
) -> H3RouteIncidenceStatistics:
    """Reduce exact witnesses without materializing layer-token-expert logits."""

    layer_loads = []
    layer_coactivations = []
    row_count = tape.expert_ids.shape[1]
    for layer_ids in tape.expert_ids:
        incidence = torch.zeros(
            row_count,
            expert_count,
            dtype=torch.float32,
            device=layer_ids.device,
        )
        incidence.scatter_(1, layer_ids.to(torch.int64), 1.0)
        layer_loads.append(incidence.sum(dim=0))
        layer_coactivations.append(incidence.transpose(0, 1) @ incidence)
    return H3RouteIncidenceStatistics(
        torch.stack(layer_loads),
        torch.stack(layer_coactivations),
    )


__all__ = [
    "H3CanonicalMeasurementProgram",
    "H3CanonicalMeasurementWorkspace",
    "H3CubicalContrastProgram",
    "H3CubicalContrastWorkspace",
    "H3MeasurementGraph",
    "H3FinalProjectionMeasurementProgram",
    "H3RouteIncidenceStatistics",
    "H3SketchMomentBlock",
    "H3SparseRouteTape",
    "allocate_h3_canonical_measurement_workspace",
    "allocate_h3_cubical_contrast_workspace",
    "allocate_h3_sparse_route_tape",
    "capture_h3_canonical_measurement",
    "capture_h3_cubical_contrasts",
    "construct_h3_canonical_measurement_program",
    "construct_h3_final_projection_measurement_program",
    "construct_h3_cubical_contrast_program",
    "execute_h3_canonical_measurement",
    "execute_h3_final_projection_measurement",
    "execute_h3_cubical_contrasts",
    "h3_route_incidence_statistics",
    "h3_sketch_moment_block",
    "merge_h3_sketch_moment_blocks",
    "record_h3_sparse_routes",
]
