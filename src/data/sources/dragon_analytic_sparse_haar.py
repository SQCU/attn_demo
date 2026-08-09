"""Dragon tensors for the common counted analytic sparse Haar source."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from src.data.analytic_field_program import PackedAnalyticSourceProgram
from src.data.analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedAnalyticTraversalWorkspace,
    PackedSparseHaarCoefficients,
    allocate_analytic_traversal_workspace,
    analyze_batched_analytic_sparse_haar,
)
from src.data.dragon_draw_params_aot import (
    draw_dragon_params,
    load_dragon_draw_params_artifact,
)
from src.data.dragon_field_artifact import load_dragon_field_artifact
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.source_sampling_aot import (
    draw_open_dyadic_geometry,
    load_source_sampling_artifact,
)


DRAGON_SOURCE_KIND_ID = 1
KIND_DESCRIPTOR_WIDTH = 16


@dataclass(slots=True)
class DragonAnalyticSparseHaarSource:
    artifact_float_values: torch.Tensor
    artifact_integer_values: torch.Tensor
    kind_artifact_descriptors: torch.Tensor
    turns: torch.Tensor
    sampling_seed: int
    target_coarsest_dimension: int
    minimum_levels: int
    minimum_aspect_ratio: float
    maximum_aspect_ratio: float
    depth_step_probability: float
    relative_epsilon: float
    channels: int
    cells_per_brick: int
    workspace: PackedAnalyticTraversalWorkspace


def _allocate_workspace(
    source_reference: torch.Tensor,
    *,
    row_capacity: int,
    work_capacity: int,
    document_capacity: int,
    maximum_scale_count: int,
    channels: int,
    cells_per_brick: int,
) -> PackedAnalyticTraversalWorkspace:
    return allocate_analytic_traversal_workspace(
        source_reference,
        row_capacity=row_capacity,
        work_capacity=work_capacity,
        document_capacity=document_capacity,
        maximum_scale_count=maximum_scale_count,
        physical_row_width=3 * channels * cells_per_brick,
        cells_per_brick=cells_per_brick,
    )


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
) -> DragonAnalyticSparseHaarSource:
    values = config if isinstance(config, Mapping) else vars(config)
    if str(values["packed_renderer"]) != "triton_cuda":
        raise ValueError("analytic Dragon execution requires triton_cuda")
    geometry = values["geometry"]
    scale_depth = values["scale_depth"]
    load_dragon_draw_params_artifact()
    load_source_sampling_artifact()
    artifact = load_dragon_field_artifact(
        values["field_artifact_manifest"],
        mesh_pool_size=int(values["mesh_pool_size"]),
        mesh_seed=int(values["mesh_seed"]),
        crinkle_resolution=int(values["crinkle_resolution"]),
        dtype=str(values["dtype"]),
        device=device,
    )
    descriptor_host = torch.zeros(
        DRAGON_SOURCE_KIND_ID + 1,
        KIND_DESCRIPTOR_WIDTH,
        dtype=torch.int64,
        pin_memory=True,
    )
    descriptor_host[DRAGON_SOURCE_KIND_ID].copy_(artifact.descriptor.cpu())
    descriptors = descriptor_host.to(device, non_blocking=True)
    channels = int(values["channels"])
    cells_per_brick = serialization.cells_per_brick
    workspace_values = values["workspace"]
    workspace = _allocate_workspace(
        artifact.turns,
        row_capacity=int(workspace_values["initial_row_capacity"]),
        work_capacity=int(workspace_values["initial_work_capacity"]),
        document_capacity=int(workspace_values["initial_document_capacity"]),
        maximum_scale_count=int(
            workspace_values["initial_scale_capacity"]
        ),
        channels=channels,
        cells_per_brick=cells_per_brick,
    )
    return DragonAnalyticSparseHaarSource(
        artifact_float_values=artifact.float_values,
        artifact_integer_values=artifact.integer_values,
        kind_artifact_descriptors=descriptors,
        turns=artifact.turns,
        sampling_seed=int(values["sampling_seed"]),
        target_coarsest_dimension=int(
            scale_depth["target_coarsest_dimension"]
        ),
        minimum_levels=int(scale_depth["minimum_levels"]),
        minimum_aspect_ratio=float(geometry["minimum_aspect_ratio"]),
        maximum_aspect_ratio=float(geometry["maximum_aspect_ratio"]),
        depth_step_probability=float(geometry["depth_step_probability"]),
        relative_epsilon=float(values["relative_epsilon"]),
        channels=channels,
        cells_per_brick=cells_per_brick,
        workspace=workspace,
    )


def _grow_static_axes(
    source: DragonAnalyticSparseHaarSource,
    *,
    document_count: int,
    maximum_scale_count: int,
) -> None:
    current = source.workspace
    if (
        document_count <= current.document_capacity
        and maximum_scale_count <= current.maximum_scale_count
    ):
        return
    source.workspace = _allocate_workspace(
        source.turns,
        row_capacity=current.row_capacity,
        work_capacity=current.work_capacity,
        document_capacity=max(
            document_count, current.document_capacity * 2
        ),
        maximum_scale_count=max(
            maximum_scale_count, current.maximum_scale_count * 2
        ),
        channels=source.channels,
        cells_per_brick=source.cells_per_brick,
    )


def prepare_batch(
    source: DragonAnalyticSparseHaarSource,
    sample_ids: torch.Tensor,
    *,
    maximum_scale_count: int,
) -> PackedSparseHaarCoefficients:
    """Draw exact operands and launch the common source-kind device program."""

    document_count = sample_ids.shape[0]
    _grow_static_axes(
        source,
        document_count=document_count,
        maximum_scale_count=maximum_scale_count,
    )
    pinned_parameters = draw_dragon_params(
        sample_ids,
        sheet_count=source.turns.shape[0],
        sampling_seed=source.sampling_seed,
    )
    pinned_sizes, pinned_levels = draw_open_dyadic_geometry(
        sample_ids,
        sampling_seed=source.sampling_seed,
        maximum_scale_count=maximum_scale_count,
        target_coarsest_dimension=source.target_coarsest_dimension,
        minimum_levels=source.minimum_levels,
        minimum_aspect_ratio=source.minimum_aspect_ratio,
        maximum_aspect_ratio=source.maximum_aspect_ratio,
        depth_step_probability=source.depth_step_probability,
    )
    device = source.turns.device
    parameters = pinned_parameters.to(device, non_blocking=True)
    sizes = pinned_sizes.to(device, non_blocking=True)
    levels = pinned_levels.to(device, non_blocking=True)
    documents = torch.arange(document_count, dtype=torch.int64, device=device)
    parameter_values = parameters.reshape(-1)
    parameter_stride = parameters.shape[1]
    parameter_bytes = parameters.contiguous().view(torch.uint8).reshape(-1)
    byte_stride = parameter_stride * parameters.element_size()
    parameter_offsets = torch.arange(
        document_count + 1, dtype=torch.int64, device=device
    ) * parameter_stride
    byte_offsets = torch.arange(
        document_count + 1, dtype=torch.int64, device=device
    ) * byte_stride
    empty_integer_values = torch.empty(0, dtype=torch.int64, device=device)
    empty_integer_offsets = torch.zeros(
        document_count + 1, dtype=torch.int64, device=device
    )
    maximum_root_rows = (
        source.target_coarsest_dimension**2
        + source.cells_per_brick
        - 1
    ) // source.cells_per_brick
    geometry = PackedAnalyticFieldGeometry(
        image_sizes=sizes,
        levels=levels,
        relative_epsilon=torch.full(
            (document_count,),
            source.relative_epsilon,
            dtype=parameters.dtype,
            device=device,
        ),
        support_document_ids=documents,
        support_bounds=torch.stack((
            torch.zeros_like(documents),
            torch.zeros_like(documents),
            sizes[:, 0],
            sizes[:, 1],
        ), 1),
        source_kind_ids=torch.full_like(documents, DRAGON_SOURCE_KIND_ID),
        source_parameter_bytes=parameter_bytes,
        source_parameter_offsets=byte_offsets,
        maximum_scale_count=maximum_scale_count,
        maximum_morton_bit_count=(
            (source.target_coarsest_dimension - 1).bit_length()
            + max(maximum_scale_count - 2, 0)
        ),
        maximum_field_depth=max(
            source.minimum_levels, maximum_scale_count - 1
        ),
        maximum_root_row_count=maximum_root_rows,
        channels=source.channels,
        cells_per_brick=source.cells_per_brick,
    )
    program = PackedAnalyticSourceProgram(
        document_kind_ids=geometry.source_kind_ids,
        document_artifact_ids=parameters[:, 0].to(torch.int64),
        document_parameter_bytes=parameter_bytes,
        document_parameter_offsets=byte_offsets,
        document_float_values=parameter_values,
        document_float_offsets=parameter_offsets,
        document_integer_values=empty_integer_values,
        document_integer_offsets=empty_integer_offsets,
        artifact_float_values=source.artifact_float_values,
        artifact_integer_values=source.artifact_integer_values,
        kind_artifact_descriptors=source.kind_artifact_descriptors,
    )
    return analyze_batched_analytic_sparse_haar(
        geometry,
        program,
        source.workspace,
    )


__all__ = [
    "DragonAnalyticSparseHaarSource",
    "open_source",
    "prepare_batch",
]
