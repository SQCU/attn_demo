"""Allocate the counted tensor product used by one direct-video batch."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedSparseHaarWorkspace,
    allocate_sparse_haar_workspace,
    bind_sparse_haar_producer_arena,
)
from .multilod_image_level import coefficient_level_for_image
from .sparse_coefficient_rejection import (
    compile_ground_truth_epsilon_rejection,
)
from .sparse_coefficient_rejection_kernels import (
    allocate_sampled_epsilon_publication_arena,
)
from .video_budgeted_moment_query import (
    compile_budgeted_video_moment_queries,
)
from .video_moment_query import (
    AvcMomentQueryWorkspace,
    allocate_avc_moment_query_workspace,
)
from .video_sparse_coefficient_publication import (
    AvcSparseCoefficientPublicationOperands,
)
from .video_sparse_decode import (
    AvcSparseDecodeWorkspace,
    AvcSparsePublicationWorkspace,
    allocate_avc_sparse_decode_workspace,
    allocate_avc_sparse_publication_workspace,
)
from .video_serial_ring import AvcScheduledVideoProgram


VIDEO_SOURCE_KIND = 3
VIDEO_PROVENANCE_I64_WIDTH = 4


class VideoSparseBatchWorkspace(NamedTuple):
    """Stable batch operands and the six-leaf decoder workspace."""

    sample_ids: torch.Tensor
    image_sizes: torch.Tensor
    levels: torch.Tensor
    document_packet_ids: torch.Tensor
    packet_image_sizes: torch.Tensor
    active_document_count: torch.Tensor
    active_scale_count: torch.Tensor
    relative_epsilon: torch.Tensor
    analysis_relative_epsilon: torch.Tensor
    log_relative_epsilon: torch.Tensor
    rejection_w_own: torch.Tensor
    rejection_w_sibling_deviation: torch.Tensor
    rejection_w_concentration: torch.Tensor
    rejection_budget: torch.Tensor
    rejection_tiebreak_seed: torch.Tensor
    provenance_i64: torch.Tensor
    provenance_offsets: torch.Tensor
    publish_topology: torch.Tensor
    queries: AvcMomentQueryWorkspace
    haar: PackedSparseHaarWorkspace
    publication: AvcSparseCoefficientPublicationOperands


def allocate_video_sparse_batch_workspace(
    reference: torch.Tensor,
    *,
    document_count: int,
    packet_count: int,
    image_height: int,
    image_width: int,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    contribution_rows_per_macroblock_scale: int,
    rejection_minimum_threshold_scale: int,
    rejection_budget_minimum_scale: int,
) -> VideoSparseBatchWorkspace:
    """Allocate from document, packet, budget, and geometry operands only."""

    device = reference.device
    level = coefficient_level_for_image(
        image_height,
        image_width,
        target_coarsest_dimension,
        minimum_levels,
    )
    image_sizes_cpu = torch.tensor(
        ((image_height, image_width),), dtype=torch.int64
    ).expand(document_count, -1)
    levels_cpu = torch.full((document_count,), level, dtype=torch.int64)
    total_budgets = torch.full(
        (document_count,), coefficient_budget, dtype=torch.int64
    )
    work_budgets = torch.div(total_budgets, 2, rounding_mode="floor")
    work = compile_budgeted_video_moment_queries(
        image_sizes_cpu,
        levels_cpu,
        work_budgets,
        maximum_scale_count=scale_count,
        cells_per_brick=cells_per_brick,
        device=device,
    )
    macroblocks = (
        (image_height + 15) // 16 * (image_width + 15) // 16
    )
    contribution_capacity = max(
        document_count
        * scale_count
        * macroblocks
        * contribution_rows_per_macroblock_scale,
        1,
    )
    unique_capacity = max(packet_count * macroblocks, 1)
    queries = allocate_avc_moment_query_workspace(
        reference,
        work_capacity=max(work.group_ids.numel(), 1),
        document_capacity=document_count,
        cells_per_brick=cells_per_brick,
        contribution_capacity=contribution_capacity,
        unique_macroblock_capacity=unique_capacity,
    )
    row_capacity = max(document_count * coefficient_budget, 1)
    haar = allocate_sparse_haar_workspace(
        reference,
        row_capacity=row_capacity,
        work_capacity=max(row_capacity * cells_per_brick, 1),
        text_tile_capacity=1,
        text_point_capacity=1,
        document_capacity=document_count,
        maximum_scale_count=scale_count,
        physical_row_width=3 * 3 * cells_per_brick,
        cells_per_brick=cells_per_brick,
    )
    sample_ids = torch.empty(document_count, dtype=torch.int64, device=device)
    image_sizes = image_sizes_cpu.to(device=device, non_blocking=True).clone()
    levels = levels_cpu.to(device=device, non_blocking=True).clone()
    relative_epsilon = torch.empty(
        document_count, dtype=torch.float32, device=device
    )
    analysis_relative_epsilon = torch.empty_like(relative_epsilon)
    log_relative_epsilon = torch.empty_like(relative_epsilon)
    rejection_weights = torch.empty(
        3, document_count, dtype=torch.float32, device=device
    )
    rejection_integers = torch.empty(
        2, document_count, dtype=torch.int64, device=device
    )
    provenance_i64 = torch.empty(
        document_count,
        VIDEO_PROVENANCE_I64_WIDTH,
        dtype=torch.int64,
        device=device,
    )
    geometry = PackedAnalyticFieldGeometry(
        image_sizes=image_sizes,
        levels=levels,
        relative_epsilon=relative_epsilon,
        analysis_relative_epsilon=analysis_relative_epsilon,
        log_relative_epsilon=log_relative_epsilon,
        support_document_ids=torch.arange(
            document_count, dtype=torch.int64, device=device
        ),
        support_bounds=torch.cat(
            (torch.zeros_like(image_sizes), image_sizes), dim=1
        ),
        source_kind_ids=torch.full(
            (document_count,), VIDEO_SOURCE_KIND, dtype=torch.int64, device=device
        ),
        source_artifact_ids=provenance_i64[:, 3],
        source_parameter_bytes=provenance_i64.view(torch.uint8).reshape(-1),
        source_parameter_offsets=(
            torch.arange(document_count + 1, dtype=torch.int64, device=device)
            * VIDEO_PROVENANCE_I64_WIDTH
            * 8
        ),
        maximum_scale_count=scale_count,
        maximum_morton_bit_count=max(level, 1),
        maximum_root_row_count=(
            target_coarsest_dimension**2 + cells_per_brick - 1
        ) // cells_per_brick,
        channels=3,
        cells_per_brick=cells_per_brick,
    )
    output = bind_sparse_haar_producer_arena(
        geometry,
        haar,
        rejection_w_own=rejection_weights[0],
        rejection_w_sibling_deviation=rejection_weights[1],
        rejection_w_concentration=rejection_weights[2],
        rejection_budget=rejection_integers[0],
        rejection_tiebreak_seed=rejection_integers[1],
        rejection_minimum_threshold_scale=rejection_minimum_threshold_scale,
        rejection_budget_minimum_scale=rejection_budget_minimum_scale,
    )
    document_count_tensor = torch.tensor(
        document_count, dtype=torch.int64, device=device
    )
    active_scale_count = torch.tensor(
        scale_count, dtype=torch.int64, device=device
    )
    publication = AvcSparseCoefficientPublicationOperands(
        geometry=geometry,
        output=output,
        document_count=document_count_tensor,
        active_scale_count=active_scale_count,
        work_group_ids=work.group_ids,
        work_local_units=work.local_units,
        work_group_offsets=work.group_offsets,
    )
    return VideoSparseBatchWorkspace(
        sample_ids=sample_ids,
        image_sizes=image_sizes,
        levels=levels,
        document_packet_ids=torch.empty(
            document_count, dtype=torch.int64, device=device
        ),
        packet_image_sizes=torch.empty(
            packet_count, 2, dtype=torch.int64, device=device
        ),
        active_document_count=document_count_tensor,
        active_scale_count=active_scale_count,
        relative_epsilon=relative_epsilon,
        analysis_relative_epsilon=analysis_relative_epsilon,
        log_relative_epsilon=log_relative_epsilon,
        rejection_w_own=rejection_weights[0],
        rejection_w_sibling_deviation=rejection_weights[1],
        rejection_w_concentration=rejection_weights[2],
        rejection_budget=rejection_integers[0],
        rejection_tiebreak_seed=rejection_integers[1],
        provenance_i64=provenance_i64,
        provenance_offsets=geometry.source_parameter_offsets,
        publish_topology=torch.ones((), dtype=torch.uint8, device=device),
        queries=queries,
        haar=haar,
        publication=publication,
    )


def allocate_video_sparse_execution_workspace(
    program: AvcScheduledVideoProgram,
    batch: VideoSparseBatchWorkspace,
    *,
    packet_capacity: int,
    macroblocks_per_packet: int,
    maximum_macroblock_height: int,
    maximum_macroblock_width: int,
    unspecified_matrix_coefficients: int,
    unspecified_full_range: bool,
    rejection_minimum_threshold_scale: int,
    demand_capacity: int,
) -> AvcSparseDecodeWorkspace:
    """Bind post-lowering storage without changing the batch operands."""

    row_capacity = batch.haar.row_capacity
    document_count = batch.sample_ids.shape[0]
    scale_count = batch.haar.maximum_scale_count
    return allocate_avc_sparse_decode_workspace(
        program,
        batch.queries,
        batch.publication,
        batch.haar,
        compile_ground_truth_epsilon_rejection(
            row_count=row_capacity,
            document_count=document_count,
            scale_count=scale_count,
            minimum_threshold_scale=rejection_minimum_threshold_scale,
        ),
        allocate_sampled_epsilon_publication_arena(
            batch.haar.values,
            row_capacity=row_capacity,
            scale_capacity=scale_count,
            document_capacity=document_count,
        ),
        packet_capacity=packet_capacity,
        macroblocks_per_packet=macroblocks_per_packet,
        maximum_macroblock_height=maximum_macroblock_height,
        maximum_macroblock_width=maximum_macroblock_width,
        unspecified_matrix_coefficients=unspecified_matrix_coefficients,
        unspecified_full_range=unspecified_full_range,
        demand_capacity=demand_capacity,
    )


def allocate_video_sparse_publication_workspace(
    batch: VideoSparseBatchWorkspace,
    *,
    packet_capacity: int,
    unspecified_matrix_coefficients: int,
    unspecified_full_range: bool,
    rejection_minimum_threshold_scale: int,
) -> AvcSparsePublicationWorkspace:
    """Bind one publication batch to an already resident sample program."""

    row_capacity = batch.haar.row_capacity
    document_count = batch.sample_ids.shape[0]
    scale_count = batch.haar.maximum_scale_count
    return allocate_avc_sparse_publication_workspace(
        batch.queries,
        batch.publication,
        batch.haar,
        compile_ground_truth_epsilon_rejection(
            row_count=row_capacity,
            document_count=document_count,
            scale_count=scale_count,
            minimum_threshold_scale=rejection_minimum_threshold_scale,
        ),
        allocate_sampled_epsilon_publication_arena(
            batch.haar.values,
            row_capacity=row_capacity,
            scale_capacity=scale_count,
            document_capacity=document_count,
        ),
        packet_capacity=packet_capacity,
        unspecified_matrix_coefficients=unspecified_matrix_coefficients,
        unspecified_full_range=unspecified_full_range,
    )


__all__ = [
    "VIDEO_SOURCE_KIND",
    "VideoSparseBatchWorkspace",
    "allocate_video_sparse_batch_workspace",
    "allocate_video_sparse_execution_workspace",
    "allocate_video_sparse_publication_workspace",
]
