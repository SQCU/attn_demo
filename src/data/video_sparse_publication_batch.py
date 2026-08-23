"""One source-neutral batch publication from a resident sparse sample program."""

from __future__ import annotations

import torch

from .source_epsilon_sampling_triton import fill_source_epsilon_schedule
from .sparse_coefficient_rejection_kernels import draw_rejection_operands
from .video_moment_query import compile_avc_moment_demand_out
from .video_sparse_decode import (
    AvcSparseDecodeResult,
    AvcSparsePublicationWorkspace,
    AvcSparseReferenceWorkspace,
    AvcSparseSampleWorkspace,
    publish_avc_sparse_coefficients_from_samples_out,
    reconstruct_avc_sparse_sample_program_out,
)
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_sparse_publication_workspace import VideoSparseBatchWorkspace
from .ztc_rejection import RejectionFamilyConfiguration


def stage_video_sparse_publication_operands_out(
    batch: VideoSparseBatchWorkspace,
    *,
    sample_ids: torch.Tensor,
    document_packet_ids: torch.Tensor,
    demand_begins: torch.Tensor,
    demand_terminals: torch.Tensor,
    sampled_packet_ids: torch.Tensor,
    image_height: int,
    image_width: int,
    media_id: int,
    artifact_id: int,
    epsilon_anchors: torch.Tensor,
    epsilon_sampling_seed: int,
    epsilon_anchor_probability: float,
    epsilon_minimum_log2: float,
    epsilon_maximum_log2: float,
    rejection: RejectionFamilyConfiguration,
) -> VideoSparseBatchWorkspace:
    """Fill only scheduled document, epsilon, rejection, and provenance rows."""

    query = batch.query
    documents = sample_ids.numel()
    query.active_document_count.fill_(documents)
    query.sample_ids[:documents].copy_(sample_ids, non_blocking=True)
    query.document_packet_ids[:documents].copy_(
        document_packet_ids, non_blocking=True
    )
    demand_count = demand_begins.numel()
    query.active_demand_count.fill_(demand_count)
    query.demand_begins[:demand_count].copy_(
        demand_begins, non_blocking=True
    )
    query.demand_terminals[:demand_count].copy_(
        demand_terminals, non_blocking=True
    )
    query.packet_image_sizes[:, 0].fill_(image_height)
    query.packet_image_sizes[:, 1].fill_(image_width)
    batch.analysis_relative_epsilon[:documents].fill_(
        2.0**epsilon_minimum_log2
    )
    fill_source_epsilon_schedule(
        query.sample_ids[:documents],
        epsilon_anchors,
        batch.relative_epsilon[:documents],
        batch.log_relative_epsilon[:documents],
        sampling_seed=epsilon_sampling_seed,
        anchor_probability=epsilon_anchor_probability,
        minimum_log2=epsilon_minimum_log2,
        maximum_log2=epsilon_maximum_log2,
    )
    rejection_operands = draw_rejection_operands(
        query.sample_ids,
        sampling_seed=rejection.sampling_seed,
        w_own_bounds=rejection.w_own_bounds,
        w_sibling_deviation_bounds=rejection.w_sibling_deviation_bounds,
        w_concentration_bounds=rejection.w_concentration_bounds,
        budget_bounds=rejection.budget_bounds,
    )
    batch.rejection_w_own[:documents].copy_(rejection_operands[0])
    batch.rejection_w_sibling_deviation[:documents].copy_(
        rejection_operands[1]
    )
    batch.rejection_w_concentration[:documents].copy_(
        rejection_operands[2]
    )
    batch.rejection_budget[:documents].copy_(rejection_operands[3])
    batch.rejection_tiebreak_seed[:documents].copy_(rejection_operands[4])
    provenance = batch.provenance_i64[:documents]
    provenance[:, 0].copy_(query.sample_ids[:documents])
    provenance[:, 1].fill_(media_id)
    provenance[:, 2].copy_(sampled_packet_ids)
    provenance[:, 3].fill_(artifact_id)
    return batch


def publish_video_sparse_batch_out(
    resident: VideoResidentProgramGroup,
    references: AvcSparseReferenceWorkspace,
    samples: AvcSparseSampleWorkspace,
    batch: VideoSparseBatchWorkspace,
    workspace: AvcSparsePublicationWorkspace,
    picture_parameter_sets: torch.Tensor,
    *,
    topology_macroblocks_per_packet: int,
) -> AvcSparseDecodeResult:
    """Compile, reconstruct, and publish one batch-local counted relation."""

    query = batch.query
    compile_avc_moment_demand_out(
        query.queries,
        image_sizes=query.image_sizes,
        levels=query.levels,
        document_packet_ids=query.document_packet_ids,
        active_document_count=query.active_document_count,
        active_scale_count=query.active_scale_count,
        work_group_ids=query.work.group_ids,
        work_local_units=query.work.local_units,
        publish_topology=query.publish_topology,
        topology_macroblocks_per_packet=topology_macroblocks_per_packet,
    )
    sample_program = reconstruct_avc_sparse_sample_program_out(
        resident.program,
        query.queries,
        query.demand_begins,
        query.demand_terminals,
        query.active_demand_count,
        query.packet_image_sizes,
        picture_parameter_sets,
        references.references,
        samples,
    )
    return publish_avc_sparse_coefficients_from_samples_out(
        resident.program,
        query.queries,
        sample_program,
        query.packet_image_sizes,
        query.document_packet_ids,
        query.active_document_count,
        workspace,
    )


__all__ = [
    "publish_video_sparse_batch_out",
    "stage_video_sparse_publication_operands_out",
]
