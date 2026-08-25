"""One source-neutral batch publication from a resident sparse sample program."""

from __future__ import annotations

import torch

from .source_epsilon_sampling_triton import fill_source_epsilon_schedule
from .video_sparse_decode import (
    AvcSparseDecodeResult,
    AvcSparsePublicationWorkspace,
    decode_avc_sparse_coefficients_out,
    resolve_avc_sparse_samples_out,
)
from .video_sparse_demand import initialize_avc_sparse_demand_relation_out
from .video_sparse_brick_demand_workspace import (
    append_video_sparse_brick_demands_out,
)
from .video_sparse_sample_moments import compile_avc_sparse_sample_moments_out
from .video_document_color import compile_avc_document_color_transforms_out
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_sparse_superwindow import VideoSparseProgramSuperwindow
from .video_sparse_publication_workspace import VideoSparseBatchWorkspace


def stage_video_sparse_publication_operands_out(
    batch: VideoSparseBatchWorkspace,
    *,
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
    rejection_w_own: torch.Tensor,
    rejection_w_sibling_deviation: torch.Tensor,
    rejection_w_concentration: torch.Tensor,
    rejection_budget: torch.Tensor,
    rejection_tiebreak_seed: torch.Tensor,
) -> VideoSparseBatchWorkspace:
    """Fill only scheduled document, epsilon, rejection, and provenance rows."""

    bricks = batch.bricks
    documents = bricks.sample_ids.numel()
    geometry = batch.publication.geometry
    geometry.support_bounds[:, :2].zero_()
    geometry.support_bounds[:, 2].fill_(image_height)
    geometry.support_bounds[:, 3].fill_(image_width)
    batch.analysis_relative_epsilon[:documents].fill_(
        2.0**epsilon_minimum_log2
    )
    fill_source_epsilon_schedule(
        bricks.sample_ids[:documents],
        epsilon_anchors,
        batch.relative_epsilon[:documents],
        batch.log_relative_epsilon[:documents],
        sampling_seed=epsilon_sampling_seed,
        anchor_probability=epsilon_anchor_probability,
        minimum_log2=epsilon_minimum_log2,
        maximum_log2=epsilon_maximum_log2,
    )
    batch.rejection_w_own[:documents].copy_(rejection_w_own)
    batch.rejection_w_sibling_deviation[:documents].copy_(
        rejection_w_sibling_deviation
    )
    batch.rejection_w_concentration[:documents].copy_(
        rejection_w_concentration
    )
    batch.rejection_budget[:documents].copy_(rejection_budget)
    batch.rejection_tiebreak_seed[:documents].copy_(
        rejection_tiebreak_seed
    )
    provenance = batch.provenance_i64[:documents]
    provenance[:, 0].copy_(bricks.sample_ids[:documents])
    provenance[:, 1].fill_(media_id)
    provenance[:, 2].copy_(sampled_packet_ids)
    provenance[:, 3].fill_(artifact_id)
    return batch


def publish_video_sparse_batch_out(
    resident: VideoResidentProgramGroup,
    program: VideoSparseProgramSuperwindow,
    batch: VideoSparseBatchWorkspace,
    workspace: AvcSparsePublicationWorkspace,
) -> AvcSparseDecodeResult:
    """Compile batch-local moments and call the shared publication functional."""

    bricks = batch.bricks
    samples = workspace.samples
    initialize_avc_sparse_demand_relation_out(
        samples.demand, samples.samples.states
    )
    append_video_sparse_brick_demands_out(
        bricks,
        samples.demand,
        resident.program.decoded,
        program.reference.references,
    )
    resolve_avc_sparse_samples_out(
        resident.program,
        samples.demand,
        program.reference.references,
        bricks.packet_image_sizes,
        samples,
    )
    compile_avc_sparse_sample_moments_out(
        samples.demand,
        samples.samples,
        bricks.packet_image_sizes,
        samples.moments,
    )
    compile_avc_document_color_transforms_out(
        resident.program.decoded,
        bricks.document_packet_ids,
        bricks.active_document_count,
        workspace.color,
        batch.color_transforms,
    )
    return decode_avc_sparse_coefficients_out(
        resident.program,
        bricks,
        bricks.packet_image_sizes,
        bricks.document_packet_ids,
        bricks.active_document_count,
        batch.color_transforms,
        program.reference.references,
        workspace,
    )


__all__ = [
    "publish_video_sparse_batch_out",
    "stage_video_sparse_publication_operands_out",
]
