"""Issue one logical coefficient publication into one borrowed arena."""

from __future__ import annotations

import torch

from .multilod_image_level import coefficient_level_for_image
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_decode import (
    allocate_avc_sparse_publication_scratch,
)
from .video_sparse_prepared_types import (
    VideoSparsePreparedPublication,
    VideoSparsePreparedSuperwindow,
    VideoSparsePublicationOperands,
)
from .video_sparse_publication_slot import (
    prepare_video_sparse_publication_slot,
)
from .video_sparse_query_workspace import allocate_video_sparse_query_workspace
from .video_streaming_reconstruction import (
    allocate_avc_streaming_moment_workspace,
)
from .ztc_rejection import RejectionFamilyConfiguration


def video_sparse_publication_signature(
    window: VideoSparsePreparedSuperwindow,
    corpus: DirectVideoCorpus,
    *,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    packet_capacity: int,
    publication_document_capacity: int,
) -> tuple[int, ...]:
    """Return the exact physical requirements of one publication arena."""

    media_id = window.resident.plan.media_id
    return (
        packet_capacity,
        int(corpus.image_sizes[media_id, 0]),
        int(corpus.image_sizes[media_id, 1]),
        coefficient_budget,
        scale_count,
        target_coarsest_dimension,
        minimum_levels,
        cells_per_brick,
        publication_document_capacity,
    )


def video_sparse_publication_demand_spans(
    window: VideoSparsePreparedSuperwindow,
    program_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return selected causal intervals in packet order."""

    demand = window.resident.plan.demand
    demand_ids = torch.unique(
        demand.sampled_demand_ids[program_rows], sorted=True
    )
    offsets = demand.demand_access_unit_offsets
    begins = offsets[demand_ids]
    terminals = offsets[demand_ids + 1]
    order = torch.argsort(begins, stable=True)
    begins = begins[order]
    terminals = terminals[order]
    return begins, terminals


def prepare_video_sparse_publication(
    window: VideoSparsePreparedSuperwindow,
    corpus: DirectVideoCorpus,
    *,
    sample_ids: torch.Tensor,
    document_packet_ids: torch.Tensor,
    sampled_packet_ids: torch.Tensor,
    demand_begins: torch.Tensor,
    demand_terminals: torch.Tensor,
    coefficient_reference: torch.Tensor,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    unspecified_matrix_coefficients: int,
    unspecified_full_range: bool,
    epsilon_anchors: torch.Tensor,
    epsilon_sampling_seed: int,
    epsilon_anchor_probability: float,
    epsilon_minimum_log2: float,
    epsilon_maximum_log2: float,
    rejection: RejectionFamilyConfiguration,
    prior: VideoSparsePreparedPublication | None,
    packet_capacity: int,
    publication_document_capacity: int,
) -> VideoSparsePreparedPublication:
    """Evaluate one publication while retaining at most one borrowed output."""

    media_id = window.resident.plan.media_id
    image_height = int(corpus.image_sizes[media_id, 0])
    image_width = int(corpus.image_sizes[media_id, 1])
    reference = window.resident.program.decoded.topology.macroblocks
    topology_width = (
        corpus.maximum_macroblock_width * corpus.maximum_macroblock_height
    )
    query = (
        allocate_video_sparse_query_workspace(
            reference,
            document_count=publication_document_capacity,
            packet_count=packet_capacity,
            image_height=image_height,
            image_width=image_width,
            coefficient_budget=coefficient_budget // 2,
            scale_count=scale_count,
            target_coarsest_dimension=target_coarsest_dimension,
            minimum_levels=minimum_levels,
            cells_per_brick=cells_per_brick,
            target_macroblock_capacity=(
                publication_document_capacity * topology_width
            ),
        )
        if prior is None
        else prior.batch.query
    )
    scratch = (
        allocate_avc_sparse_publication_scratch(
            query.queries,
            packet_capacity=packet_capacity,
            unspecified_matrix_coefficients=unspecified_matrix_coefficients,
            unspecified_full_range=unspecified_full_range,
        )
        if prior is None
        else prior.execution.scratch
    )
    streaming = (
        allocate_avc_streaming_moment_workspace(
            query.queries,
            packet_capacity=packet_capacity,
            macroblocks_per_packet=topology_width,
            maximum_macroblock_height=corpus.maximum_macroblock_height,
        )
        if prior is None
        else prior.streaming
    )
    maximum_morton_bit_count = coefficient_level_for_image(
        image_height,
        image_width,
        target_coarsest_dimension,
        minimum_levels,
    )
    return prepare_video_sparse_publication_slot(
        prior,
        VideoSparsePublicationOperands(
            resident=window.resident,
            reference=window.reference,
            streaming=streaming,
            sample_ids=sample_ids,
            document_packet_ids=document_packet_ids,
            sampled_packet_ids=sampled_packet_ids,
            demand_begins=demand_begins,
            demand_terminals=demand_terminals,
            corpus=corpus,
            coefficient_reference=coefficient_reference,
            query=query,
            scratch=scratch,
            coefficient_budget=coefficient_budget,
            scale_count=scale_count,
            maximum_morton_bit_count=maximum_morton_bit_count,
            target_coarsest_dimension=target_coarsest_dimension,
            cells_per_brick=cells_per_brick,
            epsilon_anchors=epsilon_anchors,
            epsilon_sampling_seed=epsilon_sampling_seed,
            epsilon_anchor_probability=epsilon_anchor_probability,
            epsilon_minimum_log2=epsilon_minimum_log2,
            epsilon_maximum_log2=epsilon_maximum_log2,
            rejection=rejection,
            topology_width=topology_width,
        ),
    )


__all__ = [
    "prepare_video_sparse_publication",
    "video_sparse_publication_demand_spans",
    "video_sparse_publication_signature",
]
