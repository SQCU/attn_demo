"""Tensor products shared by sparse-video publication composition."""

from typing import NamedTuple

import torch

from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_decode import (
    AvcSparseDecodeResult,
    AvcSparsePublicationWorkspace,
    AvcSparseReferenceWorkspace,
)
from .video_sparse_publication_workspace import VideoSparseBatchWorkspace
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_streaming_reconstruction import AvcStreamingMomentWorkspace
from .ztc_rejection import RejectionFamilyConfiguration


class VideoSparsePreparedPublication(NamedTuple):
    """One retained output batch and the workspace which produced it."""

    batch: VideoSparseBatchWorkspace
    streaming: AvcStreamingMomentWorkspace
    execution: AvcSparsePublicationWorkspace
    result: AvcSparseDecodeResult


class VideoSparsePreparedSuperwindow(NamedTuple):
    """One reusable sample program shared by a bounded publication stream."""

    program_slot: int
    first_publication_batch: int
    publication_count: int
    resident: VideoResidentProgramGroup
    reference: AvcSparseReferenceWorkspace
    ready: torch.cuda.Event
    physical_signature: tuple[int, ...]


class VideoSparsePublicationOperands(NamedTuple):
    """Runtime operands for exactly one borrowed publication slot."""

    resident: VideoResidentProgramGroup
    reference: AvcSparseReferenceWorkspace
    streaming: AvcStreamingMomentWorkspace
    sample_ids: torch.Tensor
    document_packet_ids: torch.Tensor
    sampled_packet_ids: torch.Tensor
    demand_begins: torch.Tensor
    demand_terminals: torch.Tensor
    corpus: DirectVideoCorpus
    coefficient_reference: torch.Tensor
    query: object
    scratch: object
    coefficient_budget: int
    scale_count: int
    maximum_morton_bit_count: int
    target_coarsest_dimension: int
    cells_per_brick: int
    epsilon_anchors: torch.Tensor
    epsilon_sampling_seed: int
    epsilon_anchor_probability: float
    epsilon_minimum_log2: float
    epsilon_maximum_log2: float
    rejection: RejectionFamilyConfiguration
    topology_width: int


__all__ = [
    "VideoSparsePreparedPublication",
    "VideoSparsePreparedSuperwindow",
    "VideoSparsePublicationOperands",
]
