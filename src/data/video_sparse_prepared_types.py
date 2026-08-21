"""Tensor products shared by sparse-video publication composition."""

from typing import NamedTuple

import torch

from .video_decode_compiler import CompiledVideoDecodeSchedule
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_decode import (
    AvcSparseDecodeResult,
    AvcSparsePublicationWorkspace,
)
from .video_sparse_publication_workspace import VideoSparseBatchWorkspace
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_sparse_superwindow import VideoSparseSampleSuperwindow
from .ztc_rejection import RejectionFamilyConfiguration


class VideoSparsePreparedPublication(NamedTuple):
    """One retained output batch and the workspace which produced it."""

    batch: VideoSparseBatchWorkspace
    execution: AvcSparsePublicationWorkspace
    result: AvcSparseDecodeResult


class VideoSparsePreparedSuperwindow(NamedTuple):
    """One reusable sample program and every publication which consumes it."""

    program_slot: int
    first_publication_batch: int
    resident: VideoResidentProgramGroup
    sample: VideoSparseSampleSuperwindow
    publications: tuple[VideoSparsePreparedPublication, ...]
    ready: torch.cuda.Event
    physical_signature: tuple[int, ...]


class VideoSparsePublicationProgramOperands(NamedTuple):
    """Runtime operands shared by the straight-line publication program."""

    first_publication: int
    resident: VideoResidentProgramGroup
    sample: VideoSparseSampleSuperwindow
    decoding: CompiledVideoDecodeSchedule
    scheduled_sample_ids: torch.Tensor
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
    "VideoSparsePublicationProgramOperands",
]
