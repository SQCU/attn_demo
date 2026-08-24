"""Tensor products shared by sparse-video publication composition."""

from typing import NamedTuple

import torch

from .video_decode_compiler import CompiledVideoDecodeSchedule
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_decode import (
    AvcSparseDecodeResult,
    AvcSparsePublicationScratch,
    AvcSparsePublicationWorkspace,
)
from .video_sparse_brick_workspace import VideoSparseBrickWorkspace
from .video_sparse_publication_workspace import VideoSparseBatchWorkspace
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_sparse_superwindow import VideoSparseProgramSuperwindow
from .ztc_rejection import RejectionFamilyConfiguration


class VideoSparsePreparedPublication(NamedTuple):
    """One retained output batch and the workspace which produced it."""

    batch: VideoSparseBatchWorkspace
    execution: AvcSparsePublicationWorkspace
    result: AvcSparseDecodeResult


class VideoSparsePreparedSuperwindow(NamedTuple):
    """One resident syntax/reference program shared by a publication stream."""

    program_slot: int
    first_publication_batch: int
    publication_count: int
    resident: VideoResidentProgramGroup
    program: VideoSparseProgramSuperwindow
    ready: torch.cuda.Event
    physical_signature: tuple[int, ...]


class VideoSparsePublicationOperands(NamedTuple):
    """Runtime operands for exactly one borrowed publication slot."""

    publication_id: int
    resident: VideoResidentProgramGroup
    program: VideoSparseProgramSuperwindow
    decoding: CompiledVideoDecodeSchedule
    scheduled_sample_ids: torch.Tensor
    corpus: DirectVideoCorpus
    coefficient_reference: torch.Tensor
    bricks: VideoSparseBrickWorkspace
    scratch: AvcSparsePublicationScratch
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


__all__ = [
    "VideoSparsePreparedPublication",
    "VideoSparsePreparedSuperwindow",
    "VideoSparsePublicationOperands",
]
