"""Tensor products shared by sparse-video publication composition."""

from typing import NamedTuple

import torch

from .video_decode_compiler import CompiledVideoDecodeSchedule
from .video_sparse_corpus import DirectVideoCorpus
from .video_source_plan import DirectVideoPublicationRelation
from .video_sparse_decode import (
    AvcSparseDecodeResult,
    AvcSparsePublicationWorkspace,
)
from .video_sparse_brick_schedule import CompiledVideoSparseBrickSchedule
from .video_sparse_publication_workspace import VideoSparseBatchWorkspace
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_sparse_superwindow import VideoSparseProgramSuperwindow


class VideoSparsePreparedPublication(NamedTuple):
    """One retained output batch and the workspace which produced it."""

    publication_id: int
    arena: "VideoSparsePublicationArena"
    batch: VideoSparseBatchWorkspace
    execution: AvcSparsePublicationWorkspace
    result: AvcSparseDecodeResult


class VideoSparsePreparedSuperwindow(NamedTuple):
    """One resident syntax/reference program shared by a publication stream."""

    program_slot: int
    first_publication_batch: int
    publication_count: int
    resident: VideoResidentProgramGroup
    arena: VideoSparseProgramSuperwindow
    program: VideoSparseProgramSuperwindow
    ready: torch.cuda.Event


class VideoSparsePublicationArena(NamedTuple):
    """One physical publication slot allocated before source execution."""

    batch: VideoSparseBatchWorkspace
    execution: AvcSparsePublicationWorkspace
    ready: torch.cuda.Event


class VideoSparsePublicationOperands(NamedTuple):
    """Runtime operands for exactly one borrowed publication slot."""

    publication_id: int
    resident: VideoResidentProgramGroup
    program: VideoSparseProgramSuperwindow
    decoding: CompiledVideoDecodeSchedule
    publication: DirectVideoPublicationRelation
    corpus: DirectVideoCorpus
    brick_schedule: CompiledVideoSparseBrickSchedule
    scale_count: int
    epsilon_anchors: torch.Tensor
    epsilon_sampling_seed: int
    epsilon_anchor_probability: float
    epsilon_minimum_log2: float
    epsilon_maximum_log2: float


__all__ = [
    "VideoSparsePreparedPublication",
    "VideoSparsePreparedSuperwindow",
    "VideoSparsePublicationArena",
    "VideoSparsePublicationOperands",
]
