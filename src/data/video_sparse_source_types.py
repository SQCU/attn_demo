"""Value products for functional sparse-video source transitions."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .analytic_sparse_haar import PackedSparseHaarCoefficients
from .image_serialization import ImageCoefficientSerialization
from .video_serial_ring import StagedAvcSerialProgram
from .video_source_plan import DirectVideoSourcePlan
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_decode import AvcSparsePublicationWorkspace
from .video_sparse_horizon import VideoSparseHorizon
from .video_sparse_prepared_types import (
    VideoSparsePreparedPublication,
    VideoSparsePreparedSuperwindow,
    VideoSparsePublicationArena,
)
from .ztc_rejection import RejectionFamilyConfiguration


class VideoSparseSourceSlot(NamedTuple):
    sample_ids: torch.Tensor
    reuse_event: torch.cuda.Event


class VideoSparseSourceParameters(NamedTuple):
    """Invariant resources and configured bounds shared by source states."""

    coefficient_reference: torch.Tensor
    corpus: DirectVideoCorpus
    rejection_family: RejectionFamilyConfiguration
    serialization: ImageCoefficientSerialization
    document_capacity: int
    scale_capacity: int
    maximum_morton_bit_count: int
    correction_row_capacity: int
    correction_work_capacity: int
    target_coarsest_dimension: int
    minimum_levels: int
    population_stride: int
    decode_span: int
    sampling_seed: int
    program_window_documents: int
    publication_window_documents: int
    nal_rows_per_packet: int
    entropy_lanes_per_packet: int
    unspecified_matrix_coefficients: int
    unspecified_full_range: bool
    epsilon_sampling_seed: int
    epsilon_anchor_probability: float
    epsilon_minimum_log2: float
    epsilon_maximum_log2: float
    epsilon_anchors: torch.Tensor


class VideoSparseSourceResources(NamedTuple):
    """Opened corpus and empty physical slots before a future plan exists."""

    device: torch.device
    stream: torch.cuda.Stream
    parameters: VideoSparseSourceParameters
    slots: tuple[VideoSparseSourceSlot, VideoSparseSourceSlot]
    maximum_public_metadata_rows_per_document: int


class VideoSparseDocumentSource(NamedTuple):
    """Runnable source: every physical slot is allocated and populated."""

    resources: VideoSparseSourceResources
    plan: DirectVideoSourcePlan
    resident_horizon: VideoSparseHorizon
    program_superwindows: tuple[VideoSparsePreparedSuperwindow, ...]
    publication_arenas: tuple[
        VideoSparsePublicationArena, VideoSparsePublicationArena
    ]
    publication_slots: tuple[
        VideoSparsePreparedPublication, VideoSparsePreparedPublication
    ]
    next_slot: int
    next_presentation_row: int

    @property
    def device(self) -> torch.device:
        return self.resources.device

    @property
    def stream(self) -> torch.cuda.Stream:
        return self.resources.stream

    @property
    def parameters(self) -> VideoSparseSourceParameters:
        return self.resources.parameters

    @property
    def slots(self) -> tuple[VideoSparseSourceSlot, VideoSparseSourceSlot]:
        return self.resources.slots

    @property
    def maximum_public_metadata_rows_per_document(self) -> int:
        return self.resources.maximum_public_metadata_rows_per_document


def video_sparse_source_state(
    source: VideoSparseDocumentSource,
    *,
    resident_horizon: VideoSparseHorizon,
    program_superwindows: tuple[VideoSparsePreparedSuperwindow, ...],
    publication_slots: tuple[
        VideoSparsePreparedPublication, VideoSparsePreparedPublication
    ],
    next_slot: int,
    next_presentation_row: int,
) -> VideoSparseDocumentSource:
    """Construct the next source value from every dynamic state column."""

    return VideoSparseDocumentSource(
        resources=source.resources,
        plan=source.plan,
        resident_horizon=resident_horizon,
        program_superwindows=program_superwindows,
        publication_arenas=source.publication_arenas,
        publication_slots=publication_slots,
        next_slot=next_slot,
        next_presentation_row=next_presentation_row,
    )


class AcquiredVideoSparseBatch(NamedTuple):
    slot_index: int
    sample_ids: torch.Tensor
    presentation_begin: int
    document_count: int


class StagedVideoSparseBatch(NamedTuple):
    slot_index: int
    sample_ids: torch.Tensor
    presentation_begin: int
    document_count: int
    maximum_scale_count: int
    program: StagedAvcSerialProgram
    coefficients: PackedSparseHaarCoefficients
    execution: AvcSparsePublicationWorkspace
    ready_event: torch.cuda.Event
    program_slot: int
    publication_id: int


__all__ = [
    "AcquiredVideoSparseBatch",
    "StagedVideoSparseBatch",
    "VideoSparseDocumentSource",
    "VideoSparseSourceParameters",
    "VideoSparseSourceResources",
    "VideoSparseSourceSlot",
    "video_sparse_source_state",
]
