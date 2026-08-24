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
)
from .ztc_rejection import RejectionFamilyConfiguration


class VideoSparseSourceSlot(NamedTuple):
    sample_ids: torch.Tensor
    reuse_event: torch.cuda.Event
    acquired: bool


class VideoSparseSourceParameters(NamedTuple):
    """Invariant resources and configured bounds shared by source states."""

    coefficient_reference: torch.Tensor
    corpus: DirectVideoCorpus
    rejection_family: RejectionFamilyConfiguration
    serialization: ImageCoefficientSerialization
    document_capacity: int
    scale_capacity: int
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


class VideoSparseDocumentSource(NamedTuple):
    """One immutable control value around caller-owned tensor arenas."""

    device: torch.device
    stream: torch.cuda.Stream
    parameters: VideoSparseSourceParameters
    plan: DirectVideoSourcePlan | None
    resident_horizon: VideoSparseHorizon | None
    program_superwindows: tuple[
        VideoSparsePreparedSuperwindow | None,
        VideoSparsePreparedSuperwindow | None,
    ]
    publication_slots: tuple[
        VideoSparsePreparedPublication | None,
        VideoSparsePreparedPublication | None,
    ]
    publication_signatures: tuple[
        tuple[int, ...] | None,
        tuple[int, ...] | None,
    ]
    publication_ready_events: tuple[torch.cuda.Event, torch.cuda.Event]
    slots: tuple[VideoSparseSourceSlot, VideoSparseSourceSlot]
    next_slot: int
    next_presentation_row: int
    maximum_public_metadata_rows_per_document: int


def video_sparse_source_state(
    source: VideoSparseDocumentSource,
    *,
    plan: DirectVideoSourcePlan | None,
    resident_horizon: VideoSparseHorizon | None,
    program_superwindows: tuple[
        VideoSparsePreparedSuperwindow | None,
        VideoSparsePreparedSuperwindow | None,
    ],
    publication_slots: tuple[
        VideoSparsePreparedPublication | None,
        VideoSparsePreparedPublication | None,
    ],
    publication_signatures: tuple[
        tuple[int, ...] | None,
        tuple[int, ...] | None,
    ],
    slots: tuple[VideoSparseSourceSlot, VideoSparseSourceSlot],
    next_slot: int,
    next_presentation_row: int,
) -> VideoSparseDocumentSource:
    """Construct the next source value from every dynamic state column."""

    return VideoSparseDocumentSource(
        device=source.device,
        stream=source.stream,
        parameters=source.parameters,
        plan=plan,
        resident_horizon=resident_horizon,
        program_superwindows=program_superwindows,
        publication_slots=publication_slots,
        publication_signatures=publication_signatures,
        publication_ready_events=source.publication_ready_events,
        slots=slots,
        next_slot=next_slot,
        next_presentation_row=next_presentation_row,
        maximum_public_metadata_rows_per_document=(
            source.maximum_public_metadata_rows_per_document
        ),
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
    "VideoSparseSourceSlot",
    "video_sparse_source_state",
]
