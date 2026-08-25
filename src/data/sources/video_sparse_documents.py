"""Direct encoded-video source for open-depth sparse coefficient documents."""

from __future__ import annotations

from collections.abc import Mapping
import math

import torch

from src.data.image_serialization import ImageCoefficientSerialization
from src.data.multilod_image_level import coefficient_level_for_image
from src.data.video_manifest import load_video_population
from src.data.video_packet_transport import close_video_packet_descriptors
from src.data.video_sparse_corpus import open_direct_video_corpus
from src.data.video_sparse_horizon import release_video_sparse_horizon
from src.data.video_sparse_source_execution import (
    issue_program_superwindow,
    plan_sample_ids,
    schedule_video_sparse_publication,
)
from src.data.ztc_rejection import RejectionFamilyConfiguration
from src.data.video_sparse_source_types import (
    AcquiredVideoSparseBatch,
    StagedVideoSparseBatch,
    VideoSparseDocumentSource,
    VideoSparseSourceParameters,
    VideoSparseSourceResources,
    VideoSparseSourceSlot,
    video_sparse_source_state,
)


def _mapping(values: object) -> Mapping[str, object]:
    return values if isinstance(values, Mapping) else vars(values)


def _open_populations(
    values: Mapping[str, object],
) -> tuple[tuple[object, ...], ...]:
    return tuple(
        load_video_population(
            str(_mapping(population)["manifest"]),
            str(_mapping(population)["media_root"]),
        )
        for population in values["video_populations"]
    )


def _empty_slot(
    document_capacity: int,
    device: torch.device,
) -> VideoSparseSourceSlot:
    reuse = torch.cuda.Event(blocking=False)
    reuse.record(torch.cuda.current_stream(device))
    return VideoSparseSourceSlot(
        sample_ids=torch.empty(
            document_capacity, dtype=torch.int64, pin_memory=True
        ),
        reuse_event=reuse,
    )


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
    rejection_configuration: RejectionFamilyConfiguration,
) -> VideoSparseSourceResources:
    """Open invariant corpus resources; future planning constructs execution."""

    values = _mapping(config)
    direct = _mapping(values["direct_video"])
    workspace = _mapping(values["workspace"])
    epsilon = _mapping(values["relative_epsilon_schedule"])
    scale_depth = _mapping(values["scale_depth"])
    populations = _open_populations(values)
    corpus = open_direct_video_corpus(populations, device)
    document_capacity = int(workspace["initial_document_capacity"])
    stream = torch.cuda.Stream(device=device)
    target_coarsest_dimension = int(
        scale_depth["target_coarsest_dimension"]
    )
    minimum_levels = int(scale_depth["minimum_levels"])
    maximum_morton_bit_count = max(
        coefficient_level_for_image(
            int(corpus.image_sizes[media, 0]),
            int(corpus.image_sizes[media, 1]),
            target_coarsest_dimension,
            minimum_levels,
        )
        for media in range(corpus.image_sizes.shape[0])
    )
    resources = VideoSparseSourceResources(
        device=device,
        stream=stream,
        parameters=VideoSparseSourceParameters(
            coefficient_reference=torch.empty(
                (), dtype=getattr(torch, str(values["dtype"])), device=device
            ),
            corpus=corpus,
            rejection_family=rejection_configuration,
            serialization=serialization,
            document_capacity=document_capacity,
            maximum_morton_bit_count=maximum_morton_bit_count,
            target_coarsest_dimension=target_coarsest_dimension,
            minimum_levels=minimum_levels,
            population_stride=int(values["population_stride"]),
            decode_span=int(values["decode_span"]),
            sampling_seed=int(values["video_sampling_seed"]),
            program_window_documents=int(
                direct["program_window_documents"]
            ),
            publication_window_documents=int(
                direct["publication_window_documents"]
            ),
            nal_rows_per_packet=int(direct["nal_rows_per_packet"]),
            entropy_lanes_per_packet=int(
                direct["entropy_lanes_per_packet"]
            ),
            unspecified_matrix_coefficients=int(
                direct["unspecified_matrix_coefficients"]
            ),
            unspecified_full_range=bool(direct["unspecified_full_range"]),
            epsilon_sampling_seed=int(epsilon["sampling_seed"]),
            epsilon_anchor_probability=float(epsilon["anchor_probability"]),
            epsilon_minimum_log2=math.log2(float(epsilon["minimum"])),
            epsilon_maximum_log2=math.log2(float(epsilon["maximum"])),
            epsilon_anchors=torch.tensor(
                tuple(float(value) for value in epsilon["anchors"]),
                dtype=torch.float32,
                device=device,
            ),
        ),
        slots=(
            _empty_slot(document_capacity, device),
            _empty_slot(document_capacity, device),
        ),
        maximum_public_metadata_rows_per_document=0,
    )
    stream.wait_stream(torch.cuda.current_stream(device))
    return resources


def acquire_batch(
    source: VideoSparseDocumentSource,
    document_count: int,
) -> tuple[VideoSparseDocumentSource, AcquiredVideoSparseBatch]:
    index = source.next_slot
    slot = source.slots[index]
    source.stream.wait_event(slot.reuse_event)
    return (
        video_sparse_source_state(
            source,
            resident_horizon=source.resident_horizon,
            program_superwindows=source.program_superwindows,
            publication_slots=source.publication_slots,
            next_slot=(index + 1) % len(source.slots),
            next_presentation_row=(
                source.next_presentation_row + document_count
            ),
        ),
        AcquiredVideoSparseBatch(
            slot_index=index,
            sample_ids=slot.sample_ids.narrow(0, 0, document_count),
            presentation_begin=source.next_presentation_row,
            document_count=document_count,
        ),
    )


def stage_batch(
    source: VideoSparseDocumentSource,
    acquired: AcquiredVideoSparseBatch,
    maximum_scale_count: int,
) -> tuple[VideoSparseDocumentSource, StagedVideoSparseBatch]:
    presentation = acquired.presentation_begin
    publication_id = int(
        source.plan.decoding.sample_publication_batch_ids[presentation]
    )
    prepared = source.publication_slots[publication_id % 2]
    scheduled_program_slot = int(
        source.plan.decoding.demand_slot_ids[
            source.plan.decoding.demand.sampled_demand_ids[presentation]
        ]
    )
    return source, StagedVideoSparseBatch(
        slot_index=acquired.slot_index,
        sample_ids=acquired.sample_ids,
        presentation_begin=acquired.presentation_begin,
        document_count=acquired.document_count,
        maximum_scale_count=maximum_scale_count,
        program=source.program_superwindows[
            scheduled_program_slot % len(source.program_superwindows)
        ].resident.staged_program,
        execution=prepared.execution,
        coefficients=prepared.result.coefficients,
        ready_event=prepared.arena.ready,
        program_slot=scheduled_program_slot,
        publication_id=publication_id,
    )


def retire_batch(source: VideoSparseDocumentSource, staged):
    torch.cuda.current_stream(source.device).wait_event(staged.ready_event)
    return source, staged.coefficients


def release_batch(
    source: VideoSparseDocumentSource,
    staged: StagedVideoSparseBatch,
    consumer_stream: torch.cuda.Stream,
) -> VideoSparseDocumentSource:
    source.slots[staged.slot_index].reuse_event.record(consumer_stream)
    resident = source.plan.resident_groups[staged.program_slot]
    terminal_publication = (
        resident.first_publication_batch + resident.publication_count - 1
    )
    successor_program = staged.program_slot + len(
        source.program_superwindows
    )
    if (
        staged.publication_id == terminal_publication
        and successor_program < len(source.plan.resident_groups)
    ):
        source, _window = issue_program_superwindow(
            source,
            successor_program,
        )
    next_publication = staged.publication_id + 2
    publication_count = (
        source.plan.decoding.publication_sample_offsets.numel() - 1
    )
    if next_publication < publication_count:
        source.stream.wait_event(
            source.slots[next_publication % 2].reuse_event
        )
        source = schedule_video_sparse_publication(
            source, next_publication
        )
    return source


def statistics(source, coefficients, document_row_counts):
    del coefficients
    programs = source.program_superwindows
    return {
        "video_mean_sparse_rows": document_row_counts.to(
            torch.float32
        ).mean(),
        "video_correction_unique_rows": torch.stack(tuple(
            window.program.samples.demand.unique_count
            for window in programs
        )).sum(),
        "video_correction_live_tasks": torch.stack(tuple(
            window.program.samples.samples.live_task_count
            for window in programs
        )).sum(),
        "video_correction_completed_tasks": torch.stack(tuple(
            window.program.samples.samples.completed_task_count
            for window in programs
        )).sum(),
    }


def close_source(
    source: VideoSparseSourceResources | VideoSparseDocumentSource,
) -> None:
    resources = (
        source.resources
        if isinstance(source, VideoSparseDocumentSource)
        else source
    )
    if isinstance(source, VideoSparseDocumentSource):
        release_video_sparse_horizon(source.resident_horizon)
    close_video_packet_descriptors(resources.parameters.corpus.descriptors)


__all__ = [
    "AcquiredVideoSparseBatch",
    "StagedVideoSparseBatch",
    "VideoSparseDocumentSource",
    "VideoSparseSourceResources",
    "acquire_batch",
    "close_source",
    "open_source",
    "plan_sample_ids",
    "release_batch",
    "retire_batch",
    "stage_batch",
    "statistics",
]
