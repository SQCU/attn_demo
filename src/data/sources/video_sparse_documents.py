"""Direct encoded-video source for open-depth sparse coefficient documents."""

from __future__ import annotations

from collections.abc import Mapping
import math

import torch

from src.data.image_serialization import ImageCoefficientSerialization
from src.data.video_manifest import load_video_population
from src.data.video_packet_transport import close_video_packet_descriptors
from src.data.video_sparse_corpus import open_direct_video_corpus
from src.data.video_sparse_horizon import release_video_sparse_horizon
from src.data.video_sparse_publication_issue import (
    prepare_video_sparse_publication,
    video_sparse_publication_signature,
)
from src.data.video_sparse_source_execution import (
    issue_program_superwindow,
    plan_sample_ids,
)
from src.data.ztc_rejection import RejectionFamilyConfiguration
from src.data.video_sparse_source_types import (
    AcquiredVideoSparseBatch,
    StagedVideoSparseBatch,
    VideoSparseDocumentSource,
    VideoSparseSourceParameters,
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


def _empty_slot(document_capacity: int) -> VideoSparseSourceSlot:
    return VideoSparseSourceSlot(
        sample_ids=torch.empty(
            document_capacity, dtype=torch.int64, pin_memory=True
        ),
        reuse_event=torch.cuda.Event(blocking=False),
        acquired=False,
    )


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
    rejection_configuration: RejectionFamilyConfiguration,
) -> VideoSparseDocumentSource:
    """Open packet descriptors and source-owned device storage once."""

    values = _mapping(config)
    direct = _mapping(values["direct_video"])
    workspace = _mapping(values["workspace"])
    epsilon = _mapping(values["relative_epsilon_schedule"])
    scale_depth = _mapping(values["scale_depth"])
    populations = _open_populations(values)
    corpus = open_direct_video_corpus(populations, device)
    document_capacity = int(workspace["initial_document_capacity"])
    source = VideoSparseDocumentSource(
        device=device,
        stream=torch.cuda.Stream(device=device),
        parameters=VideoSparseSourceParameters(
            coefficient_reference=torch.empty(
                (), dtype=getattr(torch, str(values["dtype"])), device=device
            ),
            corpus=corpus,
            rejection_family=rejection_configuration,
            serialization=serialization,
            document_capacity=document_capacity,
            scale_capacity=int(workspace["initial_scale_capacity"]),
            correction_row_capacity=int(workspace["initial_row_capacity"]),
            correction_work_capacity=int(workspace["initial_work_capacity"]),
            target_coarsest_dimension=int(
                scale_depth["target_coarsest_dimension"]
            ),
            minimum_levels=int(scale_depth["minimum_levels"]),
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
        plan=None,
        resident_horizon=None,
        program_superwindows=(None, None),
        publication_slots=(None, None),
        publication_signatures=(None, None),
        publication_ready_events=(
            torch.cuda.Event(blocking=False),
            torch.cuda.Event(blocking=False),
        ),
        slots=(
            _empty_slot(document_capacity),
            _empty_slot(document_capacity),
        ),
        next_slot=0,
        next_presentation_row=0,
        maximum_public_metadata_rows_per_document=0,
    )
    source.stream.wait_stream(torch.cuda.current_stream(device))
    return source


def acquire_batch(
    source: VideoSparseDocumentSource,
    document_count: int,
) -> tuple[VideoSparseDocumentSource, AcquiredVideoSparseBatch]:
    index = source.next_slot
    slot = source.slots[index]
    if slot.acquired:
        source.stream.wait_event(slot.reuse_event)
    acquired_slot = VideoSparseSourceSlot(
        sample_ids=slot.sample_ids,
        reuse_event=slot.reuse_event,
        acquired=True,
    )
    slots = (
        (acquired_slot, source.slots[1])
        if index == 0
        else (source.slots[0], acquired_slot)
    )
    return (
        video_sparse_source_state(
            source,
            plan=source.plan,
            resident_horizon=source.resident_horizon,
            program_superwindows=source.program_superwindows,
            publication_slots=source.publication_slots,
            publication_signatures=source.publication_signatures,
            slots=slots,
            next_slot=(index + 1) % len(source.slots),
            next_presentation_row=(
                source.next_presentation_row + document_count
            ),
        ),
        AcquiredVideoSparseBatch(
            slot_index=index,
            sample_ids=slot.sample_ids[:document_count],
            presentation_begin=source.next_presentation_row,
            document_count=document_count,
        ),
    )


def stage_batch(
    source: VideoSparseDocumentSource,
    acquired: AcquiredVideoSparseBatch,
    maximum_scale_count: int,
) -> tuple[VideoSparseDocumentSource, StagedVideoSparseBatch]:
    if source.plan is None:
        source = plan_sample_ids(
            source, acquired.sample_ids[None], maximum_scale_count
        )
    presentation = slice(
        acquired.presentation_begin,
        acquired.presentation_begin + acquired.document_count,
    )
    demand_ids = (
        source.plan.decoding.demand.sampled_demand_ids[presentation]
    )
    program_slots = source.plan.decoding.demand_slot_ids[demand_ids]
    program_slot = int(program_slots[0])
    source, window = issue_program_superwindow(source, program_slot)
    publication_ids = (
        source.plan.decoding.sample_publication_batch_ids[presentation]
    )
    publication_id = int(publication_ids[0])
    packet_capacity = source.resident_horizon.ring.slots[
        program_slot % 2
    ].properties.packet_capacity
    parameters = source.parameters
    signature = video_sparse_publication_signature(
        window,
        parameters.corpus,
        coefficient_budget=int(parameters.rejection_family.budget_bounds[1]),
        scale_count=maximum_scale_count,
        target_coarsest_dimension=parameters.target_coarsest_dimension,
        minimum_levels=parameters.minimum_levels,
        cells_per_brick=parameters.serialization.cells_per_brick,
        packet_capacity=packet_capacity,
        publication_document_capacity=(
            parameters.publication_window_documents
        ),
        correction_row_capacity=parameters.correction_row_capacity,
        correction_work_capacity=parameters.correction_work_capacity,
    )
    physical = acquired.slot_index
    prior = (
        source.publication_slots[physical]
        if source.publication_signatures[physical] == signature
        else None
    )
    with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
        source.stream.wait_event(window.ready)
        prepared = prepare_video_sparse_publication(
            window,
            source.plan.decoding,
            source.plan.sampling.sample_ids,
            parameters.corpus,
            publication_id,
            coefficient_reference=parameters.coefficient_reference,
            coefficient_budget=int(
                parameters.rejection_family.budget_bounds[1]
            ),
            scale_count=maximum_scale_count,
            target_coarsest_dimension=parameters.target_coarsest_dimension,
            minimum_levels=parameters.minimum_levels,
            cells_per_brick=parameters.serialization.cells_per_brick,
            unspecified_matrix_coefficients=(
                parameters.unspecified_matrix_coefficients
            ),
            unspecified_full_range=parameters.unspecified_full_range,
            epsilon_anchors=parameters.epsilon_anchors,
            epsilon_sampling_seed=parameters.epsilon_sampling_seed,
            epsilon_anchor_probability=parameters.epsilon_anchor_probability,
            epsilon_minimum_log2=parameters.epsilon_minimum_log2,
            epsilon_maximum_log2=parameters.epsilon_maximum_log2,
            rejection=parameters.rejection_family,
            prior=prior,
            packet_capacity=packet_capacity,
            publication_document_capacity=(
                parameters.publication_window_documents
            ),
            correction_row_capacity=parameters.correction_row_capacity,
            correction_work_capacity=parameters.correction_work_capacity,
        )
        ready = source.publication_ready_events[physical]
        ready.record(source.stream)
    publication_slots = (
        (prepared, source.publication_slots[1])
        if physical == 0
        else (source.publication_slots[0], prepared)
    )
    publication_signatures = (
        (signature, source.publication_signatures[1])
        if physical == 0
        else (source.publication_signatures[0], signature)
    )
    return (
        video_sparse_source_state(
            source,
            plan=source.plan,
            resident_horizon=source.resident_horizon,
            program_superwindows=source.program_superwindows,
            publication_slots=publication_slots,
            publication_signatures=publication_signatures,
            slots=source.slots,
            next_slot=source.next_slot,
            next_presentation_row=source.next_presentation_row,
        ),
        StagedVideoSparseBatch(
            slot_index=acquired.slot_index,
            sample_ids=acquired.sample_ids,
            presentation_begin=acquired.presentation_begin,
            document_count=acquired.document_count,
            maximum_scale_count=maximum_scale_count,
            program=window.resident.staged_program,
            execution=prepared.execution,
            coefficients=prepared.result.coefficients,
            ready_event=ready,
            program_slot=program_slot,
            publication_id=publication_id,
        ),
    )


def retire_batch(source: VideoSparseDocumentSource, staged):
    torch.cuda.current_stream(source.device).wait_event(staged.ready_event)
    return source, staged.coefficients


def release_batch(
    source: VideoSparseDocumentSource,
    staged: StagedVideoSparseBatch,
    consumer_stream: torch.cuda.Stream,
) -> VideoSparseDocumentSource:
    reuse = source.slots[staged.slot_index].reuse_event
    reuse.record(consumer_stream)
    window = source.program_superwindows[staged.program_slot % 2]
    final_publication = (
        window.first_publication_batch + window.publication_count - 1
    )
    next_program_slot = staged.program_slot + 2
    program_count = source.plan.decoding.slot_demand_offsets.numel() - 1
    if (
        staged.publication_id == final_publication
        and next_program_slot < program_count
    ):
        source.stream.wait_event(reuse)
        source, _window = issue_program_superwindow(source, next_program_slot)
    return source


def statistics(source, coefficients, document_row_counts):
    del coefficients
    windows = tuple(
        window for window in source.program_superwindows
        if window is not None
    )
    base = {
        "video_mean_sparse_rows": document_row_counts.to(torch.float32).mean()
    }
    if not windows:
        return base
    window_statistics = {
        "video_reference_status": torch.stack(tuple(
            window.program.reference.references.demand_status.max()
            for window in windows
        )).max(),
        "video_direct_prediction_status": torch.stack(tuple(
            window.program.reference.direct_prediction_status
            for window in windows
        )).max(),
    }
    publications = tuple(
        publication for publication in source.publication_slots
        if publication is not None
    )
    if not publications:
        return base | window_statistics
    publication_statistics = {
        "video_brick_contribution_peak": torch.stack(tuple(
            publication.batch.bricks.program.contributions.logical_count
            for publication in publications
        )).max(),
        "video_correction_unique_rows": torch.stack(tuple(
            window.program.samples.demand.unique_count
            for window in windows
        )).sum(),
        "video_correction_live_tasks": torch.stack(tuple(
            window.program.samples.samples.live_task_count
            for window in windows
        )).sum(),
        "video_correction_completed_tasks": torch.stack(tuple(
            window.program.samples.samples.completed_task_count
            for window in windows
        )).sum(),
        "video_correction_status": torch.stack(tuple(
            window.program.samples.samples.status
            for window in windows
        )).max(),
        "video_moment_status": torch.stack(tuple(
            publication.execution.scratch.moments.status
            for publication in publications
        )).max(),
    }
    return base | window_statistics | publication_statistics


def close_source(source: VideoSparseDocumentSource) -> None:
    if source.resident_horizon is not None:
        release_video_sparse_horizon(source.resident_horizon)
    close_video_packet_descriptors(source.parameters.corpus.descriptors)


__all__ = [
    "AcquiredVideoSparseBatch",
    "StagedVideoSparseBatch",
    "VideoSparseDocumentSource",
    "acquire_batch",
    "close_source",
    "open_source",
    "plan_sample_ids",
    "release_batch",
    "retire_batch",
    "stage_batch",
    "statistics",
]
