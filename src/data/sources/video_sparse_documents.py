"""Direct encoded-video source for open-depth sparse coefficient documents."""

from __future__ import annotations

from collections.abc import Mapping
import math
from types import SimpleNamespace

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


VideoSparseDocumentSource = SimpleNamespace


class StagedVideoSparseBatch:
    """One borrowed source slot from identity fill through consumer release."""

    def __init__(self, slot_index: int, sample_ids: torch.Tensor) -> None:
        self.slot_index = slot_index
        self.sample_ids = sample_ids
        self.presentation_begin = 0
        self.document_count = 0
        self.maximum_scale_count = 0
        self.program = None
        self.coefficients = None
        self.execution = None
        self.ready_event = None
        self.program_slot = -1
        self.publication_id = -1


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


def _empty_slot(source: VideoSparseDocumentSource) -> SimpleNamespace:
    documents = source.document_capacity
    return SimpleNamespace(
        sample_ids=torch.empty(
            documents, dtype=torch.int64, pin_memory=True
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
    source = VideoSparseDocumentSource(
        device=device,
        coefficient_reference=torch.empty(
            (), dtype=getattr(torch, str(values["dtype"])), device=device
        ),
        stream=torch.cuda.Stream(device=device),
        corpus=corpus,
        rejection_family=rejection_configuration,
        serialization=serialization,
        plan=None,
        resident_horizon=None,
        program_superwindows=(None, None),
        publication_slots=(None, None),
        publication_signatures=(None, None),
        publication_ready_events=(
            torch.cuda.Event(blocking=False),
            torch.cuda.Event(blocking=False),
        ),
        stages=(),
        slots=(),
        next_slot=0,
        next_presentation_row=0,
        document_capacity=int(workspace["initial_document_capacity"]),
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
        program_window_documents=int(direct["program_window_documents"]),
        publication_window_documents=int(
            direct["publication_window_documents"]
        ),
        nal_rows_per_packet=int(direct["nal_rows_per_packet"]),
        entropy_lanes_per_packet=int(direct["entropy_lanes_per_packet"]),
        program_rows_per_encoded_byte=tuple(
            int(value) for value in direct["program_rows_per_encoded_byte"]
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
        maximum_public_metadata_rows_per_document=0,
    )
    source.slots = (_empty_slot(source), _empty_slot(source))
    source.stages = tuple(
        StagedVideoSparseBatch(index, slot.sample_ids)
        for index, slot in enumerate(source.slots)
    )
    source.stream.wait_stream(torch.cuda.current_stream(device))
    return source


def acquire_batch(
    source: VideoSparseDocumentSource,
    document_count: int,
) -> StagedVideoSparseBatch:
    index = source.next_slot
    slot = source.slots[index]
    if slot.acquired:
        source.stream.wait_event(slot.reuse_event)
    slot.acquired = True
    source.next_slot = (index + 1) % len(source.slots)
    staged = source.stages[index]
    staged.sample_ids = slot.sample_ids[:document_count]
    staged.presentation_begin = source.next_presentation_row
    source.next_presentation_row += document_count
    staged.document_count = document_count
    staged.program = None
    staged.coefficients = None
    staged.execution = None
    staged.ready_event = None
    staged.program_slot = -1
    staged.publication_id = -1
    return staged


def stage_batch(
    source: VideoSparseDocumentSource,
    staged: StagedVideoSparseBatch,
    maximum_scale_count: int,
) -> None:
    staged.maximum_scale_count = maximum_scale_count
    if source.plan is None:
        plan_sample_ids(source, staged.sample_ids[None], maximum_scale_count)
    presentation = slice(
        staged.presentation_begin,
        staged.presentation_begin + staged.document_count,
    )
    demand_ids = (
        source.plan.decoding.demand.sampled_demand_ids[presentation]
    )
    program_slots = source.plan.decoding.demand_slot_ids[demand_ids]
    program_slot = int(program_slots[0])
    window = issue_program_superwindow(source, program_slot)
    publication_ids = (
        source.plan.decoding.sample_publication_batch_ids[presentation]
    )
    publication_id = int(publication_ids[0])
    packet_capacity = source.resident_horizon.ring.slots[
        program_slot % 2
    ].properties.packet_capacity
    signature = video_sparse_publication_signature(
        window,
        source.corpus,
        coefficient_budget=int(source.rejection_family.budget_bounds[1]),
        scale_count=maximum_scale_count,
        target_coarsest_dimension=source.target_coarsest_dimension,
        minimum_levels=source.minimum_levels,
        cells_per_brick=source.serialization.cells_per_brick,
        packet_capacity=packet_capacity,
        publication_document_capacity=source.publication_window_documents,
        correction_row_capacity=source.correction_row_capacity,
        correction_work_capacity=source.correction_work_capacity,
    )
    physical = staged.slot_index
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
            source.corpus,
            publication_id,
            coefficient_reference=source.coefficient_reference,
            coefficient_budget=int(source.rejection_family.budget_bounds[1]),
            scale_count=maximum_scale_count,
            target_coarsest_dimension=source.target_coarsest_dimension,
            minimum_levels=source.minimum_levels,
            cells_per_brick=source.serialization.cells_per_brick,
            unspecified_matrix_coefficients=(
                source.unspecified_matrix_coefficients
            ),
            unspecified_full_range=source.unspecified_full_range,
            epsilon_anchors=source.epsilon_anchors,
            epsilon_sampling_seed=source.epsilon_sampling_seed,
            epsilon_anchor_probability=source.epsilon_anchor_probability,
            epsilon_minimum_log2=source.epsilon_minimum_log2,
            epsilon_maximum_log2=source.epsilon_maximum_log2,
            rejection=source.rejection_family,
            prior=prior,
            packet_capacity=packet_capacity,
            publication_document_capacity=(
                source.publication_window_documents
            ),
            correction_row_capacity=source.correction_row_capacity,
            correction_work_capacity=source.correction_work_capacity,
        )
        ready = source.publication_ready_events[physical]
        ready.record(source.stream)
    source.publication_slots = (
        (prepared, source.publication_slots[1])
        if physical == 0
        else (source.publication_slots[0], prepared)
    )
    source.publication_signatures = (
        (signature, source.publication_signatures[1])
        if physical == 0
        else (source.publication_signatures[0], signature)
    )
    staged.program = window.resident.staged_program
    staged.execution = prepared.execution
    staged.coefficients = prepared.result.coefficients
    staged.ready_event = ready
    staged.program_slot = program_slot
    staged.publication_id = publication_id


def retire_batch(source: VideoSparseDocumentSource, staged):
    torch.cuda.current_stream(source.device).wait_event(staged.ready_event)
    return staged.coefficients


def release_batch(source, staged, consumer_stream: torch.cuda.Stream) -> None:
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
        issue_program_superwindow(source, next_program_slot)


def statistics(source, coefficients, document_row_counts):
    del coefficients
    windows = tuple(
        window for window in source.program_superwindows
        if window is not None
    )
    output = {
        "video_mean_sparse_rows": document_row_counts.to(torch.float32).mean()
    }
    if not windows:
        return output
    output.update(
        video_reference_status=torch.stack(tuple(
            window.program.reference.references.demand_status.max()
            for window in windows
        )).max(),
        video_direct_prediction_status=torch.stack(tuple(
            window.program.reference.direct_prediction_status
            for window in windows
        )).max(),
    )
    publications = tuple(
        publication for publication in source.publication_slots
        if publication is not None
    )
    if publications:
        output["video_moment_transition_peak"] = torch.stack(tuple(
            publication.execution.scratch.transitions.raw_count
            for publication in publications
        )).max()
        output["video_moment_translated_runs"] = torch.stack(tuple(
            publication.execution.scratch.transitions.translated_count
            for publication in publications
        )).sum()
        output["video_correction_unique_rows"] = torch.stack(tuple(
            publication.batch.query.queries.relation.unique_count
            for publication in publications
        )).sum()
        output["video_correction_live_tasks"] = torch.stack(tuple(
            publication.execution.scratch.corrections.samples.live_task_count
            for publication in publications
        )).sum()
        output["video_correction_completed_tasks"] = torch.stack(tuple(
            publication.execution.scratch.corrections.samples.completed_task_count
            for publication in publications
        )).sum()
        output["video_correction_status"] = torch.stack(tuple(
            publication.execution.scratch.corrections.samples.status
            for publication in publications
        )).max()
        output["video_moment_status"] = torch.stack(tuple(
            publication.execution.scratch.moments.status
            for publication in publications
        )).max()
    return output


def close_source(source: VideoSparseDocumentSource) -> None:
    if source.resident_horizon is not None:
        release_video_sparse_horizon(source.resident_horizon)
        source.resident_horizon = None
    close_video_packet_descriptors(source.corpus.descriptors)


__all__ = [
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
