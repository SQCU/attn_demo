"""Direct encoded-video source for open-depth sparse coefficient documents."""

from __future__ import annotations

from collections.abc import Mapping
import math
from types import SimpleNamespace

import torch

from src.data.image_serialization import ImageCoefficientSerialization
from src.data.source_epsilon_sampling_triton import fill_source_epsilon_schedule
from src.data.sparse_coefficient_rejection_kernels import (
    draw_rejection_operands,
)
from src.data.video_decode_compiler import (
    query_video_decode_machine_properties,
)
from src.data.video_manifest import load_video_population
from src.data.video_moment_query import compile_avc_moment_demand_out
from src.data.video_packet_transport import close_video_packet_descriptors
from src.data.video_serial_ring import (
    allocate_avc_serial_program_ring,
)
from src.data.video_serial_cuda import (
    allocate_complete_avc_publication_operand,
)
from src.data.video_source_plan import (
    compile_direct_video_source_plan,
    select_avc_program_storage,
)
from src.data.video_sparse_corpus import open_direct_video_corpus
from src.data.video_sparse_decode import (
    publish_avc_sparse_coefficients_from_samples_out,
)
from src.data.video_sparse_horizon import (
    VideoSparseHorizon,
    claim_video_sparse_horizon_group,
    prime_video_sparse_horizon,
    release_video_sparse_horizon,
)
from src.data.video_sparse_source_workspace import (
    allocate_video_sparse_batch_workspace,
    allocate_video_sparse_publication_workspace,
)
from src.data.video_sparse_superwindow import (
    VideoSparseSampleSuperwindow,
    stage_video_sparse_sample_superwindow,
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
        batch=None,
        execution=None,
        batch_signature=None,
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
        stream=torch.cuda.Stream(device=device),
        corpus=corpus,
        rejection_family=rejection_configuration,
        serialization=serialization,
        plan=None,
        resident_horizon=None,
        sample_superwindows=(None, None),
        stages=(),
        slots=(),
        next_slot=0,
        next_presentation_row=0,
        document_capacity=int(workspace["initial_document_capacity"]),
        scale_capacity=int(workspace["initial_scale_capacity"]),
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
        maximum_wave_population=int(direct["maximum_wave_population"]),
        nal_rows_per_packet=int(direct["nal_rows_per_packet"]),
        entropy_lanes_per_packet=int(direct["entropy_lanes_per_packet"]),
        program_rows_per_encoded_byte=tuple(
            int(value) for value in direct["program_rows_per_encoded_byte"]
        ),
        contribution_rows_per_macroblock_scale=int(
            direct["contribution_rows_per_macroblock_scale"]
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
    )
    source.slots = (_empty_slot(source), _empty_slot(source))
    source.stages = tuple(
        StagedVideoSparseBatch(index, slot.sample_ids)
        for index, slot in enumerate(source.slots)
    )
    source.stream.wait_stream(torch.cuda.current_stream(device))
    return source


def plan_sample_ids(
    source: VideoSparseDocumentSource,
    sample_ids: torch.Tensor,
    maximum_scale_count: int,
) -> None:
    """Compile a future presentation PDF and its bounded resident ring."""

    if source.resident_horizon is not None:
        release_video_sparse_horizon(source.resident_horizon)
        source.resident_horizon = None
        source.sample_superwindows = (None, None)
    budget = source.rejection_family.budget_bounds
    coefficient_budget = int(budget[1])
    budgets = torch.full_like(sample_ids, coefficient_budget)
    reference = torch.empty((), dtype=torch.uint8, device=source.device)
    plan = compile_direct_video_source_plan(
        sample_ids,
        source.corpus,
        budgets,
        query_video_decode_machine_properties(reference),
        population_stride=source.population_stride,
        decode_span=source.decode_span,
        sampling_seed=source.sampling_seed,
        program_window_documents=source.program_window_documents,
        publication_window_documents=source.publication_window_documents,
        maximum_wave_population=source.maximum_wave_population,
        coefficient_row_bytes=(
            4 * 3 * 3 * source.serialization.cells_per_brick
        ),
        nal_rows_per_packet=source.nal_rows_per_packet,
        entropy_lanes_per_packet=source.entropy_lanes_per_packet,
        program_rows_per_encoded_byte=(
            source.program_rows_per_encoded_byte
        ),
    )
    source.plan = plan
    source.next_presentation_row = 0
    first_program_storage = select_avc_program_storage(
        plan.program_storage, 0
    )
    initial_program_storage = (
        first_program_storage,
        select_avc_program_storage(
            plan.program_storage,
            min(1, plan.program_storage.shape[0] - 1),
        ),
    )
    ring = allocate_avc_serial_program_ring(
        reference,
        slot_properties=initial_program_storage,
        maximum_macroblock_width=source.corpus.maximum_macroblock_width,
        topology_macroblocks_per_packet=(
            source.corpus.maximum_macroblock_width
            * source.corpus.maximum_macroblock_height
        ),
    )
    source.resident_horizon = prime_video_sparse_horizon(
        VideoSparseHorizon(
            plan=plan,
            ring=ring,
            groups=(None, None),
            corpus=source.corpus,
            descriptors=source.corpus.descriptors,
            stream=source.stream,
            publication=allocate_complete_avc_publication_operand(reference),
        )
    )
    program_count = plan.decoding.slot_demand_offsets.numel() - 1
    if program_count > 0:
        _issue_sample_superwindow(source, 0, maximum_scale_count)
    if program_count > 1:
        _issue_sample_superwindow(source, 1, maximum_scale_count)


def _issue_sample_superwindow(
    source: VideoSparseDocumentSource,
    program_slot: int,
    maximum_scale_count: int,
) -> VideoSparseSampleSuperwindow:
    """Stage one compiler-width sample relation before batch presentation."""

    physical = program_slot % 2
    existing = source.sample_superwindows[physical]
    if existing is not None and existing.program_slot == program_slot:
        return existing
    resident, source.resident_horizon = claim_video_sparse_horizon_group(
        source.resident_horizon, program_slot
    )
    with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
        window = stage_video_sparse_sample_superwindow(
            resident,
            source.corpus,
            coefficient_budget=(
                int(source.rejection_family.budget_bounds[1]) // 2
            ),
            scale_count=maximum_scale_count,
            target_coarsest_dimension=source.target_coarsest_dimension,
            minimum_levels=source.minimum_levels,
            cells_per_brick=source.serialization.cells_per_brick,
            contribution_rows_per_macroblock_scale=(
                source.contribution_rows_per_macroblock_scale
            ),
        )
    source.sample_superwindows = (
        (window, source.sample_superwindows[1])
        if physical == 0
        else (source.sample_superwindows[0], window)
    )
    return window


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
    return staged


def _stage_batch_operands(
    source: VideoSparseDocumentSource,
    staged: StagedVideoSparseBatch,
    resident,
    group_document_rows: torch.Tensor,
) -> SimpleNamespace:
    slot = source.slots[staged.slot_index]
    media_id = resident.plan.media_id
    image_height, image_width = (
        int(source.corpus.image_sizes[media_id, 0]),
        int(source.corpus.image_sizes[media_id, 1]),
    )
    budget = int(source.rejection_family.budget_bounds[1])
    packet_count = resident.staged_program.packet_count
    decoded = resident.program.decoded
    batch_signature = (
        staged.document_count,
        staged.maximum_scale_count,
        media_id,
        packet_count,
        decoded.nal.packet_counts.shape[0],
        decoded.slices.values.shape[0],
        budget,
    )
    if slot.batch_signature != batch_signature:
        slot.batch = allocate_video_sparse_batch_workspace(
            torch.empty((), dtype=torch.float32, device=source.device),
            document_count=staged.document_count,
            packet_count=packet_count,
            image_height=image_height,
            image_width=image_width,
            coefficient_budget=budget,
            scale_count=staged.maximum_scale_count,
            target_coarsest_dimension=source.target_coarsest_dimension,
            minimum_levels=source.minimum_levels,
            cells_per_brick=source.serialization.cells_per_brick,
            contribution_rows_per_macroblock_scale=(
                source.contribution_rows_per_macroblock_scale
            ),
            rejection_minimum_threshold_scale=(
                source.rejection_family.minimum_threshold_scale
            ),
            rejection_budget_minimum_scale=(
                source.rejection_family.budget_minimum_scale
            ),
        )
        slot.execution = None
        slot.batch_signature = batch_signature
    batch = slot.batch
    query = batch.query
    query.sample_ids.copy_(staged.sample_ids, non_blocking=True)
    query.document_packet_ids.copy_(
        resident.plan.document_packet_ids[group_document_rows],
        non_blocking=True,
    )
    query.packet_image_sizes.fill_(0)
    query.packet_image_sizes[:, 0].fill_(image_height)
    query.packet_image_sizes[:, 1].fill_(image_width)
    batch.analysis_relative_epsilon.fill_(
        2.0**source.epsilon_minimum_log2
    )
    fill_source_epsilon_schedule(
        query.sample_ids,
        source.epsilon_anchors,
        batch.relative_epsilon,
        batch.log_relative_epsilon,
        sampling_seed=source.epsilon_sampling_seed,
        anchor_probability=source.epsilon_anchor_probability,
        minimum_log2=source.epsilon_minimum_log2,
        maximum_log2=source.epsilon_maximum_log2,
    )
    rejection = draw_rejection_operands(
        query.sample_ids,
        sampling_seed=source.rejection_family.sampling_seed,
        w_own_bounds=source.rejection_family.w_own_bounds,
        w_sibling_deviation_bounds=(
            source.rejection_family.w_sibling_deviation_bounds
        ),
        w_concentration_bounds=source.rejection_family.w_concentration_bounds,
        budget_bounds=source.rejection_family.budget_bounds,
    )
    batch.rejection_w_own.copy_(rejection[0])
    batch.rejection_w_sibling_deviation.copy_(rejection[1])
    batch.rejection_w_concentration.copy_(rejection[2])
    batch.rejection_budget.copy_(rejection[3])
    batch.rejection_tiebreak_seed.copy_(rejection[4])
    batch.provenance_i64[:, 0].copy_(query.sample_ids)
    batch.provenance_i64[:, 1].fill_(media_id)
    batch.provenance_i64[:, 2].copy_(
        resident.plan.demand.sampled_packet_ids[group_document_rows]
    )
    batch.provenance_i64[:, 3].fill_(
        source.corpus.records[media_id].artifact_id
    )
    return slot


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
    slot = source.slots[staged.slot_index]
    with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
        resident, source.resident_horizon = (
            claim_video_sparse_horizon_group(
                source.resident_horizon, program_slot
            )
        )
        group_document_rows = (
            source.plan.decoding.sample_program_rows[presentation]
        )
        slot = _stage_batch_operands(
            source,
            staged,
            resident,
            group_document_rows,
        )
        batch = slot.batch
        compile_avc_moment_demand_out(
            batch.query.queries,
            image_sizes=batch.query.image_sizes,
            levels=batch.query.levels,
            document_packet_ids=batch.query.document_packet_ids,
            active_document_count=batch.query.active_document_count,
            active_scale_count=batch.query.active_scale_count,
            work_group_ids=batch.publication.work_group_ids,
            work_local_units=batch.publication.work_local_units,
            publish_topology=batch.query.publish_topology,
            topology_macroblocks_per_packet=(
                source.corpus.maximum_macroblock_width
                * source.corpus.maximum_macroblock_height
            ),
        )
        if slot.execution is None:
            slot.execution = allocate_video_sparse_publication_workspace(
                batch,
                packet_capacity=resident.staged_program.packet_count,
                unspecified_matrix_coefficients=(
                    source.unspecified_matrix_coefficients
                ),
                unspecified_full_range=source.unspecified_full_range,
                rejection_minimum_threshold_scale=(
                    source.rejection_family.minimum_threshold_scale
                ),
            )
        sample_window = _issue_sample_superwindow(
            source, program_slot, maximum_scale_count
        )
        result = publish_avc_sparse_coefficients_from_samples_out(
            resident.program,
            batch.query.queries,
            sample_window.samples,
            batch.query.packet_image_sizes,
            batch.query.document_packet_ids,
            batch.query.active_document_count,
            slot.execution,
        )
        staged.program = resident.staged_program
        staged.execution = slot.execution
        staged.coefficients = result.coefficients
        next_program_slot = program_slot + 1
        program_count = source.plan.decoding.slot_demand_offsets.numel() - 1
        if next_program_slot < program_count:
            _issue_sample_superwindow(
                source, next_program_slot, maximum_scale_count
            )


def retire_batch(source: VideoSparseDocumentSource, staged):
    del source
    return staged.coefficients


def release_batch(source, staged, consumer_stream: torch.cuda.Stream) -> None:
    source.slots[staged.slot_index].reuse_event.record(consumer_stream)


def statistics(source, coefficients, document_row_counts):
    del source, coefficients
    return {
        "video_mean_sparse_rows": document_row_counts.to(torch.float32).mean()
    }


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
