"""Future-plan construction and allocation-free sparse-video scheduling."""

from __future__ import annotations

import torch

from .video_decode_compiler import (
    query_video_decode_machine_properties,
)
from .video_serial_cuda import allocate_complete_avc_publication_operand
from .video_serial_ring import allocate_avc_serial_program_ring
from .video_source_plan import (
    compile_avc_double_buffer_storage,
    compile_direct_video_source_plan,
)
from .video_sparse_brick_schedule import select_program_group_offsets
from .video_sparse_horizon import (
    VideoSparseHorizon,
    issue_video_sparse_horizon_group,
    prime_video_sparse_horizon,
    release_video_sparse_horizon,
)
from .video_sparse_prepared_window import (
    prepare_video_sparse_superwindow_out,
)
from .video_sparse_prepared_types import VideoSparsePreparedSuperwindow
from .video_sparse_publication_issue import (
    allocate_video_sparse_publication_arena,
    prepare_video_sparse_publication_out,
)
from .video_sparse_superwindow import (
    VideoSparseProgramSuperwindow,
    allocate_video_sparse_program_superwindow,
    stage_video_sparse_program_superwindow_out,
)
from .video_sparse_source_types import (
    VideoSparseDocumentSource,
    VideoSparseSourceResources,
    video_sparse_source_state,
)
from .ztc_rejection import compile_rejection_operands


def _parity_high_water(values: torch.Tensor) -> tuple[int, int]:
    even = int(values[0::2].amax())
    odd = int(values[1::2].amax()) if values.numel() > 1 else even
    return even, odd


def _replace_program_window(
    values: tuple[VideoSparsePreparedSuperwindow, ...],
    index: int,
    value: VideoSparsePreparedSuperwindow,
) -> tuple[VideoSparsePreparedSuperwindow, ...]:
    mutable = list(values)
    mutable[index] = value
    return tuple(mutable)


def _stage_program_window_out(
    resources: VideoSparseSourceResources,
    plan,
    resident,
    arena: VideoSparseProgramSuperwindow,
    ready: torch.cuda.Event,
) -> VideoSparsePreparedSuperwindow:
    parameters = resources.parameters
    media_id = resident.plan.media_id
    program_slot = resident.plan.program_slot
    program = stage_video_sparse_program_superwindow_out(
        resident,
        arena,
        image_height=int(parameters.corpus.image_sizes[media_id, 0]),
        image_width=int(parameters.corpus.image_sizes[media_id, 1]),
        scale_count=parameters.scale_capacity,
        levels=resident.plan.levels,
        group_offsets=select_program_group_offsets(
            plan.bricks, program_slot
        ),
        work_count=int(plan.bricks.program_work_counts[program_slot]),
    )
    return prepare_video_sparse_superwindow_out(
        resident,
        program,
        arena,
        ready=ready,
    )


def _allocate_initial_program_windows(
    resources: VideoSparseSourceResources,
    plan,
    horizon: VideoSparseHorizon,
) -> tuple[VideoSparsePreparedSuperwindow, ...]:
    parameters = resources.parameters
    sample_high_water = _parity_high_water(
        plan.decoding.program_properties.sample_counts
    )
    demand_high_water = _parity_high_water(
        plan.decoding.program_properties.demand_counts
    )
    contribution_high_water = _parity_high_water(
        plan.bricks.program_contribution_capacity_bounds
    )
    if max(contribution_high_water) > parameters.correction_row_capacity:
        raise ValueError(
            "compiled sparse-video sample demand exceeds its declared "
            "source capacity"
        )
    windows = []
    for physical, resident in enumerate(horizon.groups):
        ring_slot = horizon.ring.slots[physical]
        arena = allocate_video_sparse_program_superwindow(
            resident,
            sample_capacity=contribution_high_water[physical],
            demand_capacity=demand_high_water[physical],
            document_capacity=sample_high_water[physical],
            packet_capacity=ring_slot.properties.packet_capacity,
            image_height=parameters.corpus.maximum_macroblock_height * 16,
            image_width=parameters.corpus.maximum_macroblock_width * 16,
            scale_count=parameters.scale_capacity,
            cells_per_brick=parameters.serialization.cells_per_brick,
            unspecified_matrix_coefficients=(
                parameters.unspecified_matrix_coefficients
            ),
            unspecified_full_range=parameters.unspecified_full_range,
        )
        ready = torch.cuda.Event(blocking=False)
        with torch.cuda.device(resources.device), torch.cuda.stream(
            ring_slot.producer_stream
        ):
            windows.append(
                _stage_program_window_out(
                    resources, plan, resident, arena, ready
                )
            )
    return tuple(windows)


def _publication_program_slot(plan, publication_id: int) -> int:
    return int(
        plan.decoding.publication_program_slot_ids[publication_id]
    )


def _prepare_publication_out(
    resources: VideoSparseSourceResources,
    plan,
    windows: tuple[VideoSparsePreparedSuperwindow, ...],
    arena,
    publication_id: int,
):
    parameters = resources.parameters
    program_slot = _publication_program_slot(plan, publication_id)
    window = windows[program_slot % len(windows)]
    prepared = prepare_video_sparse_publication_out(
        arena,
        window,
        plan.decoding,
        plan.bricks,
        plan.publication,
        parameters.corpus,
        publication_id,
        scale_count=parameters.scale_capacity,
        epsilon_anchors=parameters.epsilon_anchors,
        epsilon_sampling_seed=parameters.epsilon_sampling_seed,
        epsilon_anchor_probability=parameters.epsilon_anchor_probability,
        epsilon_minimum_log2=parameters.epsilon_minimum_log2,
        epsilon_maximum_log2=parameters.epsilon_maximum_log2,
    )
    arena.ready.record(torch.cuda.current_stream(resources.device))
    return prepared


def _allocate_initial_publications(
    resources: VideoSparseSourceResources,
    plan,
    horizon: VideoSparseHorizon,
    windows: tuple[VideoSparsePreparedSuperwindow, ...],
):
    parameters = resources.parameters
    document_high_water = _parity_high_water(
        plan.decoding.publication_properties.sample_counts
    )
    work_high_water = _parity_high_water(
        plan.bricks.publication_work_counts
    )
    row_high_water = _parity_high_water(
        plan.decoding.publication_properties.coefficient_counts
    )
    contribution_high_water = _parity_high_water(
        plan.bricks.publication_contribution_capacity_bounds
    )
    if max(contribution_high_water) > parameters.correction_work_capacity:
        raise ValueError(
            "compiled sparse-video contribution relation exceeds its "
            "declared source capacity"
        )
    packet_capacity = max(
        slot.properties.packet_capacity for slot in horizon.ring.slots
    )
    arenas = tuple(
        allocate_video_sparse_publication_arena(
            parameters.coefficient_reference,
            windows[0].program.samples.demand,
            document_capacity=document_high_water[physical],
            packet_capacity=packet_capacity,
            scale_capacity=parameters.scale_capacity,
            work_capacity=work_high_water[physical],
            row_capacity=row_high_water[physical],
            contribution_capacity=contribution_high_water[physical],
            maximum_morton_bit_count=(
                parameters.maximum_morton_bit_count
            ),
            target_coarsest_dimension=parameters.target_coarsest_dimension,
            cells_per_brick=parameters.serialization.cells_per_brick,
            rejection=parameters.rejection_family,
        )
        for physical in range(2)
    )
    slots = []
    with torch.cuda.device(resources.device), torch.cuda.stream(
        resources.stream
    ):
        for publication_id in range(2):
            program_slot = _publication_program_slot(plan, publication_id)
            resources.stream.wait_event(
                windows[program_slot % len(windows)].ready
            )
            slots.append(
                _prepare_publication_out(
                    resources,
                    plan,
                    windows,
                    arenas[publication_id],
                    publication_id,
                )
            )
    return arenas, tuple(slots)


def plan_sample_ids(
    source: VideoSparseSourceResources | VideoSparseDocumentSource,
    sample_ids: torch.Tensor,
    _maximum_scale_count: int,
) -> VideoSparseDocumentSource:
    """Compile one future PDF and construct every physical execution slot."""

    resources = (
        source.resources
        if isinstance(source, VideoSparseDocumentSource)
        else source
    )
    if isinstance(source, VideoSparseDocumentSource):
        release_video_sparse_horizon(source.resident_horizon)
    parameters = resources.parameters
    reference = parameters.coefficient_reference
    rejection = compile_rejection_operands(
        sample_ids.reshape(-1), parameters.rejection_family
    )
    plan = compile_direct_video_source_plan(
        sample_ids.reshape(-1),
        parameters.corpus,
        rejection,
        query_video_decode_machine_properties(reference),
        population_stride=parameters.population_stride,
        decode_span=parameters.decode_span,
        sampling_seed=parameters.sampling_seed,
        program_window_documents=parameters.program_window_documents,
        publication_window_documents=(
            parameters.publication_window_documents
        ),
        coefficient_row_bytes=(
            4 * 3 * 3 * parameters.serialization.cells_per_brick
        ),
        nal_rows_per_packet=parameters.nal_rows_per_packet,
        entropy_lanes_per_packet=parameters.entropy_lanes_per_packet,
        maximum_scale_count=parameters.scale_capacity,
        target_coarsest_dimension=parameters.target_coarsest_dimension,
        minimum_levels=parameters.minimum_levels,
        cells_per_brick=parameters.serialization.cells_per_brick,
    )
    ring = allocate_avc_serial_program_ring(
        reference,
        slot_properties=compile_avc_double_buffer_storage(
            plan.program_storage
        ),
        maximum_macroblock_width=parameters.corpus.maximum_macroblock_width,
        topology_macroblocks_per_packet=(
            parameters.corpus.maximum_macroblock_width
            * parameters.corpus.maximum_macroblock_height
        ),
    )
    horizon = prime_video_sparse_horizon(
        VideoSparseHorizon(
            plan=plan,
            ring=ring,
            groups=(),
            corpus=parameters.corpus,
            descriptors=parameters.corpus.descriptors,
            stream=resources.stream,
            publication=allocate_complete_avc_publication_operand(reference),
        )
    )
    windows = _allocate_initial_program_windows(resources, plan, horizon)
    arenas, publications = _allocate_initial_publications(
        resources, plan, horizon, windows
    )
    return VideoSparseDocumentSource(
        resources=resources,
        plan=plan,
        resident_horizon=horizon,
        program_superwindows=windows,
        publication_arenas=arenas,
        publication_slots=publications,
        next_slot=0,
        next_presentation_row=0,
    )


def issue_program_superwindow(
    source: VideoSparseDocumentSource,
    program_slot: int,
) -> tuple[VideoSparseDocumentSource, VideoSparsePreparedSuperwindow]:
    """Stage one statically scheduled program into its physical arena."""

    physical = program_slot % len(source.program_superwindows)
    resident, horizon = issue_video_sparse_horizon_group(
        source.resident_horizon, program_slot
    )
    previous = source.program_superwindows[physical]
    ring_slot = horizon.ring.slots[physical]
    with torch.cuda.device(source.device), torch.cuda.stream(
        ring_slot.producer_stream
    ):
        window = _stage_program_window_out(
            source.resources,
            source.plan,
            resident,
            previous.arena,
            previous.ready,
        )
    windows = _replace_program_window(
        source.program_superwindows, physical, window
    )
    return (
        video_sparse_source_state(
            source,
            resident_horizon=horizon,
            program_superwindows=windows,
            publication_slots=source.publication_slots,
            next_slot=source.next_slot,
            next_presentation_row=source.next_presentation_row,
        ),
        window,
    )


def schedule_video_sparse_publication(
    source: VideoSparseDocumentSource,
    publication_id: int,
) -> VideoSparseDocumentSource:
    """Apply compiled program transitions, then fill one publication slot."""

    program_slot = _publication_program_slot(source.plan, publication_id)
    physical_program = program_slot % len(source.program_superwindows)
    if source.program_superwindows[physical_program].program_slot != program_slot:
        source, _window = issue_program_superwindow(source, program_slot)
    physical = publication_id % 2
    window = source.program_superwindows[physical_program]
    with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
        source.stream.wait_event(window.ready)
        prepared = _prepare_publication_out(
            source.resources,
            source.plan,
            source.program_superwindows,
            source.publication_arenas[physical],
            publication_id,
        )
    slots = list(source.publication_slots)
    slots[physical] = prepared
    return video_sparse_source_state(
        source,
        resident_horizon=source.resident_horizon,
        program_superwindows=source.program_superwindows,
        publication_slots=tuple(slots),
        next_slot=source.next_slot,
        next_presentation_row=source.next_presentation_row,
    )


__all__ = [
    "issue_program_superwindow",
    "plan_sample_ids",
    "schedule_video_sparse_publication",
]
