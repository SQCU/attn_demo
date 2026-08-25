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
from .video_sparse_horizon import (
    VideoSparseHorizon,
    issue_video_sparse_horizon_group,
    prime_video_sparse_horizon,
    release_video_sparse_horizon,
)
from .video_sparse_prepared_types import VideoSparsePreparedSuperwindow
from .video_sparse_publication_issue import (
    allocate_video_sparse_publication_arena,
    prepare_video_sparse_publication_out,
)
from .video_sparse_program_issue import (
    issue_video_sparse_program_window_out,
    stage_video_sparse_program_window_out,
)
from .video_sparse_sample_capacity import (
    VideoSparseSampleCapacityCompiler,
    allocate_video_sparse_sample_capacity_compiler,
    compile_video_sparse_program_sample_capacity_out,
)
from .video_sparse_superwindow import (
    allocate_video_sparse_program_superwindow,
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


def _allocate_initial_program_window(
    resources: VideoSparseSourceResources,
    plan,
    horizon: VideoSparseHorizon,
    sample_high_water: tuple[int, int],
    demand_high_water: tuple[int, int],
    document_high_water: tuple[int, int],
    packet_high_water: tuple[int, int],
    work_high_water: tuple[int, int],
    physical: int,
) -> VideoSparsePreparedSuperwindow:
    resident = horizon.groups[physical]
    ring_slot = horizon.ring.slots[physical]
    arena = allocate_video_sparse_program_superwindow(
        resident,
        reference=resources.parameters.coefficient_reference,
        sample_capacity=sample_high_water[physical],
        demand_capacity=demand_high_water[physical],
        document_capacity=document_high_water[physical],
        packet_capacity=packet_high_water[physical],
        scale_capacity=plan.scale_count,
        work_capacity=work_high_water[physical],
        cells_per_brick=resources.parameters.serialization.cells_per_brick,
        image_height=(
            resources.parameters.corpus.maximum_macroblock_height * 16
        ),
        image_width=(
            resources.parameters.corpus.maximum_macroblock_width * 16
        ),
    )
    ready = torch.cuda.Event(blocking=False)
    with torch.cuda.device(resources.device), torch.cuda.stream(
        ring_slot.producer_stream
    ):
        return stage_video_sparse_program_window_out(
            resident,
            arena,
            ready,
            plan,
            resources.parameters.corpus,
        )


def _allocate_initial_program_windows(
    resources: VideoSparseSourceResources,
    plan,
    horizon: VideoSparseHorizon,
    sample_counts: torch.Tensor,
) -> tuple[VideoSparsePreparedSuperwindow, ...]:
    sample_high_water = _parity_high_water(sample_counts)
    demand_high_water = _parity_high_water(
        plan.decoding.program_properties.demand_counts
    )
    document_high_water = _parity_high_water(
        plan.decoding.program_properties.sample_counts
    )
    packet_high_water = _parity_high_water(plan.program_storage[:, 1])
    work_high_water = _parity_high_water(plan.bricks.program_work_counts)
    return tuple(
        _allocate_initial_program_window(
            resources,
            plan,
            horizon,
            sample_high_water,
            demand_high_water,
            document_high_water,
            packet_high_water,
            work_high_water,
            physical,
        )
        for physical in range(len(horizon.groups))
    )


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
        plan,
        parameters.corpus,
        publication_id,
        scale_count=plan.scale_count,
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
    publication_programs = plan.decoding.publication_program_slot_ids
    packet_high_water = _parity_high_water(
        plan.program_storage.index_select(0, publication_programs)[:, 1]
    )
    arenas = tuple(
        allocate_video_sparse_publication_arena(
            parameters.coefficient_reference,
            document_capacity=document_high_water[physical],
            packet_capacity=packet_high_water[physical],
            scale_capacity=plan.scale_count,
            work_capacity=work_high_water[physical],
            row_capacity=row_high_water[physical],
            maximum_morton_bit_count=(
                parameters.maximum_morton_bit_count
            ),
            target_coarsest_dimension=parameters.target_coarsest_dimension,
            cells_per_brick=parameters.serialization.cells_per_brick,
            rejection=parameters.rejection_family,
            unspecified_matrix_coefficients=(
                parameters.unspecified_matrix_coefficients
            ),
            unspecified_full_range=parameters.unspecified_full_range,
        )
        for physical in range(2)
    )
    with torch.cuda.device(resources.device), torch.cuda.stream(
        resources.stream
    ):
        slots = tuple(
            _prepare_initial_publication_out(
                resources,
                plan,
                windows,
                arenas,
                publication_id,
            )
            for publication_id in range(2)
        )
    return arenas, slots


def _prepare_initial_publication_out(
    resources: VideoSparseSourceResources,
    plan,
    windows: tuple[VideoSparsePreparedSuperwindow, ...],
    arenas,
    publication_id: int,
):
    program_slot = _publication_program_slot(plan, publication_id)
    resources.stream.wait_event(windows[program_slot % len(windows)].ready)
    return _prepare_publication_out(
        resources,
        plan,
        windows,
        arenas[publication_id],
        publication_id,
    )


def _compile_resident_sample_count_out(
    resources: VideoSparseSourceResources,
    plan,
    compiler: VideoSparseSampleCapacityCompiler,
    resident,
) -> VideoSparseSampleCapacityCompiler:
    return compile_video_sparse_program_sample_capacity_out(
        compiler,
        resident,
        plan,
        resources.parameters.corpus,
        resident.plan.program_slot,
    )


def _compile_video_sparse_sample_counts_out(
    resources: VideoSparseSourceResources,
    plan,
    horizon: VideoSparseHorizon,
    compiler: VideoSparseSampleCapacityCompiler,
) -> tuple[
    VideoSparseSampleCapacityCompiler,
    VideoSparseHorizon,
]:
    """Execute the future program schedule once and record exact closures."""

    program_count = len(plan.resident_groups)
    with torch.cuda.device(resources.device), torch.cuda.stream(
        resources.stream
    ):
        for resident in horizon.groups:
            _compile_resident_sample_count_out(
                resources, plan, compiler, resident
            )
        for program_slot in range(len(horizon.groups), program_count):
            resident, horizon = issue_video_sparse_horizon_group(
                horizon, program_slot
            )
            _compile_resident_sample_count_out(
                resources, plan, compiler, resident
            )
    resources.stream.synchronize()
    for program_slot in range(len(horizon.groups)):
        _resident, horizon = issue_video_sparse_horizon_group(
            horizon, program_slot
        )
    return compiler, horizon


def plan_sample_ids(
    source: VideoSparseSourceResources | VideoSparseDocumentSource,
    sample_ids: torch.Tensor,
    maximum_scale_count: int,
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
        sample_ids,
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
        maximum_scale_count=maximum_scale_count,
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
    capacity_compiler = allocate_video_sparse_sample_capacity_compiler(
        reference,
        plan,
        horizon.groups,
        cells_per_brick=parameters.serialization.cells_per_brick,
    )
    capacity_compiler, horizon = (
        _compile_video_sparse_sample_counts_out(
            resources,
            plan,
            horizon,
            capacity_compiler,
        )
    )
    sample_counts = capacity_compiler.program_counts
    del capacity_compiler
    windows = _allocate_initial_program_windows(
        resources,
        plan,
        horizon,
        sample_counts,
    )
    arenas, publications = _allocate_initial_publications(
        resources,
        plan,
        windows,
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

    horizon, windows, window = issue_video_sparse_program_window_out(
        source.resources,
        source.resident_horizon,
        source.program_superwindows,
        program_slot,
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
    slots = (
        source.publication_slots[:physical]
        + (prepared,)
        + source.publication_slots[physical + 1 :]
    )
    return video_sparse_source_state(
        source,
        resident_horizon=source.resident_horizon,
        program_superwindows=source.program_superwindows,
        publication_slots=slots,
        next_slot=source.next_slot,
        next_presentation_row=source.next_presentation_row,
    )


__all__ = [
    "issue_program_superwindow",
    "plan_sample_ids",
    "schedule_video_sparse_publication",
]
