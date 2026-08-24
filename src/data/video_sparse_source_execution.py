"""Future-plan and prepared-window execution for the sparse video source."""

import torch

from .video_decode_compiler import query_video_decode_machine_properties
from .video_serial_cuda import allocate_complete_avc_publication_operand
from .video_serial_ring import allocate_avc_serial_program_ring
from .video_source_plan import (
    compile_avc_double_buffer_storage,
    compile_direct_video_source_plan,
)
from .video_sparse_horizon import (
    VideoSparseHorizon,
    claim_video_sparse_horizon_group,
    prime_video_sparse_horizon,
    release_video_sparse_horizon,
)
from .video_sparse_prepared_window import (
    VideoSparsePreparedSuperwindow,
    prepare_video_sparse_superwindow,
    video_sparse_prepared_superwindow_signature,
)
from .video_sparse_superwindow import stage_video_sparse_program_superwindow


def plan_sample_ids(
    source,
    sample_ids: torch.Tensor,
    _maximum_scale_count: int,
) -> None:
    """Compile one future PDF and prime its exact two-slot high-water plan."""

    if source.resident_horizon is not None:
        release_video_sparse_horizon(source.resident_horizon)
        source.resident_horizon = None
        source.program_superwindows = (None, None)
    coefficient_budget = int(source.rejection_family.budget_bounds[1])
    reference = torch.empty((), dtype=torch.uint8, device=source.device)
    plan = compile_direct_video_source_plan(
        sample_ids,
        source.corpus,
        torch.full_like(sample_ids, coefficient_budget),
        query_video_decode_machine_properties(reference),
        population_stride=source.population_stride,
        decode_span=source.decode_span,
        sampling_seed=source.sampling_seed,
        program_window_documents=source.program_window_documents,
        publication_window_documents=source.publication_window_documents,
        coefficient_row_bytes=(
            4 * 3 * 3 * source.serialization.cells_per_brick
        ),
        nal_rows_per_packet=source.nal_rows_per_packet,
        entropy_lanes_per_packet=source.entropy_lanes_per_packet,
        program_rows_per_encoded_byte=source.program_rows_per_encoded_byte,
    )
    source.plan = plan
    source.next_presentation_row = 0
    ring = allocate_avc_serial_program_ring(
        reference,
        slot_properties=compile_avc_double_buffer_storage(
            plan.program_storage
        ),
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
        issue_program_superwindow(source, 0)
    if program_count > 1:
        issue_program_superwindow(source, 1)


def issue_program_superwindow(
    source,
    program_slot: int,
) -> VideoSparsePreparedSuperwindow:
    """Fill one borrowed slot with its resident syntax/reference program."""

    physical = program_slot % 2
    existing = source.program_superwindows[physical]
    if existing is not None and existing.program_slot == program_slot:
        return existing
    resident, source.resident_horizon = claim_video_sparse_horizon_group(
        source.resident_horizon, program_slot
    )
    packet_capacity = source.resident_horizon.ring.slots[
        physical
    ].properties.packet_capacity
    media_id = resident.plan.media_id
    image_height = int(source.corpus.image_sizes[media_id, 0])
    image_width = int(source.corpus.image_sizes[media_id, 1])
    coefficient_budget = int(source.rejection_family.budget_bounds[1])
    resident_sample_capacity = max(
        source.correction_row_capacity,
        resident.plan.demand.access_unit_packet_ids.numel()
        * resident.program.decoded.topology.macroblocks_per_packet,
    )
    # Reference resolution is the direct continuation of syntax lowering and
    # remains on the physical program slot's producer stream.
    producer_stream = source.resident_horizon.ring.slots[
        physical
    ].producer_stream
    with torch.cuda.device(source.device), torch.cuda.stream(producer_stream):
        signature = video_sparse_prepared_superwindow_signature(
            resident,
            packet_capacity=packet_capacity,
            sample_capacity=resident_sample_capacity,
            document_capacity=source.program_window_documents,
            image_height=image_height,
            image_width=image_width,
            coefficient_budget=coefficient_budget,
            scale_count=source.scale_capacity,
            target_coarsest_dimension=source.target_coarsest_dimension,
            minimum_levels=source.minimum_levels,
            cells_per_brick=source.serialization.cells_per_brick,
        )
        reusable = (
            existing
            if existing is not None
            and existing.physical_signature == signature
            else None
        )
        program = stage_video_sparse_program_superwindow(
            resident,
            sample_capacity=resident_sample_capacity,
            document_capacity=source.program_window_documents,
            packet_capacity=packet_capacity,
            image_height=image_height,
            image_width=image_width,
            coefficient_budget=coefficient_budget,
            scale_count=source.scale_capacity,
            target_coarsest_dimension=source.target_coarsest_dimension,
            minimum_levels=source.minimum_levels,
            cells_per_brick=source.serialization.cells_per_brick,
            prior=None if reusable is None else reusable.program,
        )
        window = prepare_video_sparse_superwindow(
            resident,
            program,
            source.plan.decoding,
            prior=reusable,
            physical_signature=signature,
        )
    source.program_superwindows = (
        (window, source.program_superwindows[1])
        if physical == 0
        else (source.program_superwindows[0], window)
    )
    return window


__all__ = ["issue_program_superwindow", "plan_sample_ids"]
