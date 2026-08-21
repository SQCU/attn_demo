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
    video_sparse_superwindow_publication_count,
)
from .video_sparse_publication_program import (
    compile_video_sparse_publication_program,
)
from .video_sparse_superwindow import stage_video_sparse_sample_superwindow


def plan_sample_ids(source, sample_ids: torch.Tensor, scale_count: int) -> None:
    """Compile one future PDF and prime its exact two-slot high-water plan."""

    if source.resident_horizon is not None:
        release_video_sparse_horizon(source.resident_horizon)
        source.resident_horizon = None
        source.sample_superwindows = (None, None)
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
        maximum_wave_population=source.maximum_wave_population,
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
        issue_sample_superwindow(source, 0, scale_count)
    if program_count > 1:
        issue_sample_superwindow(source, 1, scale_count)


def issue_sample_superwindow(
    source,
    program_slot: int,
    scale_count: int,
) -> VideoSparsePreparedSuperwindow:
    """Fill one borrowed slot by the compiled sample/publication composition."""

    physical = program_slot % 2
    existing = source.sample_superwindows[physical]
    if existing is not None and existing.program_slot == program_slot:
        return existing
    resident, source.resident_horizon = claim_video_sparse_horizon_group(
        source.resident_horizon, program_slot
    )
    packet_capacity = source.resident_horizon.ring.slots[
        physical
    ].properties.packet_capacity
    with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
        signature = video_sparse_prepared_superwindow_signature(
            resident,
            source.plan.decoding,
            source.corpus,
            coefficient_budget=int(
                source.rejection_family.budget_bounds[1]
            ),
            scale_count=scale_count,
            target_coarsest_dimension=source.target_coarsest_dimension,
            minimum_levels=source.minimum_levels,
            cells_per_brick=source.serialization.cells_per_brick,
            contribution_rows_per_macroblock_scale=(
                source.contribution_rows_per_macroblock_scale
            ),
            packet_capacity=packet_capacity,
            sample_document_capacity=source.program_window_documents,
            publication_document_capacity=source.publication_window_documents,
        )
        reusable = (
            existing
            if existing is not None
            and existing.physical_signature == signature
            else None
        )
        sample = stage_video_sparse_sample_superwindow(
            resident,
            source.corpus,
            coefficient_budget=(
                int(source.rejection_family.budget_bounds[1]) // 2
            ),
            scale_count=scale_count,
            target_coarsest_dimension=source.target_coarsest_dimension,
            minimum_levels=source.minimum_levels,
            cells_per_brick=source.serialization.cells_per_brick,
            packet_capacity=packet_capacity,
            document_capacity=source.program_window_documents,
            prior=None if reusable is None else reusable.sample,
        )
        publication_count = video_sparse_superwindow_publication_count(
            resident, source.plan.decoding
        )
        if (
            source.publication_program is None
            or source.publication_program.publication_count
            != publication_count
        ):
            source.publication_program = (
                compile_video_sparse_publication_program(publication_count)
            )
        window = prepare_video_sparse_superwindow(
            resident,
            sample,
            source.plan.decoding,
            source.plan.sampling.sample_ids,
            source.corpus,
            coefficient_reference=source.coefficient_reference,
            coefficient_budget=int(source.rejection_family.budget_bounds[1]),
            scale_count=scale_count,
            target_coarsest_dimension=source.target_coarsest_dimension,
            minimum_levels=source.minimum_levels,
            cells_per_brick=source.serialization.cells_per_brick,
            contribution_rows_per_macroblock_scale=(
                source.contribution_rows_per_macroblock_scale
            ),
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
            publication_program=source.publication_program,
            prior=reusable,
            packet_capacity=packet_capacity,
            publication_document_capacity=source.publication_window_documents,
        )
    source.sample_superwindows = (
        (window, source.sample_superwindows[1])
        if physical == 0
        else (source.sample_superwindows[0], window)
    )
    return window


__all__ = ["issue_sample_superwindow", "plan_sample_ids"]
