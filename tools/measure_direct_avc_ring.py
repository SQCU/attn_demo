"""Measure bounded packet retrieval plus concurrent direct AVC lowering."""

from argparse import ArgumentParser
from pathlib import Path
import statistics

import torch

from src.data.video_bitstream_aot import (
    index_matroska_video,
    load_video_bitstream_artifact,
    parse_avc_parameter_sets,
)
from src.data.video_manifest import VideoMediaRecord
from src.data.video_sampling_schedule import (
    compile_video_media_catalog,
    compile_video_sampling_schedule,
)
from src.data.video_moment_query import (
    allocate_avc_moment_query_workspace,
    compile_avc_moment_demand_out,
    resolve_avc_moment_queries_out,
)
from src.data.video_packet_transport import (
    close_video_packet_descriptors,
    open_video_packet_descriptors,
)
from src.data.video_serial_cuda import (
    allocate_dense_avc_publication_operand,
    load_video_decode_cuda_artifact,
)
from src.data.video_serial_pipeline import stage_access_unit_demand
from src.data.video_serial_ring import (
    AvcSerialSlotCompiledProperties,
    allocate_avc_serial_program_ring,
    release_avc_serial_program,
)
from src.data.video_serial_schedule import (
    VideoAccessUnitDemand,
    compile_access_unit_demand,
    compile_serial_media_relation,
)
from src.data.video_reference_program import (
    allocate_avc_reference_program,
    resolve_avc_reference_program_out,
)
from src.data.video_direct_prediction import (
    resolve_avc_direct_predictions_out,
)
from src.data.video_macroblock_residual import (
    allocate_avc_macroblock_residual_relation,
    assemble_avc_macroblock_residuals_out,
)
from src.data.video_prediction_dependency import (
    allocate_avc_prediction_dependency_state,
    expand_avc_prediction_dependencies_out,
)
from src.data.video_sample_schedule import (
    allocate_avc_sample_schedule_relation,
    compile_avc_sample_schedule_out,
)
from src.data.video_sample_reconstruction import (
    allocate_avc_macroblock_sample_relation,
    reconstruct_avc_macroblock_samples_out,
)
from src.data.video_query_child_moments import (
    allocate_avc_query_child_moment_workspace,
    avc_query_child_moments_out,
)
from src.terminal_host import terminal_host_tensor


def _packet_span_demand(first: int, terminal: int) -> VideoAccessUnitDemand:
    packets = torch.arange(first, terminal, dtype=torch.int64)
    count = packets.shape[0]
    zero = torch.zeros(count, dtype=torch.int64)
    return VideoAccessUnitDemand(
        sampled_media_ids=zero,
        sampled_packet_ids=packets,
        sampled_demand_ids=zero,
        demand_group_ids=torch.zeros(1, dtype=torch.int64),
        demand_media_ids=torch.zeros(1, dtype=torch.int64),
        demand_keyframe_packets=torch.tensor((first,), dtype=torch.int64),
        demand_terminal_packets=torch.tensor((terminal,), dtype=torch.int64),
        demand_access_unit_offsets=torch.tensor((0, count), dtype=torch.int64),
        access_unit_media_ids=zero,
        access_unit_packet_ids=packets,
    )


def _counted_row_validity(
    row_count: int,
    page_lengths: torch.Tensor,
) -> torch.Tensor:
    page_rows = row_count // page_lengths.numel()
    rows = torch.arange(row_count, device=page_lengths.device)
    return rows.remainder(page_rows) < page_lengths[
        rows.div(page_rows, rounding_mode="floor")
    ]


def _report_macroblock_program(
    program,
    *,
    nal: int | None,
    address: int,
) -> None:
    transforms = program.transforms
    valid = _counted_row_validity(
        transforms.shape[0], program.transform_page_lengths
    )
    identities = transforms.view(torch.int64)[:, 0]
    selected_identity = torch.bitwise_and(
        identities, 0xffffffff
    ) == address
    if nal is not None:
        selected_identity = torch.logical_and(
            selected_identity,
            torch.bitwise_right_shift(identities, 32) == nal,
        )
    selected = torch.nonzero(
        torch.logical_and(valid, selected_identity),
        as_tuple=False,
    ).flatten()
    selected_transforms = transforms[selected]
    macroblock_valid = _counted_row_validity(
        program.macroblocks.shape[0], program.macroblock_page_lengths
    )
    macroblock_identities = program.macroblocks.view(torch.int64)[:, 0]
    macroblock_selected = torch.bitwise_and(
        macroblock_identities, 0xffffffff
    ) == address
    if nal is not None:
        macroblock_selected = torch.logical_and(
            macroblock_selected,
            torch.bitwise_right_shift(macroblock_identities, 32) == nal,
        )
    prediction_valid = _counted_row_validity(
        program.predictions.shape[0], program.prediction_page_lengths
    )
    prediction_identities = program.predictions.view(torch.int64)[:, 0]
    prediction_selected = torch.bitwise_and(
        prediction_identities, 0xffffffff
    ) == address
    if nal is not None:
        prediction_selected = torch.logical_and(
            prediction_selected,
            torch.bitwise_right_shift(prediction_identities, 32) == nal,
        )
    begins = selected_transforms.view(torch.int64)[:, 1]
    counts = selected_transforms[:, 23].to(torch.int64)
    coefficient_offsets = torch.arange(64, device=transforms.device)
    coefficient_rows = begins[:, None] + coefficient_offsets
    coefficient_valid = coefficient_offsets[None, :] < counts[:, None]
    coefficient_rows = coefficient_rows.clamp_max(
        program.coefficient_positions.shape[0] - 1
    )
    coefficient_relation = torch.stack(
        (
            torch.arange(
                selected.shape[0], device=transforms.device
            )[:, None].expand_as(coefficient_rows),
            program.coefficient_positions[coefficient_rows].to(torch.int64),
            program.coefficient_values[coefficient_rows].to(torch.int64),
        ),
        dim=2,
    )[coefficient_valid]
    print(
        "macroblock_program_rows",
        terminal_host_tensor(
            program.macroblocks[
                torch.logical_and(macroblock_valid, macroblock_selected)
            ]
        ),
    )
    print(
        "macroblock_prediction_rows",
        terminal_host_tensor(
            program.predictions[
                torch.logical_and(prediction_valid, prediction_selected)
            ]
        ),
    )
    print(
        "macroblock_transform_rows",
        terminal_host_tensor(selected_transforms),
    )
    print(
        "macroblock_coefficient_relation",
        terminal_host_tensor(coefficient_relation),
    )


def _keyframe_rooted_demands(
    packet_flags: torch.Tensor,
    terminal: int,
    slot_count: int,
) -> tuple[VideoAccessUnitDemand, ...]:
    keyframes = torch.nonzero(
        torch.bitwise_and(packet_flags[:terminal], 1) != 0,
        as_tuple=False,
    ).flatten()
    if keyframes.numel() == 0 or int(keyframes[0]) != 0:
        raise ValueError("the measured AVC stream does not begin at a keyframe")
    slot_keyframe_offsets = torch.linspace(
        0,
        keyframes.shape[0],
        slot_count + 1,
        dtype=torch.float64,
    ).floor().to(torch.int64)
    demands = []
    for slot in range(slot_count):
        root_begin = int(slot_keyframe_offsets[slot])
        root_terminal = int(slot_keyframe_offsets[slot + 1])
        if root_begin == root_terminal:
            continue
        roots = keyframes[root_begin:root_terminal]
        packet_begin = int(roots[0])
        packet_terminal = (
            int(keyframes[root_terminal])
            if root_terminal < keyframes.shape[0]
            else terminal
        )
        terminals = torch.cat((
            roots[1:],
            torch.tensor((packet_terminal,), dtype=torch.int64),
        ))
        packets = torch.arange(
            packet_begin, packet_terminal, dtype=torch.int64
        )
        gop_count = roots.shape[0]
        demands.append(VideoAccessUnitDemand(
            sampled_media_ids=torch.zeros(gop_count, dtype=torch.int64),
            sampled_packet_ids=terminals - 1,
            sampled_demand_ids=torch.arange(gop_count, dtype=torch.int64),
            demand_group_ids=torch.zeros(gop_count, dtype=torch.int64),
            demand_media_ids=torch.zeros(gop_count, dtype=torch.int64),
            demand_keyframe_packets=roots,
            demand_terminal_packets=terminals,
            demand_access_unit_offsets=torch.cat((
                torch.zeros(1, dtype=torch.int64),
                terminals - packet_begin,
            )),
            access_unit_media_ids=torch.zeros_like(packets),
            access_unit_packet_ids=packets,
        ))
    return tuple(demands)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--frames", type=int, default=6_000)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--macroblock-capacity", type=int, required=True)
    parser.add_argument("--prediction-capacity", type=int, required=True)
    parser.add_argument("--transform-capacity", type=int, required=True)
    parser.add_argument("--coefficient-capacity", type=int, required=True)
    parser.add_argument(
        "--unique-macroblocks-per-frame-capacity", type=int, default=1_024
    )
    parser.add_argument("--compile-moment-prefix", action="store_true")
    parser.add_argument("--resolve-reference-program", action="store_true")
    parser.add_argument("--assemble-residual-program", action="store_true")
    parser.add_argument("--reconstruct-samples", action="store_true")
    parser.add_argument("--expand-prediction-dependencies", action="store_true")
    parser.add_argument("--sampled-presentation", action="store_true")
    parser.add_argument("--report-unresolved-queries", action="store_true")
    parser.add_argument("--report-program-nal", type=int)
    parser.add_argument("--report-program-address", type=int)
    parser.add_argument("--report-stage-timing", action="store_true")
    arguments = parser.parse_args()

    load_video_bitstream_artifact()
    load_video_decode_cuda_artifact()
    index = index_matroska_video(arguments.path)
    parameters = parse_avc_parameter_sets(index.codec_private)
    frame_count = min(arguments.frames, index.packet_sizes.shape[0])
    record = VideoMediaRecord(
        path=str(arguments.path),
        artifact_id=0,
        frame_count=index.packet_sizes.shape[0],
        width=int(parameters.sequence_values[0, 27]),
        height=int(parameters.sequence_values[0, 28]),
    )
    media = compile_serial_media_relation((index,))
    if arguments.sampled_presentation:
        sample_ids = torch.arange(frame_count, dtype=torch.int64)[None]
        sampling = compile_video_sampling_schedule(
            sample_ids,
            compile_video_media_catalog(((record,),)),
            population_stride=1 << 40,
            decode_span=256,
            sampling_seed=20260818,
        )
        demands = (
            compile_access_unit_demand(
                sampling,
                media,
                torch.zeros(frame_count, dtype=torch.int64),
            ),
        )
    elif (
        arguments.resolve_reference_program or
        arguments.expand_prediction_dependencies
    ):
        demands = _keyframe_rooted_demands(
            index.packet_flags, frame_count, arguments.slots
        )
    else:
        slot_width = (frame_count + arguments.slots - 1) // arguments.slots
        demands = tuple(
            _packet_span_demand(
                slot * slot_width,
                min((slot + 1) * slot_width, frame_count),
            )
            for slot in range(arguments.slots)
            if slot * slot_width < frame_count
        )
    byte_capacities = tuple(
        int(index.packet_sizes[demand.access_unit_packet_ids].sum())
        for demand in demands
    )
    packet_capacity = max(
        demand.access_unit_packet_ids.shape[0] for demand in demands
    )
    maximum_width = int(parameters.sequence_values[:, 18].max())
    maximum_height = int(parameters.sequence_values[:, 19].max())
    maximum_macroblocks_per_packet = int(
        (
            parameters.sequence_values[:, 18]
            * parameters.sequence_values[:, 19]
        ).max()
    )
    demand_slot_properties = tuple(
        AvcSerialSlotCompiledProperties(
            packet_byte_capacity=byte_capacities[ordinal],
            packet_capacity=demand.access_unit_packet_ids.shape[0],
            nal_capacity=demand.access_unit_packet_ids.shape[0] * 4,
            entropy_lane_capacity=demand.access_unit_packet_ids.shape[0] * 2,
            macroblock_capacity=arguments.macroblock_capacity,
            prediction_capacity=arguments.prediction_capacity,
            transform_capacity=arguments.transform_capacity,
            coefficient_capacity=arguments.coefficient_capacity,
            topology_macroblock_capacity=(
                demand.access_unit_packet_ids.shape[0]
                * maximum_macroblocks_per_packet
                if arguments.expand_prediction_dependencies
                else 1
            ),
        )
        for ordinal, demand in enumerate(demands)
    )
    slot_properties = tuple(
        demand_slot_properties[ordinal % len(demand_slot_properties)]
        for ordinal in range(max(arguments.slots, len(demand_slot_properties)))
    )
    reference = torch.empty((), dtype=torch.uint8, device="cuda")
    ring = allocate_avc_serial_program_ring(
        reference,
        parameters.sequence_values.to("cuda", non_blocking=True),
        parameters.picture_values.to("cuda", non_blocking=True),
        slot_properties=slot_properties,
        length_size=index.nal_length_size,
        maximum_macroblock_width=maximum_width,
        topology_macroblocks_per_packet=maximum_macroblocks_per_packet,
    )
    descriptors = open_video_packet_descriptors((record,))
    query_operands = None
    macroblock_residuals = ()
    dependency_states = ()
    sample_schedules = ()
    macroblock_samples = ()
    moment_workspaces = ()
    device_demand_offsets = ()
    color_transform = None
    publications = tuple(
        allocate_dense_avc_publication_operand(reference) for _ in demands
    )
    publish_topology = torch.tensor(
        arguments.expand_prediction_dependencies,
        dtype=torch.uint8,
        device="cuda",
    )
    if arguments.compile_moment_prefix:
        document_capacities = tuple(
            demand.sampled_packet_ids.shape[0]
            if arguments.sampled_presentation
            else demand.access_unit_packet_ids.shape[0]
            for demand in demands
        )
        document_capacity = max(document_capacities)
        work_capacity = document_capacity
        cells_per_brick = 16
        query_capacity = work_capacity * cells_per_brick * 4
        image_size = torch.tensor(
            (record.height, record.width), dtype=torch.int64, device="cuda"
        )
        levels = max((min(record.height, record.width) // 16).bit_length() - 1, 1)
        documents = torch.arange(
            document_capacity, dtype=torch.int64, device="cuda"
        )
        document_packet_ids = tuple(
            (
                demand.demand_access_unit_offsets[
                    demand.sampled_demand_ids
                ]
                + demand.sampled_packet_ids
                - demand.demand_keyframe_packets[
                    demand.sampled_demand_ids
                ]
            ).to(device="cuda", non_blocking=True)
            if arguments.sampled_presentation
            else torch.arange(
                demand.access_unit_packet_ids.shape[0],
                dtype=torch.int64,
                device="cuda",
            )
            for demand in demands
        )
        query_operands = (
            tuple(
                allocate_avc_moment_query_workspace(
                    reference,
                    work_capacity=work_capacity,
                    document_capacity=document_capacity,
                    cells_per_brick=cells_per_brick,
                    contribution_capacity=query_capacity,
                    unique_macroblock_capacity=(
                        document_capacity
                        * arguments.unique_macroblocks_per_frame_capacity
                        if arguments.expand_prediction_dependencies
                        else query_capacity
                    ),
                )
                for _ in demands
            ),
            image_size[None].expand(packet_capacity, -1).contiguous(),
            torch.full(
                (document_capacity,), levels, dtype=torch.int64, device="cuda"
            ),
            document_packet_ids,
            tuple(
                torch.tensor(
                    document_capacities[ordinal],
                    dtype=torch.int64,
                    device="cuda",
                )
                for ordinal, _demand in enumerate(demands)
            ),
            torch.tensor(2, dtype=torch.int64, device="cuda"),
            documents + document_capacity,
            torch.zeros(document_capacity, dtype=torch.int64, device="cuda"),
        )
        publications = tuple(
            compile_avc_moment_demand_out(
                query_operands[0][ordinal],
                image_sizes=query_operands[1],
                levels=query_operands[2],
                document_packet_ids=query_operands[3][ordinal],
                active_document_count=query_operands[4][ordinal],
                active_scale_count=query_operands[5],
                work_group_ids=query_operands[6],
                work_local_units=query_operands[7],
                publish_topology=publish_topology,
                topology_macroblocks_per_packet=(
                    maximum_macroblocks_per_packet
                ),
            )
            for ordinal in range(len(demands))
        )
        device_demand_offsets = tuple(
            demand.demand_access_unit_offsets.to(
                device="cuda", non_blocking=True
            )
            for demand in demands
        )
        limited_range_bt709 = torch.tensor(
            (
                (1.164 / 255.0, 0.0, 1.793 / 255.0,
                 -(1.164 * 16.0 + 1.793 * 128.0) / 255.0),
                (1.164 / 255.0, -0.213 / 255.0, -0.533 / 255.0,
                 -(1.164 * 16.0 - 0.213 * 128.0 - 0.533 * 128.0) / 255.0),
                (1.164 / 255.0, 2.112 / 255.0, 0.0,
                 -(1.164 * 16.0 + 2.112 * 128.0) / 255.0),
            ),
            dtype=torch.float32,
            device="cuda",
        )
        color_transform = limited_range_bt709[None].expand(
            document_capacity, -1, -1
        ).contiguous()
        if arguments.assemble_residual_program:
            macroblock_residuals = tuple(
                allocate_avc_macroblock_residual_relation(workspace.relation)
                for workspace in query_operands[0]
            )
            sample_schedules = tuple(
                allocate_avc_sample_schedule_relation(
                    workspace.relation,
                    packet_capacity=packet_capacity,
                    macroblocks_per_packet=maximum_macroblocks_per_packet,
                    maximum_macroblock_height=maximum_height,
                    maximum_macroblock_width=maximum_width,
                )
                for workspace in query_operands[0]
            )
            if arguments.reconstruct_samples:
                macroblock_samples = tuple(
                    allocate_avc_macroblock_sample_relation(
                        workspace, device_demand_offsets[ordinal]
                    )
                    for ordinal, workspace in enumerate(query_operands[0])
                )
                moment_workspaces = tuple(
                    allocate_avc_query_child_moment_workspace(workspace)
                    for workspace in query_operands[0]
                )
        if arguments.expand_prediction_dependencies:
            dependency_states = tuple(
                allocate_avc_prediction_dependency_state(
                    workspace,
                )
                for workspace in query_operands[0]
            )

    def compile_query_demand(ordinal: int) -> None:
        if query_operands is None:
            return
        (
            workspaces,
            image_sizes,
            levels,
            document_packet_ids,
            active_document_counts,
            active_scale_count,
            work_group_ids,
            work_local_units,
        ) = query_operands
        compile_avc_moment_demand_out(
            workspaces[ordinal],
            image_sizes=image_sizes,
            levels=levels,
            document_packet_ids=document_packet_ids[ordinal],
            active_document_count=active_document_counts[ordinal],
            active_scale_count=active_scale_count,
            work_group_ids=work_group_ids,
            work_local_units=work_local_units,
            publish_topology=publish_topology,
            topology_macroblocks_per_packet=maximum_macroblocks_per_packet,
        )

    def resolve_query_program(ordinal: int) -> None:
        if query_operands is None:
            return
        resolve_avc_moment_queries_out(query_operands[0][ordinal])

    try:
        for ordinal in range(len(demands)):
            compile_query_demand(ordinal)
        warm_staged = tuple(
            stage_access_unit_demand(
                ring, descriptors, media, demand, publications[ordinal], ordinal
            )
            for ordinal, demand in enumerate(demands)
        )
        for item in warm_staged:
            torch.cuda.current_stream().wait_event(item.ready)
        reference_programs = tuple(
            allocate_avc_reference_program(item.program)
            for item in warm_staged
        ) if (
            arguments.resolve_reference_program or
            arguments.expand_prediction_dependencies
        ) else ()
        direct_prediction_status = tuple(
            torch.empty((), dtype=torch.int32, device="cuda")
            for _ in reference_programs
        )
        for ordinal, item in enumerate(warm_staged):
            if reference_programs:
                resolve_avc_reference_program_out(
                    item.program, reference_programs[ordinal]
                )
                resolve_avc_direct_predictions_out(
                    item.program,
                    reference_programs[ordinal],
                    direct_prediction_status[ordinal],
                )
            if dependency_states:
                expand_avc_prediction_dependencies_out(
                    item.program.decoded.topology,
                    item.program.decoded.blocks,
                    item.program.decoded.slices.values,
                    query_operands[0][ordinal],
                    reference_programs[ordinal],
                    query_operands[1],
                    dependency_states[ordinal],
                )
            resolve_query_program(ordinal)
            if macroblock_residuals:
                compile_avc_sample_schedule_out(
                    query_operands[0][ordinal].relation,
                    query_operands[1],
                    sample_schedules[ordinal],
                )
                assemble_avc_macroblock_residuals_out(
                    item.program.decoded.topology,
                    item.program.decoded.blocks,
                    macroblock_residuals[ordinal],
                )
                if macroblock_samples:
                    reconstruct_avc_macroblock_samples_out(
                        item.program,
                        query_operands[0][ordinal],
                        sample_schedules[ordinal],
                        reference_programs[ordinal],
                        macroblock_residuals[ordinal],
                        query_operands[1],
                        ring.picture_values,
                        macroblock_samples[ordinal],
                    )
                    avc_query_child_moments_out(
                        query_operands[0][ordinal],
                        macroblock_samples[ordinal],
                        query_operands[1],
                        query_operands[6],
                        query_operands[5],
                        color_transform,
                        moment_workspaces[ordinal],
                    )
            release_avc_serial_program(
                ring, item, torch.cuda.current_stream()
            )
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        elapsed = []
        stage_names = (
            "query_demand",
            "serial_program",
            "reference_program",
            "dependency_closure",
            "query_resolution",
            "sample_schedule",
            "residual_program",
            "sample_reconstruction",
            "child_moments",
        )
        stage_elapsed = {name: [] for name in stage_names}
        for _ in range(arguments.repetitions):
            boundaries = [torch.cuda.Event(enable_timing=True)]
            start.record()
            boundaries[0].record()
            for ordinal in range(len(demands)):
                compile_query_demand(ordinal)
            boundaries.append(torch.cuda.Event(enable_timing=True))
            boundaries[-1].record()
            staged = tuple(
                stage_access_unit_demand(
                    ring, descriptors, media, demand, publications[ordinal], ordinal
                )
                for ordinal, demand in enumerate(demands)
            )
            for item in staged:
                torch.cuda.current_stream().wait_event(item.ready)
            boundaries.append(torch.cuda.Event(enable_timing=True))
            boundaries[-1].record()
            for ordinal, item in enumerate(staged):
                if reference_programs:
                    resolve_avc_reference_program_out(
                        item.program, reference_programs[ordinal]
                    )
                    resolve_avc_direct_predictions_out(
                        item.program,
                        reference_programs[ordinal],
                        direct_prediction_status[ordinal],
                    )
            boundaries.append(torch.cuda.Event(enable_timing=True))
            boundaries[-1].record()
            for ordinal, item in enumerate(staged):
                if dependency_states:
                    expand_avc_prediction_dependencies_out(
                        item.program.decoded.topology,
                        item.program.decoded.blocks,
                        item.program.decoded.slices.values,
                        query_operands[0][ordinal],
                        reference_programs[ordinal],
                        query_operands[1],
                        dependency_states[ordinal],
                    )
            boundaries.append(torch.cuda.Event(enable_timing=True))
            boundaries[-1].record()
            for ordinal, _item in enumerate(staged):
                resolve_query_program(ordinal)
            boundaries.append(torch.cuda.Event(enable_timing=True))
            boundaries[-1].record()
            for ordinal, _item in enumerate(staged):
                if macroblock_residuals:
                    compile_avc_sample_schedule_out(
                        query_operands[0][ordinal].relation,
                        query_operands[1],
                        sample_schedules[ordinal],
                    )
            boundaries.append(torch.cuda.Event(enable_timing=True))
            boundaries[-1].record()
            for ordinal, item in enumerate(staged):
                if macroblock_residuals:
                    assemble_avc_macroblock_residuals_out(
                        item.program.decoded.topology,
                        item.program.decoded.blocks,
                        macroblock_residuals[ordinal],
                    )
            boundaries.append(torch.cuda.Event(enable_timing=True))
            boundaries[-1].record()
            for ordinal, item in enumerate(staged):
                if macroblock_samples:
                    reconstruct_avc_macroblock_samples_out(
                        item.program,
                        query_operands[0][ordinal],
                        sample_schedules[ordinal],
                        reference_programs[ordinal],
                        macroblock_residuals[ordinal],
                        query_operands[1],
                        ring.picture_values,
                        macroblock_samples[ordinal],
                    )
            boundaries.append(torch.cuda.Event(enable_timing=True))
            boundaries[-1].record()
            for ordinal, _item in enumerate(staged):
                if macroblock_samples:
                    avc_query_child_moments_out(
                        query_operands[0][ordinal],
                        macroblock_samples[ordinal],
                        query_operands[1],
                        query_operands[6],
                        query_operands[5],
                        color_transform,
                        moment_workspaces[ordinal],
                    )
            boundaries.append(torch.cuda.Event(enable_timing=True))
            boundaries[-1].record()
            for item in staged:
                release_avc_serial_program(
                    ring, item, torch.cuda.current_stream()
                )
            end.record()
            end.synchronize()
            elapsed.append(start.elapsed_time(end))
            if arguments.report_stage_timing:
                for name, first, terminal in zip(
                    stage_names, boundaries, boundaries[1:]
                ):
                    stage_elapsed[name].append(first.elapsed_time(terminal))
        median = statistics.median(elapsed)
        decoded_access_units = sum(
            demand.access_unit_packet_ids.shape[0] for demand in demands
        )
        print("sampled_documents", frame_count)
        print("decoded_access_units", decoded_access_units)
        print("milliseconds_median", median)
        print("milliseconds_min", min(elapsed))
        print("milliseconds_max", max(elapsed))
        print(
            "milliseconds_coefficient_of_variation",
            statistics.pstdev(elapsed) / statistics.mean(elapsed),
        )
        if arguments.report_stage_timing:
            print("stage_milliseconds_median", {
                name: statistics.median(values)
                for name, values in stage_elapsed.items()
            })
        print("sampled_documents_per_second", frame_count * 1_000.0 / median)
        print(
            "decoded_access_units_per_second",
            decoded_access_units * 1_000.0 / median,
        )
        print("program_counts", tuple(
            item.program.decoded.blocks.logical_counts.tolist()
            for item in staged
        ))
        print("lane_status", tuple(
            torch.unique(
                ring.slots[index].workspace.entropy.lane_status[
                    : item.packet_count
                ],
                return_counts=True,
            )
            for index, item in enumerate(staged)
        ))
        print("prediction_metadata_counts", tuple(
            (
                terminal_host_tensor(
                    ring.slots[index].workspace.prediction_metadata.logical_counts
                ),
                int(
                    ring.slots[
                        index
                    ].workspace.prediction_metadata.overflow_status
                ),
            )
            for index, _ in enumerate(staged)
        ))
        if reference_programs:
            print("direct_prediction_status", tuple(
                terminal_host_tensor(value)
                for value in direct_prediction_status
            ))
        if (
            arguments.report_program_address is not None
        ):
            for item in staged:
                _report_macroblock_program(
                    item.program.decoded.blocks,
                    nal=arguments.report_program_nal,
                    address=arguments.report_program_address,
                )
        if query_operands is not None:
            if macroblock_samples:
                print("sample_reconstruction_status", tuple(
                    terminal_host_tensor(relation.demand_status)
                    for relation in macroblock_samples
                ))
            print("query_counts", tuple(
                (
                    int(workspace.relation.contribution_count),
                    int(workspace.relation.unique_count),
                    int(torch.count_nonzero(
                        workspace.relation.unique_program_rows >= 0
                    )),
                    int(workspace.relation.status),
                )
                for workspace in query_operands[0]
            ))
            if arguments.report_unresolved_queries:
                for ordinal, workspace in enumerate(query_operands[0]):
                    slot = ring.slots[ordinal % len(ring.slots)]
                    live_slice_count = int(slot.workspace.entropy.slice_count)
                    failed_lanes = torch.nonzero(
                        slot.workspace.entropy.lane_status[:live_slice_count],
                        as_tuple=False,
                    ).flatten()
                    failed_nals = slot.workspace.entropy.slice_ids[failed_lanes]
                    failed_rbsp_bits = (
                        slot.workspace.rbsp.byte_sizes[failed_nals] - 1
                    ) * 8
                    failed_error_bits = slot.workspace.entropy.lane_error_bits[
                        failed_lanes
                    ]
                    failed_error_phases = (
                        slot.workspace.entropy.lane_error_phases[failed_lanes]
                    )
                    print(
                        "failed_entropy_lanes",
                        ordinal,
                        terminal_host_tensor(
                            torch.stack(
                                (
                                    failed_lanes,
                                    failed_nals,
                                    slot.workspace.nal.packet_ids[failed_nals],
                                    slot.workspace.entropy.lane_status[failed_lanes].to(
                                        torch.int64
                                    ),
                                    slot.workspace.entropy.lane_error_addresses[
                                        failed_lanes
                                    ],
                                    failed_error_bits,
                                    failed_error_phases.to(torch.int64),
                                    failed_rbsp_bits,
                                    failed_error_bits - failed_rbsp_bits,
                                ),
                                dim=1,
                            )
                        ),
                    )
                    print(
                        "failed_slice_headers",
                        ordinal,
                        terminal_host_tensor(
                            slot.workspace.slices.values[failed_nals]
                        ),
                    )
                    packet_nal_counts, packet_nal_frequencies = torch.unique(
                        slot.workspace.nal.packet_counts[: staged[ordinal].packet_count],
                        return_counts=True,
                    )
                    packet_status, packet_status_counts = torch.unique(
                        slot.workspace.nal.packet_status[: staged[ordinal].packet_count],
                        return_counts=True,
                    )
                    print(
                        "packet_nal_counts",
                        ordinal,
                        terminal_host_tensor(
                            torch.stack(
                                (packet_nal_counts, packet_nal_frequencies), dim=1
                            )
                        ),
                    )
                    print(
                        "packet_status",
                        ordinal,
                        terminal_host_tensor(
                            torch.stack((packet_status, packet_status_counts), dim=1)
                        ),
                    )
                    relation = workspace.relation
                    unique_count = int(relation.unique_count)
                    keys = relation.unique_macroblock_keys[:unique_count]
                    missing = relation.unique_program_rows[:unique_count] < 0
                    missing_packets, missing_counts = torch.unique(
                        keys[missing] >> 32, return_counts=True
                    )
                    packet_summary = torch.stack(
                        (missing_packets, missing_counts), dim=1
                    )
                    print("unresolved_packet_count", ordinal, packet_summary.shape[0])
                    print(
                        "unresolved_packets_first",
                        ordinal,
                        terminal_host_tensor(packet_summary[:16]),
                    )
                    slice_rows = slot.workspace.slices.values
                    slice_packets = slice_rows[:, 0]
                    unresolved_slices = torch.isin(slice_packets, missing_packets)
                    print(
                        "unresolved_slice_fields",
                        ordinal,
                        terminal_host_tensor(
                            torch.unique(
                                slice_rows[unresolved_slices][
                                    :, (2, 3, 4, 5, 16, 17, 18, 19, 23, 24)
                                ],
                                dim=0,
                            )[:64]
                        ),
                    )
        if reference_programs:
            print("reference_status", tuple(
                terminal_host_tensor(output.demand_status)
                for output in reference_programs
            ))
        if dependency_states:
            print("prediction_dependency_counts", tuple(
                (
                    int(state.initial_unique_count),
                    int(state.inserted_count),
                    int(query_operands[0][ordinal].relation.unique_count),
                )
                for ordinal,state in enumerate(dependency_states)
            ))
        if sample_schedules:
            print("sample_schedule_status", tuple(
                (
                    schedule.maximum_wave_population,
                    int(schedule.status),
                )
                for schedule in sample_schedules
            ))
    finally:
        close_video_packet_descriptors(descriptors)


if __name__ == "__main__":
    main()
