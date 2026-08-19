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
from src.data.video_packet_transport import (
    close_video_packet_descriptors,
    open_video_packet_descriptors,
)
from src.data.video_serial_cuda import load_video_decode_cuda_artifact
from src.data.video_serial_pipeline import stage_access_unit_demand
from src.data.video_serial_ring import (
    allocate_avc_serial_program_ring,
    release_avc_serial_program,
)
from src.data.video_serial_schedule import (
    VideoAccessUnitDemand,
    compile_serial_media_relation,
)


def _packet_span_demand(first: int, terminal: int) -> VideoAccessUnitDemand:
    packets = torch.arange(first, terminal, dtype=torch.int64)
    count = packets.shape[0]
    zero = torch.zeros(count, dtype=torch.int64)
    return VideoAccessUnitDemand(
        sampled_media_ids=zero,
        sampled_packet_ids=packets,
        sampled_demand_ids=zero,
        demand_media_ids=torch.zeros(1, dtype=torch.int64),
        demand_keyframe_packets=torch.tensor((first,), dtype=torch.int64),
        demand_terminal_packets=torch.tensor((terminal,), dtype=torch.int64),
        demand_access_unit_offsets=torch.tensor((0, count), dtype=torch.int64),
        access_unit_media_ids=zero,
        access_unit_packet_ids=packets,
    )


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
    arguments = parser.parse_args()

    load_video_bitstream_artifact()
    load_video_decode_cuda_artifact()
    index = index_matroska_video(arguments.path)
    parameters = parse_avc_parameter_sets(index.codec_private)
    frame_count = min(arguments.frames, index.packet_sizes.shape[0])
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
    reference = torch.empty((), dtype=torch.uint8, device="cuda")
    ring = allocate_avc_serial_program_ring(
        reference,
        parameters.sequence_values.to("cuda", non_blocking=True),
        parameters.picture_values.to("cuda", non_blocking=True),
        slot_count=arguments.slots,
        packet_byte_capacity=max(byte_capacities),
        packet_capacity=packet_capacity,
        nal_capacity=packet_capacity * 4,
        length_size=index.nal_length_size,
        maximum_macroblock_width=maximum_width,
        entropy_lane_capacity=packet_capacity * 2,
        macroblock_capacity=arguments.macroblock_capacity,
        prediction_capacity=arguments.prediction_capacity,
        transform_capacity=arguments.transform_capacity,
        coefficient_capacity=arguments.coefficient_capacity,
    )
    record = VideoMediaRecord(
        path=str(arguments.path),
        artifact_id=0,
        frame_count=index.packet_sizes.shape[0],
        width=int(parameters.sequence_values[0, 27]),
        height=int(parameters.sequence_values[0, 28]),
    )
    media = compile_serial_media_relation((index,))
    descriptors = open_video_packet_descriptors((record,))
    try:
        for ordinal, demand in enumerate(demands):
            staged = stage_access_unit_demand(
                ring, descriptors, media, demand, ordinal
            )
            torch.cuda.current_stream().wait_event(staged.ready)
            release_avc_serial_program(
                ring, staged, torch.cuda.current_stream()
            )
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        elapsed = []
        for _ in range(arguments.repetitions):
            start.record()
            staged = tuple(
                stage_access_unit_demand(
                    ring, descriptors, media, demand, ordinal
                )
                for ordinal, demand in enumerate(demands)
            )
            for item in staged:
                torch.cuda.current_stream().wait_event(item.ready)
                release_avc_serial_program(
                    ring, item, torch.cuda.current_stream()
                )
            end.record()
            end.synchronize()
            elapsed.append(start.elapsed_time(end))
        median = statistics.median(elapsed)
        print("access_units", frame_count)
        print("milliseconds_median", median)
        print("milliseconds_min", min(elapsed))
        print("milliseconds_max", max(elapsed))
        print("access_units_per_second", frame_count * 1_000.0 / median)
        print("program_counts", tuple(
            item.program.logical_counts.tolist() for item in staged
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
    finally:
        close_video_packet_descriptors(descriptors)


if __name__ == "__main__":
    main()
