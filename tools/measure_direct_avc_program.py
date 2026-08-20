"""Measure one packed AVC horizon through the direct CUDA block program."""

from argparse import ArgumentParser
from pathlib import Path
import statistics

import torch

from src.terminal_host import terminal_host_array
from src.data.video_bitstream_aot import (
    index_matroska_video,
    load_video_bitstream_artifact,
    parse_avc_parameter_sets,
    read_packet_bytes_out,
)
from src.data.video_serial_cuda import (
    allocate_dense_avc_publication_operand,
    allocate_avc_serial_decode_workspace,
    load_video_decode_cuda_artifact,
    lower_avc_serial_program_out,
)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--frames", type=int, default=1_000)
    parser.add_argument("--repetitions", type=int, default=20)
    arguments = parser.parse_args()

    load_video_bitstream_artifact()
    index = index_matroska_video(arguments.path)
    packet_count = min(arguments.frames, index.packet_sizes.numel())
    packet_sizes = index.packet_sizes[:packet_count].pin_memory()
    packet_file_offsets = index.packet_file_offsets[:packet_count].pin_memory()
    packet_offsets = torch.empty(
        packet_count + 1, dtype=torch.int64, pin_memory=True
    )
    packet_offsets[0] = 0
    torch.cumsum(packet_sizes, 0, out=packet_offsets[1:])
    packet_bytes = torch.empty(
        int(packet_offsets[-1]), dtype=torch.uint8, pin_memory=True
    )
    read_packet_bytes_out(
        arguments.path,
        packet_file_offsets,
        packet_sizes,
        packet_offsets,
        packet_bytes,
    )
    parameters = parse_avc_parameter_sets(index.codec_private)

    load_video_decode_cuda_artifact()
    device_bytes = packet_bytes.to("cuda", non_blocking=True)
    device_offsets = packet_offsets.to("cuda", non_blocking=True)
    sequences = parameters.sequence_values.to("cuda", non_blocking=True)
    pictures = parameters.picture_values.to("cuda", non_blocking=True)
    maximum_width = int(parameters.sequence_values[:, 18].max())
    maximum_macroblocks = packet_count * maximum_width * int(
        parameters.sequence_values[:, 19].max()
    )
    workspace = allocate_avc_serial_decode_workspace(
        device_bytes,
        packet_capacity=packet_count,
        nal_capacity=packet_count * 4,
        length_size=index.nal_length_size,
        maximum_macroblock_width=maximum_width,
        entropy_lane_capacity=packet_count * 2,
        macroblock_capacity=maximum_macroblocks,
        prediction_capacity=maximum_macroblocks * 4,
        transform_capacity=maximum_macroblocks * 8,
        coefficient_capacity=maximum_macroblocks * 32,
        topology_macroblock_capacity=1,
        topology_macroblocks_per_packet=1,
    )

    publication = allocate_dense_avc_publication_operand(device_bytes)
    lower_avc_serial_program_out(
        device_bytes,
        device_offsets,
        sequences,
        pictures,
        publication,
        workspace,
        length_size=index.nal_length_size,
    )
    torch.cuda.synchronize()
    print("slice_count", int(workspace.entropy.slice_count))
    print("logical_counts", workspace.entropy.program.logical_counts.tolist())
    print("page_counts", workspace.entropy.program.page_counts.tolist())
    print("overflow", int(workspace.entropy.overflow_status))
    statuses = workspace.entropy.lane_status
    active = int(workspace.entropy.slice_count)
    unique, counts = torch.unique(
        statuses[:active], return_counts=True
    )
    print("lane_status", dict(zip(unique.tolist(), counts.tolist())))
    failed = statuses[:active] != 0
    failed_slices = workspace.entropy.slice_ids[:active][failed]
    print(
        "lane_failures",
        terminal_host_array(torch.stack((
            failed_slices,
            workspace.slices.values[failed_slices, 5],
            statuses[:active][failed].to(torch.int64),
            workspace.entropy.lane_error_addresses[:active][failed],
            workspace.entropy.lane_error_bits[:active][failed],
            workspace.rbsp.byte_sizes[failed_slices] * 8,
        ), dim=1)),
    )

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(arguments.repetitions):
        start.record()
        lower_avc_serial_program_out(
            device_bytes,
            device_offsets,
            sequences,
            pictures,
            publication,
            workspace,
            length_size=index.nal_length_size,
        )
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    median = statistics.median(samples)
    print("milliseconds_median", median)
    print("milliseconds_min", min(samples))
    print("milliseconds_max", max(samples))
    print("access_units_per_second", packet_count * 1_000.0 / median)


if __name__ == "__main__":
    main()
