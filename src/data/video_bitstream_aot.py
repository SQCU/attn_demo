"""Explicit loader and tensor ABI for encoded video serial formats."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import NamedTuple

import torch


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIRECTORY = ROOT / "native" / "artifacts"
MANIFEST = ARTIFACT_DIRECTORY / "video_bitstream_manifest.json"
AVC_CODEC = 1


class MatroskaVideoIndex(NamedTuple):
    codec: int
    width: int
    height: int
    track_number: int
    timecode_scale: int
    nal_length_size: int
    codec_private: torch.Tensor
    packet_file_offsets: torch.Tensor
    packet_sizes: torch.Tensor
    packet_timecodes: torch.Tensor
    packet_flags: torch.Tensor


class VideoNALRelation(NamedTuple):
    byte_offsets: torch.Tensor
    byte_sizes: torch.Tensor
    packet_ids: torch.Tensor
    unit_types: torch.Tensor


class AvcParameterSetRelation(NamedTuple):
    sequence_values: torch.Tensor
    picture_values: torch.Tensor


class AvcSliceHeaderRelation(NamedTuple):
    values: torch.Tensor


class AvcBlockProgramRelation(NamedTuple):
    macroblock_values: torch.Tensor
    transform_values: torch.Tensor
    transform_coefficient_offsets: torch.Tensor
    coefficient_scan_positions: torch.Tensor
    coefficient_values: torch.Tensor


def artifact_key() -> str:
    torch_abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    cuda = "cpu" if torch.version.cuda is None else f"cu{torch.version.cuda}"
    return "-".join((
        sys.platform,
        platform.machine().lower(),
        f"torch{torch.__version__.split('+', 1)[0]}",
        cuda,
        f"cxx11abi{torch_abi}",
    )).replace("/", "_")


def load_video_bitstream_artifact() -> Path:
    manifest = json.loads(MANIFEST.read_text())
    entry = manifest["artifacts"][artifact_key()]
    artifact = ARTIFACT_DIRECTORY / str(entry["path"])
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    if digest != str(entry["sha256"]):
        raise RuntimeError("video bitstream artifact digest disagrees")
    torch.ops.load_library(str(artifact))
    return artifact


def index_matroska_video(path: str | Path) -> MatroskaVideoIndex:
    header, codec_private, offsets, sizes, timecodes, flags = (
        torch.ops.attn_demo_video_bitstream.index_matroska(str(path))
    )
    return MatroskaVideoIndex(
        codec=int(header[0]),
        width=int(header[1]),
        height=int(header[2]),
        track_number=int(header[3]),
        timecode_scale=int(header[4]),
        nal_length_size=int(header[5]),
        codec_private=codec_private,
        packet_file_offsets=offsets,
        packet_sizes=sizes,
        packet_timecodes=timecodes,
        packet_flags=flags,
    )


def read_packet_bytes_out(
    path: str | Path,
    packet_file_offsets: torch.Tensor,
    packet_sizes: torch.Tensor,
    output_offsets: torch.Tensor,
    output_bytes: torch.Tensor,
) -> None:
    torch.ops.attn_demo_video_bitstream.read_packet_bytes_out(
        str(path),
        packet_file_offsets,
        packet_sizes,
        output_offsets,
        output_bytes,
    )


def read_packet_descriptors_out(
    descriptors: torch.Tensor,
    packet_media_ids: torch.Tensor,
    packet_file_offsets: torch.Tensor,
    packet_sizes: torch.Tensor,
    output_offsets: torch.Tensor,
    output_bytes: torch.Tensor,
) -> None:
    torch.ops.attn_demo_video_bitstream.read_packet_descriptors_out(
        descriptors,
        packet_media_ids,
        packet_file_offsets,
        packet_sizes,
        output_offsets,
        output_bytes,
    )


def enqueue_packet_descriptors_out(
    reference: torch.Tensor,
    descriptors: torch.Tensor,
    packet_media_ids: torch.Tensor,
    packet_file_offsets: torch.Tensor,
    packet_sizes: torch.Tensor,
    output_offsets: torch.Tensor,
    output_bytes: torch.Tensor,
) -> None:
    torch.ops.attn_demo_video_bitstream.enqueue_packet_descriptors_out(
        reference,
        descriptors,
        packet_media_ids,
        packet_file_offsets,
        packet_sizes,
        output_offsets,
        output_bytes,
    )


def index_length_prefixed_nals(
    packet_bytes: torch.Tensor,
    packet_offsets: torch.Tensor,
    *,
    length_size: int,
    codec: int,
) -> VideoNALRelation:
    packet_count = packet_offsets.shape[0] - 1
    counts = torch.empty(packet_count, dtype=torch.int64)
    status = torch.empty((), dtype=torch.int32)
    torch.ops.attn_demo_video_bitstream.count_length_prefixed_nals_out(
        packet_bytes,
        packet_offsets,
        length_size,
        counts,
        status,
    )
    if int(status) != 0:
        raise RuntimeError("invalid length-prefixed NAL packet relation")
    offsets = torch.empty(packet_count + 1, dtype=torch.int64)
    offsets[0] = 0
    torch.cumsum(counts, dim=0, out=offsets[1:])
    nal_count = int(offsets[-1])
    byte_offsets = torch.empty(nal_count, dtype=torch.int64)
    byte_sizes = torch.empty(nal_count, dtype=torch.int64)
    packet_ids = torch.empty(nal_count, dtype=torch.int64)
    unit_types = torch.empty(nal_count, dtype=torch.uint8)
    torch.ops.attn_demo_video_bitstream.index_length_prefixed_nals_out(
        packet_bytes,
        packet_offsets,
        offsets,
        length_size,
        codec,
        byte_offsets,
        byte_sizes,
        packet_ids,
        unit_types,
    )
    return VideoNALRelation(
        byte_offsets=byte_offsets,
        byte_sizes=byte_sizes,
        packet_ids=packet_ids,
        unit_types=unit_types,
    )


def parse_avc_parameter_sets(
    codec_private: torch.Tensor,
) -> AvcParameterSetRelation:
    sequence, picture = (
        torch.ops.attn_demo_video_bitstream.parse_avc_parameter_sets(
            codec_private
        )
    )
    return AvcParameterSetRelation(sequence, picture)


def parse_avc_slice_headers(
    packet_bytes: torch.Tensor,
    nals: VideoNALRelation,
    parameter_sets: AvcParameterSetRelation,
) -> AvcSliceHeaderRelation:
    return AvcSliceHeaderRelation(
        torch.ops.attn_demo_video_bitstream.parse_avc_slice_header_relation(
            packet_bytes,
            nals.byte_offsets,
            nals.byte_sizes,
            nals.packet_ids,
            parameter_sets.sequence_values,
            parameter_sets.picture_values,
        )
    )


def decode_avc_intra_block_program(
    packet_bytes: torch.Tensor,
    nals: VideoNALRelation,
    slices: AvcSliceHeaderRelation,
    parameter_sets: AvcParameterSetRelation,
) -> AvcBlockProgramRelation:
    operation = (
        torch.ops.attn_demo_video_bitstream
        .decode_avc_intra_block_program_relation
    )
    return AvcBlockProgramRelation(
        *operation(
            packet_bytes,
            nals.byte_offsets,
            nals.byte_sizes,
            slices.values,
            parameter_sets.sequence_values,
            parameter_sets.picture_values,
        )
    )


__all__ = [
    "AVC_CODEC",
    "AvcBlockProgramRelation",
    "AvcParameterSetRelation",
    "AvcSliceHeaderRelation",
    "MatroskaVideoIndex",
    "VideoNALRelation",
    "artifact_key",
    "decode_avc_intra_block_program",
    "index_length_prefixed_nals",
    "index_matroska_video",
    "load_video_bitstream_artifact",
    "parse_avc_parameter_sets",
    "parse_avc_slice_headers",
    "read_packet_bytes_out",
    "read_packet_descriptors_out",
    "enqueue_packet_descriptors_out",
]
