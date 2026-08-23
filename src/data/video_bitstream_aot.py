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


class AvcParameterSetRelation(NamedTuple):
    sequence_values: torch.Tensor
    picture_values: torch.Tensor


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


def parse_avc_parameter_sets(
    codec_private: torch.Tensor,
) -> AvcParameterSetRelation:
    sequence, picture = (
        torch.ops.attn_demo_video_bitstream.parse_avc_parameter_sets(
            codec_private
        )
    )
    return AvcParameterSetRelation(sequence, picture)


__all__ = [
    "AVC_CODEC",
    "AvcParameterSetRelation",
    "MatroskaVideoIndex",
    "artifact_key",
    "index_matroska_video",
    "load_video_bitstream_artifact",
    "parse_avc_parameter_sets",
    "enqueue_packet_descriptors_out",
]
