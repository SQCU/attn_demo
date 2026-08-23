"""Direct CUDA lowering from packed AVC access units to device syntax.

The hot path owns no decoder object and returns no frame surface.  A caller
stages a prefetched access-unit horizon into its device byte arena, then these
out-variant functionals publish NAL, RBSP, and slice relations in stable
caller-owned storage.  The following entropy and moment stages consume those
relations without a host count read.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import torch

from ..cuda_artifact_identity import cuda_artifact_key

from .device_transition_program import (
    DeviceTransitionWorkspace,
    allocate_device_transition_workspace,
    bounded_transition_worker_blocks,
)

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIRECTORY = ROOT / "native" / "artifacts"
MANIFEST = ARTIFACT_DIRECTORY / "video_decode_cuda_manifest.json"


class AvcNALDeviceRelation(NamedTuple):
    packet_counts: torch.Tensor
    packet_offsets: torch.Tensor
    byte_offsets: torch.Tensor
    byte_sizes: torch.Tensor
    packet_ids: torch.Tensor
    unit_types: torch.Tensor
    valid: torch.Tensor
    logical_count: torch.Tensor
    packet_status: torch.Tensor


class AvcRBSPDeviceRelation(NamedTuple):
    bytes: torch.Tensor
    byte_sizes: torch.Tensor


class AvcSliceDeviceRelation(NamedTuple):
    values: torch.Tensor
    valid: torch.Tensor
    status: torch.Tensor


class AvcPredictionMetadataDeviceRelation(NamedTuple):
    reference_modifications: torch.Tensor
    prediction_weights: torch.Tensor
    reference_markings: torch.Tensor
    logical_counts: torch.Tensor
    page_counts: torch.Tensor
    reference_modification_page_lengths: torch.Tensor
    prediction_weight_page_lengths: torch.Tensor
    reference_marking_page_lengths: torch.Tensor
    reference_modification_page_next: torch.Tensor
    prediction_weight_page_next: torch.Tensor
    reference_marking_page_next: torch.Tensor
    nal_page_heads: torch.Tensor
    overflow_status: torch.Tensor


class AvcProgramDeviceRelation(NamedTuple):
    macroblocks: torch.Tensor
    predictions: torch.Tensor
    transforms: torch.Tensor
    coefficient_positions: torch.Tensor
    coefficient_values: torch.Tensor
    logical_counts: torch.Tensor
    page_counts: torch.Tensor
    macroblock_page_lengths: torch.Tensor
    prediction_page_lengths: torch.Tensor
    transform_page_lengths: torch.Tensor
    coefficient_page_lengths: torch.Tensor


class AvcPredictionTopologyRelation(NamedTuple):
    macroblocks: torch.Tensor
    macroblocks_per_packet: int


class AvcDecodedVideoProgram(NamedTuple):
    nal: AvcNALDeviceRelation
    slices: AvcSliceDeviceRelation
    prediction_metadata: AvcPredictionMetadataDeviceRelation
    blocks: AvcProgramDeviceRelation
    topology: AvcPredictionTopologyRelation
    sequence_values: torch.Tensor
    picture_values: torch.Tensor


class AvcMacroblockPublicationOperand(NamedTuple):
    hash_keys: torch.Tensor
    hash_rows: torch.Tensor
    program_rows: torch.Tensor
    publish_all: torch.Tensor
    publish_topology: torch.Tensor


class AvcEntropyDeviceWorkspace(NamedTuple):
    slice_ids: torch.Tensor
    slice_count: torch.Tensor
    context_arena: torch.Tensor
    state_arena: torch.Tensor
    motion_arena: torch.Tensor
    scratch_arena: torch.Tensor
    transitions: DeviceTransitionWorkspace
    lane_status: torch.Tensor
    lane_error_addresses: torch.Tensor
    lane_error_bits: torch.Tensor
    lane_error_phases: torch.Tensor
    overflow_status: torch.Tensor
    program: AvcProgramDeviceRelation
    topology: AvcPredictionTopologyRelation
    maximum_macroblock_width: int
    worker_blocks: int


class AvcSerialDecodeWorkspace(NamedTuple):
    nal: AvcNALDeviceRelation
    rbsp: AvcRBSPDeviceRelation
    slices: AvcSliceDeviceRelation
    prediction_metadata: AvcPredictionMetadataDeviceRelation
    entropy: AvcEntropyDeviceWorkspace


def allocate_complete_avc_publication_operand(
    reference: torch.Tensor,
) -> AvcMacroblockPublicationOperand:
    """Construct one complete syntax-and-topology publication operand."""

    return AvcMacroblockPublicationOperand(
        hash_keys=torch.full(
            (1,), -1, dtype=torch.int64, device=reference.device
        ),
        hash_rows=torch.full(
            (1,), -1, dtype=torch.int64, device=reference.device
        ),
        program_rows=torch.full(
            (1,), -1, dtype=torch.int64, device=reference.device
        ),
        publish_all=torch.ones((), dtype=torch.uint8, device=reference.device),
        publish_topology=torch.ones(
            (), dtype=torch.uint8, device=reference.device
        ),
    )


def load_video_decode_cuda_artifact() -> Path:
    manifest = json.loads(MANIFEST.read_text())
    entry = manifest["artifacts"][cuda_artifact_key()]
    artifact = ARTIFACT_DIRECTORY / str(entry["path"])
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != entry["sha256"]:
        raise RuntimeError("direct video CUDA artifact digest disagrees")
    torch.ops.load_library(str(artifact))
    return artifact


def allocate_avc_serial_decode_workspace(
    packet_bytes: torch.Tensor,
    *,
    packet_capacity: int,
    nal_capacity: int,
    maximum_macroblock_width: int,
    entropy_lane_capacity: int,
    macroblock_capacity: int,
    prediction_capacity: int,
    transform_capacity: int,
    coefficient_capacity: int,
    topology_macroblock_capacity: int,
    topology_macroblocks_per_packet: int,
) -> AvcSerialDecodeWorkspace:
    if packet_bytes.device.type != "cuda" or packet_bytes.dtype != torch.uint8:
        raise ValueError("direct AVC packet arena must be CUDA uint8")
    device = packet_bytes.device
    page_rows = 64
    prediction_metadata_capacity = entropy_lane_capacity * 64
    prediction_metadata_page_capacity = prediction_metadata_capacity // 16

    def physical_page_capacity(logical_capacity: int) -> int:
        # Every independent entropy lane owns at most one partially filled
        # terminal page.  Include that exact allocator overhead here so a
        # logical row bound cannot fail merely because its rows were produced
        # by several concurrent slices.
        with_terminal_pages = (
            logical_capacity + entropy_lane_capacity * (page_rows - 1)
        )
        return (
            (with_terminal_pages + page_rows - 1) // page_rows * page_rows
        )

    macroblock_capacity = physical_page_capacity(macroblock_capacity)
    prediction_capacity = physical_page_capacity(prediction_capacity)
    transform_capacity = physical_page_capacity(transform_capacity)
    coefficient_capacity = physical_page_capacity(coefficient_capacity)
    state_bytes = int(
        torch.ops.attn_demo_video_cuda.avc_macroblock_state_bytes()
    )
    context_bytes = int(
        torch.ops.attn_demo_video_cuda.avc_cabac_context_bytes()
    )
    scratch_bytes = int(
        torch.ops.attn_demo_video_cuda.avc_program_scratch_bytes()
    )
    compiled_entropy = (
        torch.ops.attn_demo_video_cuda
        .avc_program_entropy_compiled_properties(packet_bytes)
    )
    nal = AvcNALDeviceRelation(
        packet_counts=torch.empty(
            packet_capacity, dtype=torch.int64, device=device
        ),
        packet_offsets=torch.empty(
            packet_capacity + 1, dtype=torch.int64, device=device
        ),
        byte_offsets=torch.empty(nal_capacity, dtype=torch.int64, device=device),
        byte_sizes=torch.empty(nal_capacity, dtype=torch.int64, device=device),
        packet_ids=torch.empty(nal_capacity, dtype=torch.int64, device=device),
        unit_types=torch.empty(nal_capacity, dtype=torch.uint8, device=device),
        valid=torch.empty(nal_capacity, dtype=torch.uint8, device=device),
        logical_count=torch.empty((), dtype=torch.int64, device=device),
        packet_status=torch.empty(
            packet_capacity, dtype=torch.int32, device=device
        ),
    )
    return AvcSerialDecodeWorkspace(
        nal=nal,
        rbsp=AvcRBSPDeviceRelation(
            bytes=torch.empty_like(packet_bytes),
            byte_sizes=torch.empty(
                nal_capacity, dtype=torch.int64, device=device
            ),
        ),
        slices=AvcSliceDeviceRelation(
            values=torch.empty(
                nal_capacity, 30, dtype=torch.int64, device=device
            ),
            valid=torch.empty(nal_capacity, dtype=torch.uint8, device=device),
            status=torch.empty(nal_capacity, dtype=torch.int32, device=device),
        ),
        prediction_metadata=AvcPredictionMetadataDeviceRelation(
            reference_modifications=torch.empty(
                prediction_metadata_capacity,
                16,
                dtype=torch.uint8,
                device=device,
            ),
            prediction_weights=torch.empty(
                prediction_metadata_capacity,
                32,
                dtype=torch.uint8,
                device=device,
            ),
            reference_markings=torch.empty(
                prediction_metadata_capacity,
                32,
                dtype=torch.uint8,
                device=device,
            ),
            logical_counts=torch.empty(3, dtype=torch.int64, device=device),
            page_counts=torch.empty(3, dtype=torch.int64, device=device),
            reference_modification_page_lengths=torch.empty(
                prediction_metadata_page_capacity,
                dtype=torch.int32,
                device=device,
            ),
            prediction_weight_page_lengths=torch.empty(
                prediction_metadata_page_capacity,
                dtype=torch.int32,
                device=device,
            ),
            reference_marking_page_lengths=torch.empty(
                prediction_metadata_page_capacity,
                dtype=torch.int32,
                device=device,
            ),
            reference_modification_page_next=torch.empty(
                prediction_metadata_page_capacity,
                dtype=torch.int64,
                device=device,
            ),
            prediction_weight_page_next=torch.empty(
                prediction_metadata_page_capacity,
                dtype=torch.int64,
                device=device,
            ),
            reference_marking_page_next=torch.empty(
                prediction_metadata_page_capacity,
                dtype=torch.int64,
                device=device,
            ),
            nal_page_heads=torch.empty(
                nal_capacity, 3, dtype=torch.int64, device=device
            ),
            overflow_status=torch.empty((), dtype=torch.int32, device=device),
        ),
        entropy=AvcEntropyDeviceWorkspace(
            slice_ids=torch.empty(
                entropy_lane_capacity, dtype=torch.int64, device=device
            ),
            slice_count=torch.empty((), dtype=torch.int64, device=device),
            context_arena=torch.empty(
                entropy_lane_capacity,
                context_bytes,
                dtype=torch.uint8,
                device=device,
            ),
            state_arena=torch.empty(
                maximum_macroblock_width,
                entropy_lane_capacity,
                state_bytes,
                dtype=torch.uint8,
                device=device,
            ),
            motion_arena=torch.empty(
                2,
                16,
                2,
                maximum_macroblock_width,
                entropy_lane_capacity,
                dtype=torch.int16,
                device=device,
            ),
            scratch_arena=torch.empty(
                entropy_lane_capacity,
                scratch_bytes,
                dtype=torch.uint8,
                device=device,
            ),
            transitions=allocate_device_transition_workspace(
                torch.empty(
                    entropy_lane_capacity, dtype=torch.int64, device=device
                )
            ),
            lane_status=torch.empty(
                entropy_lane_capacity, dtype=torch.int32, device=device
            ),
            lane_error_addresses=torch.empty(
                entropy_lane_capacity, dtype=torch.int64, device=device
            ),
            lane_error_bits=torch.empty(
                entropy_lane_capacity, dtype=torch.int64, device=device
            ),
            lane_error_phases=torch.empty(
                entropy_lane_capacity, dtype=torch.int32, device=device
            ),
            overflow_status=torch.empty((), dtype=torch.int32, device=device),
            program=AvcProgramDeviceRelation(
                macroblocks=torch.empty(
                    macroblock_capacity, 64, dtype=torch.uint8, device=device
                ),
                predictions=torch.empty(
                    prediction_capacity, 32, dtype=torch.uint8, device=device
                ),
                transforms=torch.empty(
                    transform_capacity, 32, dtype=torch.uint8, device=device
                ),
                coefficient_positions=torch.empty(
                    coefficient_capacity, dtype=torch.uint8, device=device
                ),
                coefficient_values=torch.empty(
                    coefficient_capacity, dtype=torch.int32, device=device
                ),
                logical_counts=torch.empty(4, dtype=torch.int64, device=device),
                page_counts=torch.empty(4, dtype=torch.int64, device=device),
                macroblock_page_lengths=torch.empty(
                    macroblock_capacity // page_rows,
                    dtype=torch.int32,
                    device=device,
                ),
                prediction_page_lengths=torch.empty(
                    prediction_capacity // page_rows,
                    dtype=torch.int32,
                    device=device,
                ),
                transform_page_lengths=torch.empty(
                    transform_capacity // page_rows,
                    dtype=torch.int32,
                    device=device,
                ),
                coefficient_page_lengths=torch.empty(
                    coefficient_capacity // page_rows,
                    dtype=torch.int32,
                    device=device,
                ),
            ),
            topology=AvcPredictionTopologyRelation(
                macroblocks=torch.empty(
                    topology_macroblock_capacity,
                    24,
                    dtype=torch.uint8,
                    device=device,
                ),
                macroblocks_per_packet=topology_macroblocks_per_packet,
            ),
            maximum_macroblock_width=maximum_macroblock_width,
            worker_blocks=bounded_transition_worker_blocks(
                compiled_entropy, entropy_lane_capacity
            ),
        ),
    )


def lower_avc_serial_program_out(
    packet_bytes: torch.Tensor,
    packet_offsets: torch.Tensor,
    sequence_values: torch.Tensor,
    picture_values: torch.Tensor,
    publication: AvcMacroblockPublicationOperand,
    workspace: AvcSerialDecodeWorkspace,
    *,
    length_size: int,
) -> AvcDecodedVideoProgram:
    torch.ops.attn_demo_video_cuda.index_length_prefixed_avc_out(
        packet_bytes,
        packet_offsets,
        length_size,
        workspace.nal.packet_counts,
        workspace.nal.packet_offsets,
        workspace.nal.byte_offsets,
        workspace.nal.byte_sizes,
        workspace.nal.packet_ids,
        workspace.nal.unit_types,
        workspace.nal.valid,
        workspace.nal.logical_count.reshape(1),
        workspace.nal.packet_status,
    )
    torch.ops.attn_demo_video_cuda.compact_avc_rbsp_out(
        packet_bytes,
        workspace.nal.byte_offsets,
        workspace.nal.byte_sizes,
        workspace.rbsp.bytes,
        workspace.rbsp.byte_sizes,
    )
    torch.ops.attn_demo_video_cuda.parse_avc_slice_headers_out(
        workspace.rbsp.bytes,
        workspace.nal.byte_offsets,
        workspace.rbsp.byte_sizes,
        workspace.nal.packet_ids,
        sequence_values,
        picture_values,
        workspace.prediction_metadata.reference_modifications,
        workspace.prediction_metadata.prediction_weights,
        workspace.prediction_metadata.reference_markings,
        workspace.prediction_metadata.logical_counts,
        workspace.prediction_metadata.page_counts,
        workspace.prediction_metadata.reference_modification_page_lengths,
        workspace.prediction_metadata.prediction_weight_page_lengths,
        workspace.prediction_metadata.reference_marking_page_lengths,
        workspace.prediction_metadata.reference_modification_page_next,
        workspace.prediction_metadata.prediction_weight_page_next,
        workspace.prediction_metadata.reference_marking_page_next,
        workspace.prediction_metadata.nal_page_heads,
        workspace.prediction_metadata.overflow_status.reshape(1),
        workspace.slices.values,
        workspace.slices.valid,
        workspace.slices.status,
    )
    entropy = workspace.entropy
    program = entropy.program
    topology = entropy.topology
    torch.ops.attn_demo_video_cuda.decode_avc_program_out(
        workspace.rbsp.bytes,
        workspace.nal.byte_offsets,
        workspace.rbsp.byte_sizes,
        workspace.nal.packet_ids,
        workspace.slices.values,
        workspace.slices.valid,
        sequence_values,
        picture_values,
        publication.hash_keys,
        publication.hash_rows,
        publication.program_rows,
        publication.publish_all.reshape(1),
        publication.publish_topology.reshape(1),
        topology.macroblocks,
        topology.macroblocks_per_packet,
        entropy.slice_ids,
        entropy.slice_count.reshape(1),
        entropy.context_arena,
        entropy.state_arena,
        entropy.motion_arena,
        entropy.scratch_arena,
        entropy.transitions.queue_rows,
        entropy.transitions.queue_sequence,
        entropy.transitions.queue_head,
        entropy.transitions.queue_tail,
        entropy.transitions.outstanding_count,
        entropy.transitions.complete,
        entropy.maximum_macroblock_width,
        program.macroblocks,
        program.predictions,
        program.transforms,
        program.coefficient_positions,
        program.coefficient_values,
        program.logical_counts,
        program.page_counts,
        program.macroblock_page_lengths,
        program.prediction_page_lengths,
        program.transform_page_lengths,
        program.coefficient_page_lengths,
        entropy.lane_status,
        entropy.lane_error_addresses,
        entropy.lane_error_bits,
        entropy.lane_error_phases,
        entropy.overflow_status.reshape(1),
        entropy.worker_blocks,
    )
    return AvcDecodedVideoProgram(
        nal=workspace.nal,
        slices=workspace.slices,
        prediction_metadata=workspace.prediction_metadata,
        blocks=program,
        topology=topology,
        sequence_values=sequence_values,
        picture_values=picture_values,
    )


__all__ = [
    "AvcNALDeviceRelation",
    "AvcEntropyDeviceWorkspace",
    "AvcDecodedVideoProgram",
    "AvcMacroblockPublicationOperand",
    "AvcProgramDeviceRelation",
    "AvcRBSPDeviceRelation",
    "AvcSerialDecodeWorkspace",
    "AvcSliceDeviceRelation",
    "AvcPredictionMetadataDeviceRelation",
    "AvcPredictionTopologyRelation",
    "allocate_avc_serial_decode_workspace",
    "allocate_complete_avc_publication_operand",
    "load_video_decode_cuda_artifact",
    "lower_avc_serial_program_out",
]
