"""Persistent globally packed AVC reconstruction over compiled causal tasks."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_macroblock_residual import AvcMacroblockResidualRelation
from .video_moment_query import AvcMomentQueryWorkspace
from .video_packed_wave_tasks import AvcPackedWaveTaskRelation
from .video_reference_program import AvcReferenceProgramRelation
from .video_serial_ring import AvcScheduledVideoProgram


class AvcPackedMacroblockSamples(NamedTuple):
    """Sparse macroblock sample carrier produced by one persistent grid."""

    values: torch.Tensor
    states: torch.Tensor
    status: torch.Tensor
    worker_blocks: int


def allocate_avc_packed_macroblock_samples(
    queries: AvcMomentQueryWorkspace,
    *,
    demand_capacity: int,
    maximum_macroblock_height: int,
    maximum_macroblock_width: int,
) -> AvcPackedMacroblockSamples:
    maximum_wave_width = demand_capacity * min(
        maximum_macroblock_height,
        (maximum_macroblock_width + 1) // 2,
    )
    capacity = queries.relation.unique_macroblock_keys.shape[0]
    device = queries.relation.unique_macroblock_keys.device
    reference = queries.relation.unique_macroblock_keys
    return AvcPackedMacroblockSamples(
        values=torch.empty(capacity, 384, dtype=torch.uint8, device=device),
        states=torch.empty(capacity, dtype=torch.uint8, device=device),
        status=torch.empty((), dtype=torch.int32, device=device),
        worker_blocks=int(
            torch.ops.attn_demo_video_cuda
            .avc_packed_reconstruction_worker_blocks(
                reference, maximum_wave_width
            )
        ),
    )


def reconstruct_avc_packed_samples_out(
    program: AvcScheduledVideoProgram,
    queries: AvcMomentQueryWorkspace,
    tasks: AvcPackedWaveTaskRelation,
    references: AvcReferenceProgramRelation,
    residuals: AvcMacroblockResidualRelation,
    image_sizes: torch.Tensor,
    pictures: torch.Tensor,
    output: AvcPackedMacroblockSamples,
) -> AvcPackedMacroblockSamples:
    """Execute all globally pooled causal task levels without host traversal."""

    decoded = program.decoded
    relation = queries.relation
    metadata = decoded.prediction_metadata
    torch.ops.attn_demo_video_cuda.reconstruct_avc_packed_samples_out(
        tasks.active_level_count,
        tasks.active_levels,
        tasks.level_offsets,
        tasks.task_rows,
        tasks.wave_count,
        relation.unique_count,
        relation.unique_macroblock_keys,
        relation.unique_sample_requirements,
        queries.identity_hash_keys,
        queries.identity_hash_rows,
        decoded.topology.macroblocks_per_packet,
        image_sizes,
        decoded.topology.macroblocks,
        decoded.blocks.predictions,
        decoded.blocks.transforms,
        decoded.slices.values,
        pictures,
        metadata.prediction_weights,
        metadata.prediction_weight_page_lengths,
        metadata.prediction_weight_page_next,
        metadata.nal_page_heads,
        references.slice_reference_ids,
        references.frame_poc,
        references.frame_long_term,
        residuals.values,
        output.values,
        output.states,
        output.status,
        output.worker_blocks,
    )
    return output


__all__ = [
    "AvcPackedMacroblockSamples",
    "allocate_avc_packed_macroblock_samples",
    "reconstruct_avc_packed_samples_out",
]
