"""Exact geometry metadata for the audio chirplet coefficient relation."""

from __future__ import annotations

import math
import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from .audio_chirplet_types import AudioChirpletConfig, PackedAudioChirpletDocuments
from .basis_refinement_graph import (
    intrinsic_refinement_field,
    morton_leaf_coordinates,
    realized_refinement_field,
    signed_frequency_coordinates,
)
from .basis_rows import (
    BasisRejectionPolicy,
    PackedBasisLayout,
)
from .model_tensor_packets import BasisEncoderTensorPacket
from .source_sampling import exclusive_prefix_offsets


def audio_chirplet_encoder_packet(
    documents: PackedAudioChirpletDocuments,
    policy: BasisRejectionPolicy,
    *,
    descriptor_width: int,
    intrinsic_token_count: int,
    realized_token_count: int,
) -> BasisEncoderTensorPacket:
    """Lower geometry and both graph fields before coefficient rows."""

    rows = documents.rows
    document_count = documents.sample_counts.shape[0]
    device = rows.values.device
    geometry = torch.zeros(
        document_count,
        descriptor_width,
        dtype=torch.int64,
        device=device,
    )
    geometry[:, 0] = documents.sample_counts
    geometry[:, 1] = documents.sample_rate
    geometry[:, 2] = documents.channel_counts
    geometry[:, 3] = len(documents.window_lengths)
    geometry[:, 4] = rows.document_offsets.diff()
    geometry[:, 5] = documents.morton_axis_bit_widths.sum(1)
    geometry[:, 6] = documents.complete_coefficient_counts
    geometry[:, 7] = torch.round(
        torch.log2(documents.coefficient_rms) * (1 << 16)
    ).to(torch.int64)
    geometry[:, 8:12] = documents.morton_axis_bit_widths
    geometry[:, 12] = intrinsic_token_count
    geometry[:, 13] = realized_token_count
    geometry[:, 14] = round(
        math.log2(policy.critical_epsilon) * (1 << 16)
    )
    geometry[:, 15] = round(policy.child_logit_tail_mass * (1 << 16))
    return BasisEncoderTensorPacket(
        rows=rows,
        metadata_img_values=geometry,
        metadata_img_document_row_offsets=exclusive_prefix_offsets(
            torch.ones(document_count, dtype=torch.int64, device=device)
        ),
        intrinsic_sparsity=intrinsic_refinement_field(documents.intrinsic_graph),
        realized_sparsity=realized_refinement_field(documents.realized_graph),
    )


def audio_chirplet_layout_from_codes(
    config: AudioChirpletConfig,
    metadata_img: PackedIntegerDescriptorRows,
    codes: torch.Tensor,
    depths: torch.Tensor,
    document_ids: torch.Tensor,
) -> PackedBasisLayout:
    """Lower recovered graph leaves to the configured chirplet coordinates."""

    match config.coordinate_order:
        case ("scale", "time", "signed_frequency", "chirp_rate"):
            coordinate_inverse = signed_frequency_coordinates
    geometry = metadata_img.values
    document_count = geometry.shape[0]
    widths = geometry[:, 8:12].index_select(0, document_ids)
    coordinates = morton_leaf_coordinates(codes, widths)
    coordinates[:, 2] = coordinate_inverse(coordinates[:, 2])
    safe_scales = coordinates[:, 0].clamp(
        0,
        len(config.window_lengths) - 1,
    )
    lengths = torch.tensor(
        config.window_lengths,
        dtype=torch.int64,
        device=geometry.device,
    ).index_select(0, safe_scales)
    hops = torch.tensor(
        config.hop_lengths,
        dtype=torch.int64,
        device=geometry.device,
    ).index_select(0, safe_scales)
    window_counts = torch.div(
        geometry[:, 0].index_select(0, document_ids) + hops - 1,
        hops,
        rounding_mode="floor",
    )
    valid = coordinates[:, 0] < len(config.window_lengths)
    valid &= coordinates[:, 1] < window_counts
    valid &= coordinates[:, 2] >= -torch.div(lengths, 2, rounding_mode="floor")
    valid &= coordinates[:, 2] < torch.div(
        lengths + 1,
        2,
        rounding_mode="floor",
    )
    valid &= coordinates[:, 3] < len(config.chirp_rates_hz_per_second)
    coordinates = coordinates[valid]
    codes = codes[valid]
    depths = depths[valid]
    document_ids = document_ids[valid]
    document_offsets = exclusive_prefix_offsets(
        torch.bincount(document_ids, minlength=document_count)
    )
    return PackedBasisLayout(
        addresses=coordinates,
        morton_codes=codes,
        morton_depths=depths,
        valid_counts=geometry[:, 2].index_select(0, document_ids) * 2,
        document_ids=document_ids,
        document_offsets=document_offsets,
        normalization_scales=torch.exp2(
            geometry[:, 7].to(torch.float32) / float(1 << 16)
        ),
    )


__all__ = [
    "audio_chirplet_encoder_packet",
    "audio_chirplet_layout_from_codes",
]
