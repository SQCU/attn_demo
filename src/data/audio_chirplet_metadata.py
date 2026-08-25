"""Exact geometry metadata for the audio chirplet coefficient relation."""

from __future__ import annotations

import torch

from .audio_chirplet_types import PackedAudioChirpletDocuments
from .model_tensor_packets import BasisEncoderTensorPacket
from .source_sampling import exclusive_prefix_offsets


def audio_chirplet_encoder_packet(
    documents: PackedAudioChirpletDocuments,
    *,
    descriptor_width: int,
) -> BasisEncoderTensorPacket:
    """Lower fixed framing, domain geometry, then coefficient rows."""

    rows = documents.rows
    document_count = documents.sample_counts.shape[0]
    device = rows.values.device
    framing = torch.zeros(
        document_count,
        descriptor_width,
        dtype=torch.int64,
        device=device,
    )
    framing[:, 0] = 1
    geometry = torch.zeros_like(framing)
    geometry[:, 0] = documents.sample_counts
    geometry[:, 1] = documents.sample_rate
    geometry[:, 2] = documents.channel_counts
    geometry[:, 3] = len(documents.window_lengths)
    geometry[:, 4] = rows.document_offsets.diff()
    geometry[:, 5] = documents.graph.node_document_offsets.diff()
    geometry[:, 6] = documents.complete_coefficient_counts
    geometry[:, 7] = torch.round(
        torch.log2(documents.coefficient_rms) * (1 << 16)
    ).to(torch.int64)
    geometry[:, 8:12] = documents.morton_axis_bit_widths
    values = torch.stack((framing, geometry), dim=1).reshape(
        document_count * 2,
        descriptor_width,
    )
    return BasisEncoderTensorPacket(
        values=rows.values,
        addresses=rows.addresses,
        valid_counts=rows.valid_counts,
        content_document_offsets=rows.document_offsets,
        metadata_img_values=values,
        metadata_img_document_row_offsets=exclusive_prefix_offsets(
            torch.full(
                (document_count,),
                2,
                dtype=torch.int64,
                device=device,
            )
        ),
    )


__all__ = ["audio_chirplet_encoder_packet"]
