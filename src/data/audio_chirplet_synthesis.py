"""Exact bounded waveform synthesis from decoded audio chirplet programs."""

import math

import torch

from .audio_chirplet_types import PackedAudioChirpletDocuments
from .audio_media import PackedAudioClips
from .source_sampling import exclusive_prefix_offsets


def synthesize_audio_chirplets(
    documents: PackedAudioChirpletDocuments,
) -> PackedAudioClips:
    """Synthesize only from the supplied coefficient and program relations."""

    rows = documents.rows
    block_offsets = documents.program_rows.document_row_offsets
    global_blocks = block_offsets[rows.document_ids] + rows.addresses[:, 0]
    channel_capacity = documents.channel_capacity
    scalar_values = rows.values[:, : 2 * channel_capacity].to(
        torch.float32
    ).view(
        rows.values.shape[0], channel_capacity, 2
    )
    complex_values = torch.view_as_complex(scalar_values.contiguous())
    dense = torch.zeros(
        documents.program_rows.values.shape[0],
        documents.frequency_count,
        channel_capacity,
        dtype=torch.complex64,
        device=rows.values.device,
    )
    dense.view(-1, channel_capacity).index_add_(
        0,
        global_blocks * documents.frequency_count + rows.addresses[:, 1],
        complex_values,
    )
    rate_indices = documents.program_rows.values[:, 2]
    rates = torch.tensor(
        documents.chirp_rates_cycles_per_block,
        dtype=torch.float32,
        device=rows.values.device,
    )[rate_indices]
    time = (
        torch.arange(
            documents.block_size,
            dtype=torch.float32,
            device=rows.values.device,
        )
        + 0.5
    ) / documents.block_size - 0.5
    modulation = torch.polar(
        torch.ones(
            (rates.shape[0], documents.block_size),
            device=rows.values.device,
        ),
        2.0 * math.pi * rates[:, None] * time[None, :].square(),
    )
    blocks = (
        torch.fft.ifft(dense, dim=1, norm="ortho") * modulation[..., None]
    ).real
    document_offsets = exclusive_prefix_offsets(documents.sample_counts)
    document_ids = torch.repeat_interleave(
        torch.arange(
            documents.sample_counts.shape[0],
            dtype=torch.int64,
            device=rows.values.device,
        ),
        documents.sample_counts,
    )
    local_samples = (
        torch.arange(document_offsets[-1], device=rows.values.device)
        - document_offsets[document_ids]
    )
    global_block = block_offsets[document_ids] + torch.div(
        local_samples,
        documents.block_size,
        rounding_mode="floor",
    )
    return PackedAudioClips(
        values=blocks[
            global_block,
            torch.remainder(local_samples, documents.block_size),
        ],
        document_offsets=document_offsets,
        channel_counts=documents.channel_counts,
        sample_rate=documents.sample_rate,
        sample_ids=documents.sample_ids,
        duration_indices=documents.duration_indices,
        media_indices=documents.media_indices,
        media_start_samples=documents.media_start_samples,
        artifact_ids=documents.artifact_ids,
    )


__all__ = ["synthesize_audio_chirplets"]
