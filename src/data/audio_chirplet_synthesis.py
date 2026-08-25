"""Canonical-dual waveform synthesis from selected chirplet coefficients."""

from __future__ import annotations

import torch

from .audio_chirplet_analysis import _chirp_demodulation, _window_values
from .audio_chirplet_types import PackedAudioChirpletDocuments
from .audio_media import PackedAudioClips
from .source_sampling import exclusive_prefix_offsets


def _document_waveform_relation(
    documents: PackedAudioChirpletDocuments,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    offsets = exclusive_prefix_offsets(documents.sample_counts)
    document_ids = torch.repeat_interleave(
        torch.arange(
            documents.sample_counts.shape[0],
            dtype=torch.int64,
            device=documents.rows.values.device,
        ),
        documents.sample_counts,
    )
    local_samples = (
        torch.arange(offsets[-1], device=documents.rows.values.device)
        - offsets[document_ids]
    )
    return offsets, document_ids, local_samples


def _window_relation(
    documents: PackedAudioChirpletDocuments,
    *,
    length: int,
    hop: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sample_counts = documents.sample_counts
    window_counts = torch.div(
        sample_counts + hop - 1,
        hop,
        rounding_mode="floor",
    )
    window_offsets = exclusive_prefix_offsets(window_counts)
    window_documents = torch.repeat_interleave(
        torch.arange(
            sample_counts.shape[0],
            dtype=torch.int64,
            device=sample_counts.device,
        ),
        window_counts,
    )
    window_ordinals = (
        torch.arange(window_offsets[-1], device=sample_counts.device)
        - window_offsets[window_documents]
    )
    local_samples = (
        window_ordinals[:, None] * hop
        + torch.arange(length, device=sample_counts.device)[None, :]
    )
    live = local_samples < sample_counts[window_documents, None]
    return window_offsets, window_documents, local_samples, live


def synthesize_audio_chirplets(
    documents: PackedAudioChirpletDocuments,
    coefficient_values: torch.Tensor,
    *,
    window_law: str,
) -> PackedAudioClips:
    """Scatter selected coefficients through the complete frame's dual."""

    rows = documents.rows
    output_offsets, _, _ = _document_waveform_relation(documents)
    output = torch.zeros(
        int(output_offsets[-1]),
        documents.channel_capacity,
        dtype=torch.float32,
        device=rows.values.device,
    )
    denominator = torch.zeros(
        int(output_offsets[-1]),
        dtype=torch.float32,
        device=rows.values.device,
    )
    scalar_values = coefficient_values[:, : 2 * documents.channel_capacity].to(
        torch.float32
    ).view(rows.values.shape[0], documents.channel_capacity, 2)
    complex_values = torch.view_as_complex(scalar_values.contiguous())
    rate_count = len(documents.chirp_rates_hz_per_second)
    for scale_index, (length, hop) in enumerate(
        zip(documents.window_lengths, documents.hop_lengths)
    ):
        window_offsets, window_documents, local_samples, live = _window_relation(
            documents,
            length=length,
            hop=hop,
        )
        window = _window_values(length, window_law, device=rows.values.device)
        output_positions = (
            output_offsets[window_documents, None]
            + local_samples.clamp_max(
                documents.sample_counts[window_documents, None] - 1
            )
        )
        denominator.index_add_(
            0,
            output_positions[live],
            window.square()[None, :].expand_as(live)[live] * rate_count,
        )
        for rate_index, chirp_rate in enumerate(
            documents.chirp_rates_hz_per_second
        ):
            selected = torch.nonzero(
                rows.addresses[:, 0].eq(scale_index)
                & rows.addresses[:, 3].eq(rate_index)
            ).flatten()
            dense = torch.zeros(
                window_documents.shape[0],
                length,
                documents.channel_capacity,
                dtype=torch.complex64,
                device=rows.values.device,
            )
            selected_documents = rows.document_ids.index_select(0, selected)
            global_windows = (
                window_offsets[selected_documents]
                + rows.addresses[selected, 1]
            )
            frequency_indices = torch.remainder(rows.addresses[selected, 2], length)
            dense.view(-1, documents.channel_capacity).index_add_(
                0,
                global_windows * length + frequency_indices,
                complex_values.index_select(0, selected),
            )
            remodulation = _chirp_demodulation(
                length,
                chirp_rate,
                documents.sample_rate,
                device=rows.values.device,
            ).conj()
            synthesized = (
                torch.fft.ifft(dense, dim=1, norm="ortho")
                * remodulation[None, :, None]
                * window[None, :, None]
            ).real
            output.index_add_(
                0,
                output_positions[live],
                synthesized[live],
            )
    output /= denominator[:, None]
    return PackedAudioClips(
        values=output,
        document_offsets=output_offsets,
        channel_counts=documents.channel_counts,
        sample_rate=documents.sample_rate,
        sample_ids=documents.sample_ids,
        duration_indices=documents.duration_indices,
        media_indices=documents.media_indices,
        media_start_samples=documents.media_start_samples,
        artifact_ids=documents.artifact_ids,
    )


__all__ = ["synthesize_audio_chirplets"]
