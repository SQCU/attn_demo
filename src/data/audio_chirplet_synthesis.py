"""Canonical-dual overlap-add synthesis for the complete chirplet frame."""

from __future__ import annotations

import torch

from .audio_chirplet_analysis import _chirp_demodulation, _window_values
from .audio_chirplet_types import (
    CHIRP_RATE_ADDRESS_COLUMN,
    SIGNED_FREQUENCY_ADDRESS_COLUMN,
    WINDOW_FAMILY_ADDRESS_COLUMN,
    WINDOW_ORDINAL_ADDRESS_COLUMN,
    PackedAudioChirpletDocuments,
)
from .audio_media import PackedAudioClips
from .basis_rows import PackedBasisRows
from .source_sampling import exclusive_prefix_offsets


def _window_relation(
    documents: PackedAudioChirpletDocuments,
    *,
    length: int,
    hop: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    window_counts = torch.div(
        documents.sample_counts + hop - 1,
        hop,
        rounding_mode="floor",
    )
    window_offsets = exclusive_prefix_offsets(window_counts)
    window_documents = torch.repeat_interleave(
        torch.arange(
            documents.sample_counts.shape[0],
            dtype=torch.int64,
            device=documents.sample_counts.device,
        ),
        window_counts,
    )
    window_ordinals = (
        torch.arange(
            int(window_offsets[-1]),
            dtype=torch.int64,
            device=documents.sample_counts.device,
        )
        - window_offsets.index_select(0, window_documents)
    )
    local_samples = (
        window_ordinals[:, None] * hop
        + torch.arange(length, device=documents.sample_counts.device)[None, :]
    )
    live = local_samples < documents.sample_counts.index_select(
        0,
        window_documents,
    )[:, None]
    return window_offsets, window_documents, local_samples, live


def synthesize_audio_chirplets(
    documents: PackedAudioChirpletDocuments,
    coefficient_rows: PackedBasisRows,
) -> PackedAudioClips:
    """Zero-fill absent rows and apply the declared frame's canonical dual."""

    match documents.boundary_law:
        case "zero_extension_v1":
            pass
        case unsupported:
            raise TypeError(
                f"unsupported chirplet synthesis boundary {unsupported!r}"
            )

    rows = coefficient_rows
    output_offsets = exclusive_prefix_offsets(documents.sample_counts)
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
    scalar_values = rows.values[:, : 2 * documents.channel_capacity].to(
        torch.float32
    ).view(rows.values.shape[0], documents.channel_capacity, 2)
    complex_values = torch.view_as_complex(scalar_values.contiguous())
    rate_count = len(documents.chirp_rates_hz_per_second)

    for window_family, (length, hop) in enumerate(
        zip(documents.window_lengths, documents.hop_lengths)
    ):
        window_offsets, window_documents, local_samples, live = _window_relation(
            documents,
            length=length,
            hop=hop,
        )
        window = _window_values(
            length,
            documents.window_law,
            device=rows.values.device,
        )
        output_positions = (
            output_offsets.index_select(0, window_documents)[:, None]
            + local_samples.clamp_max(
                documents.sample_counts.index_select(0, window_documents)[:, None]
                - 1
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
                rows.addresses[:, WINDOW_FAMILY_ADDRESS_COLUMN].eq(window_family)
                & rows.addresses[:, CHIRP_RATE_ADDRESS_COLUMN].eq(rate_index)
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
                window_offsets.index_select(0, selected_documents)
                + rows.addresses.index_select(0, selected)[
                    :, WINDOW_ORDINAL_ADDRESS_COLUMN
                ]
            )
            frequency_indices = torch.remainder(
                rows.addresses.index_select(0, selected)[
                    :, SIGNED_FREQUENCY_ADDRESS_COLUMN
                ],
                length,
            )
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

    output = output / denominator[:, None]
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
