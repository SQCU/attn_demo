"""Complete chirp-gauged lifting round trip for source diagnostics."""

from typing import NamedTuple

import torch

from .audio_chirplet_analysis import (
    audio_root_span_samples,
    complete_audio_chirplet_relation,
)
from .audio_chirplet_synthesis import synthesize_audio_chirplets
from .audio_chirplet_types import AudioChirpletConfig, PackedAudioChirpletDocuments
from .audio_media import PackedAudioClips


class AudioChirpletFrameRoundTrip(NamedTuple):
    reconstruction: PackedAudioClips
    synthesis_amplitude_mse: torch.Tensor
    coefficient_mse: torch.Tensor
    coefficient_scalar_counts: torch.Tensor


def _document_mse(
    values: torch.Tensor,
    document_offsets: torch.Tensor,
) -> torch.Tensor:
    counts = document_offsets.diff()
    documents = torch.repeat_interleave(
        torch.arange(counts.shape[0], dtype=torch.int64, device=values.device),
        counts,
    )
    sums = torch.zeros(
        counts.shape[0],
        dtype=torch.float32,
        device=values.device,
    ).index_add(0, documents, values.square().sum(1))
    return sums / (counts * values.shape[1]).to(torch.float32)


def complete_audio_chirplet_frame_roundtrip(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
) -> AudioChirpletFrameRoundTrip:
    """Analyze and synthesize the complete critically sampled basis."""

    rows, graph, span_counts, energy, rms = complete_audio_chirplet_relation(
        clips,
        config,
    )
    documents = PackedAudioChirpletDocuments(
        rows=rows,
        complete_rows=rows,
        intrinsic_graph=graph,
        realized_graph=graph,
        sample_counts=clips.document_offsets.diff(),
        channel_counts=clips.channel_counts.to(torch.int64),
        channel_capacity=clips.values.shape[1],
        sample_rate=clips.sample_rate,
        root_span_samples=audio_root_span_samples(
            clips.sample_rate,
            config.maximum_root_span_milliseconds,
        ),
        span_counts=span_counts,
        refinement_depth=config.refinement_depth,
        gauge_bin_count=config.gauge_bin_count,
        complete_coefficient_counts=rows.document_offsets.diff(),
        complete_coefficient_energy=energy,
        retained_coefficient_energy=energy,
        coefficient_rms=rms,
        sample_ids=clips.sample_ids,
        duration_indices=clips.duration_indices,
        media_indices=clips.media_indices,
        media_start_samples=clips.media_start_samples,
        artifact_ids=clips.artifact_ids,
    )
    reconstruction = synthesize_audio_chirplets(documents, rows, rows)
    scalar_counts = rows.document_offsets.diff() * clips.channel_counts
    return AudioChirpletFrameRoundTrip(
        reconstruction=reconstruction,
        synthesis_amplitude_mse=_document_mse(
            clips.values - reconstruction.values,
            clips.document_offsets,
        ),
        coefficient_mse=torch.zeros_like(rms),
        coefficient_scalar_counts=scalar_counts,
    )


__all__ = [
    "AudioChirpletFrameRoundTrip",
    "complete_audio_chirplet_frame_roundtrip",
]
