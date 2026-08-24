"""Secondary waveform relation after named audio chirplet synthesis."""

from typing import NamedTuple

import torch

from .audio_media import PackedAudioClips


class AudioWaveformSynthesisRelation(NamedTuple):
    sample_ids: torch.Tensor
    metric_names: tuple[str, ...]
    metric_columns: torch.Tensor


def measure_audio_waveform_synthesis_relation(
    target: PackedAudioClips,
    reconstruction: PackedAudioClips,
) -> AudioWaveformSynthesisRelation:
    document_count = target.document_offsets.shape[0] - 1
    document_ids = torch.repeat_interleave(
        torch.arange(
            document_count,
            dtype=torch.int64,
            device=target.values.device,
        ),
        target.document_offsets.diff(),
    )
    counts = target.document_offsets.diff().to(target.values.dtype)
    error = (target.values - reconstruction.values).square().mean(1)
    signal = target.values.square().mean(1)
    mse = target.values.new_zeros(document_count).index_add(
        0, document_ids, error
    ) / counts
    power = target.values.new_zeros(document_count).index_add(
        0, document_ids, signal
    ) / counts
    normalized = mse / power.clamp_min(torch.finfo(target.values.dtype).tiny)
    return AudioWaveformSynthesisRelation(
        sample_ids=target.sample_ids,
        metric_names=(
            "waveform_mse",
            "waveform_signal_power",
            "waveform_normalized_mse",
            "waveform_snr_db",
        ),
        metric_columns=torch.stack(
            (
                mse,
                power,
                normalized,
                -10.0
                * torch.log10(
                    normalized.clamp_min(torch.finfo(target.values.dtype).tiny)
                ),
            ),
            dim=1,
        ),
    )


__all__ = [
    "AudioWaveformSynthesisRelation",
    "measure_audio_waveform_synthesis_relation",
]
