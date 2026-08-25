"""Source-selected audio chirplet programs for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import torch

from .audio_chirplet import (
    AudioChirpletConfig,
    AudioChirpletPolicy,
    PackedAudioChirpletDocuments,
    analyze_audio_chirplets,
)
from .audio_chirplet_metadata import audio_chirplet_encoder_packet
from .audio_media import (
    AudioMediaPopulation,
    PackedAudioClips,
    compile_uniform_audio_clip_schedule,
    load_audio_media_population,
    pack_audio_clips,
)
from .model_tensor_packets import (
    BasisEncoderTensorPacket,
)
from .audio_chirplet_task_relation import audio_chirplet_task_metric_relation
from .task_metric_relation import TaskMetricFunctional


class PreparedAudioChirpletAutoencoding(NamedTuple):
    waveforms: PackedAudioClips
    target: PackedAudioChirpletDocuments
    encoder: BasisEncoderTensorPacket
    policy: AudioChirpletPolicy


class AudioChirpletAutoencodingDataModule(NamedTuple):
    population: AudioMediaPopulation
    durations_seconds: tuple[int, ...]
    sampling_seed: int
    chirplet: AudioChirpletConfig
    analysis: Callable[..., PackedAudioChirpletDocuments]
    metric_functional: TaskMetricFunctional
    hidden_dim: int
    metadata_descriptor_width: int
    device: torch.device

    def sample_waveforms(
        self,
        sample_ids: Sequence[int],
    ) -> PackedAudioClips:
        identities = torch.tensor(tuple(sample_ids), dtype=torch.int64)
        schedule = compile_uniform_audio_clip_schedule(
            identities,
            self.population,
            durations_seconds=self.durations_seconds,
            sampling_seed=self.sampling_seed,
        )
        return pack_audio_clips(
            self.population,
            schedule,
            device=self.device,
        )

    def prepare(
        self,
        sample_ids: Sequence[int],
        policy: AudioChirpletPolicy,
    ) -> PreparedAudioChirpletAutoencoding:
        clips = self.sample_waveforms(sample_ids)
        target = self.analysis(
            clips,
            self.chirplet,
            policy,
            hidden_dim=self.hidden_dim,
        )
        encoder = audio_chirplet_encoder_packet(
            target,
            descriptor_width=self.metadata_descriptor_width,
        )
        return PreparedAudioChirpletAutoencoding(
            waveforms=clips,
            target=target,
            encoder=encoder,
            policy=policy,
        )


def open_audio_chirplet_autoencoding_data_module(
    *,
    model_configuration: Mapping[str, object],
    data_configuration: Mapping[str, object],
    device: torch.device,
) -> AudioChirpletAutoencodingDataModule:
    """Select the audio basis operation before any model call."""

    values = data_configuration["config"]
    metadata = model_configuration["metadata_rvq"]
    chirplet = AudioChirpletConfig.from_mapping(
        model_configuration["task_basis"]["audio_chirplet"]
    )
    analysis = {
        "zero_pad_final_block_v1": analyze_audio_chirplets,
    }[chirplet.boundary_law]
    return AudioChirpletAutoencodingDataModule(
        population=load_audio_media_population(str(values["manifest"])),
        durations_seconds=tuple(
            int(value) for value in values["durations_seconds"]
        ),
        sampling_seed=int(values["sampling_seed"]),
        chirplet=chirplet,
        analysis=analysis,
        metric_functional=TaskMetricFunctional(
            name="complete_complex_audio_chirplet_frame_v1",
            measure=audio_chirplet_task_metric_relation,
        ),
        hidden_dim=int(model_configuration["hidden_dim"]),
        metadata_descriptor_width=int(metadata["descriptor_width"]),
        device=device,
    )


__all__ = [
    "AudioChirpletAutoencodingDataModule",
    "PreparedAudioChirpletAutoencoding",
    "open_audio_chirplet_autoencoding_data_module",
]
