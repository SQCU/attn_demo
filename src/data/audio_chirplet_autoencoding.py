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
    prepare_audio_chirplet_model_packets,
    select_audio_chirplet_policy,
)
from .audio_media import (
    AudioMediaPopulation,
    PackedAudioClips,
    compile_uniform_audio_clip_schedule,
    load_audio_media_population,
    pack_audio_clips,
)
from .model_tensor_packets import (
    BasisDecoderTensorPacket,
    BasisEncoderTensorPacket,
)
from .audio_chirplet_task_relation import audio_chirplet_task_metric_relation
from .task_metric_relation import TaskBasisMetricProgram


class PreparedAudioChirpletAutoencoding(NamedTuple):
    waveforms: PackedAudioClips
    reference: PackedAudioChirpletDocuments
    target: PackedAudioChirpletDocuments
    encoder: BasisEncoderTensorPacket
    decoder: BasisDecoderTensorPacket
    policy: AudioChirpletPolicy


class AudioChirpletAutoencodingDataModule(NamedTuple):
    population: AudioMediaPopulation
    durations_seconds: tuple[int, ...]
    sampling_seed: int
    chirplet: AudioChirpletConfig
    analysis: Callable[..., PackedAudioChirpletDocuments]
    metric_program: TaskBasisMetricProgram
    hidden_dim: int
    metadata_descriptor_width: int
    device: torch.device

    def prepare(
        self,
        sample_ids: Sequence[int],
        policy: AudioChirpletPolicy,
    ) -> PreparedAudioChirpletAutoencoding:
        identities = torch.tensor(tuple(sample_ids), dtype=torch.int64)
        schedule = compile_uniform_audio_clip_schedule(
            identities,
            self.population,
            durations_seconds=self.durations_seconds,
            sampling_seed=self.sampling_seed,
        )
        clips = pack_audio_clips(
            self.population,
            schedule,
            device=self.device,
        )
        reference = self.analysis(
            clips,
            self.chirplet,
            hidden_dim=self.hidden_dim,
        )
        target = select_audio_chirplet_policy(reference, policy)
        encoder, decoder = prepare_audio_chirplet_model_packets(
            target,
            metadata_descriptor_width=self.metadata_descriptor_width,
        )
        return PreparedAudioChirpletAutoencoding(
            waveforms=clips,
            reference=reference,
            target=target,
            encoder=encoder,
            decoder=decoder,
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
    chirplet = AudioChirpletConfig.from_mapping(values["chirplet"])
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
        metric_program=TaskBasisMetricProgram(
            name="adaptive_complex_block_chirplet_v1",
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
