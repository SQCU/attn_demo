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
    audio_chirplet_config_from_mapping,
)
from .audio_chirplet_metadata import audio_chirplet_encoder_packet
from .audio_media import (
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
    durations_seconds: tuple[int, ...]
    chirplet: AudioChirpletConfig
    metric_functional: TaskMetricFunctional
    sample: Callable[[Sequence[int]], PackedAudioClips]
    prepare: Callable[
        [Sequence[int], AudioChirpletPolicy],
        PreparedAudioChirpletAutoencoding,
    ]


def open_audio_chirplet_autoencoding_data_module(
    *,
    model_configuration: Mapping[str, object],
    data_configuration: Mapping[str, object],
    device: torch.device,
) -> AudioChirpletAutoencodingDataModule:
    """Select the audio basis operation before any model call."""

    values = data_configuration["config"]
    metadata = model_configuration["metadata_rvq"]
    chirplet = audio_chirplet_config_from_mapping(
        model_configuration["task_basis"]["audio_chirplet"]
    )
    population = load_audio_media_population(str(values["manifest"]))
    durations_seconds = tuple(int(value) for value in values["durations_seconds"])
    sampling_seed = int(values["sampling_seed"])
    descriptor_width = int(metadata["descriptor_width"])
    sparsity_metadata = model_configuration["metadata_sparsity_rvq"]
    intrinsic_token_count = int(
        sparsity_metadata["intrinsic_field"]["stage_count"]
    )
    realized_token_count = int(
        sparsity_metadata["realized_graph"]["stage_count"]
    )
    analysis = {
        "zero_extension_v1": analyze_audio_chirplets,
    }[chirplet.boundary_law]

    def sample(sample_ids: Sequence[int]) -> PackedAudioClips:
        identities = torch.tensor(tuple(sample_ids), dtype=torch.int64)
        schedule = compile_uniform_audio_clip_schedule(
            identities,
            population,
            durations_seconds=durations_seconds,
            sampling_seed=sampling_seed,
        )
        return pack_audio_clips(population, schedule, device=device)

    def prepare(
        sample_ids: Sequence[int],
        policy: AudioChirpletPolicy,
    ) -> PreparedAudioChirpletAutoencoding:
        clips = sample(sample_ids)
        target = analysis(clips, chirplet, policy)
        return PreparedAudioChirpletAutoencoding(
            waveforms=clips,
            target=target,
            encoder=audio_chirplet_encoder_packet(
                target,
                descriptor_width=descriptor_width,
                intrinsic_token_count=intrinsic_token_count,
                realized_token_count=realized_token_count,
            ),
            policy=policy,
        )

    return AudioChirpletAutoencodingDataModule(
        durations_seconds=durations_seconds,
        chirplet=chirplet,
        metric_functional=TaskMetricFunctional(
            name="complete_complex_audio_chirplet_frame_v1",
            measure=audio_chirplet_task_metric_relation,
        ),
        sample=sample,
        prepare=prepare,
    )


__all__ = [
    "AudioChirpletAutoencodingDataModule",
    "PreparedAudioChirpletAutoencoding",
    "open_audio_chirplet_autoencoding_data_module",
]
