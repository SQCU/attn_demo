"""Source-selected audio chirplet functionals for the shared SiT boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
import torch

from .audio_chirplet import analyze_audio_chirplets, audio_chirplet_config_from_mapping
from .basis_rows import BasisRejectionPolicy
from .audio_chirplet_metadata import audio_chirplet_encoder_packet
from .audio_media import (
    PackedAudioClips,
    compile_uniform_audio_clip_schedule,
    load_audio_media_population,
    pack_audio_clips,
)
from .audio_chirplet_task_relation import audio_chirplet_task_metric_relation
from .task_metric_relation import TaskMetricFunctional
from .task_basis_types import (
    PreparedTaskBasisAutoencoding,
    TaskBasisSourceFunctionProduct,
)


def open_audio_chirplet_autoencoding_data_module(
    *,
    model_configuration: Mapping[str, object],
    data_configuration: Mapping[str, object],
    device: torch.device,
) -> TaskBasisSourceFunctionProduct:
    """Select the audio basis operation before any model call."""

    values = data_configuration["config"]
    metadata = model_configuration["metadata_rvq"]
    chirplet = audio_chirplet_config_from_mapping(
        model_configuration["task_basis"]["audio_chirplet"]
    )
    population = load_audio_media_population(values["dataset"])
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
        (
            "zero_extension_v1",
            ("scale", "time", "signed_frequency", "chirp_rate"),
        ): analyze_audio_chirplets,
    }[(chirplet.boundary_law, chirplet.coordinate_order)]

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
        policy: BasisRejectionPolicy,
    ) -> PreparedTaskBasisAutoencoding:
        clips = sample(sample_ids)
        target = analysis(clips, chirplet, policy)
        return PreparedTaskBasisAutoencoding(
            source_reference=clips,
            target=target,
            encoder=audio_chirplet_encoder_packet(
                target,
                policy,
                descriptor_width=descriptor_width,
                intrinsic_token_count=intrinsic_token_count,
                realized_token_count=realized_token_count,
            ),
            policy=policy,
        )

    return TaskBasisSourceFunctionProduct(
        name="complete_complex_audio_chirplet_frame_v1",
        metric=TaskMetricFunctional(
            name="complete_complex_audio_chirplet_frame_v1",
            measure=partial(audio_chirplet_task_metric_relation, chirplet),
        ),
        sample=sample,
        prepare=prepare,
        source_metrics=lambda: {
            "reachable_replica_count": len(population.dataset.replicas),
            "desired_replica_count": population.dataset.desired_replica_count,
            **population.dataset.client_metrics(),
        },
    )


__all__ = [
    "open_audio_chirplet_autoencoding_data_module",
]
