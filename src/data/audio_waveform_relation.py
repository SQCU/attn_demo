"""Named waveform MSE after exact audio-chirplet synthesis."""

import torch

from .audio_chirplet_synthesis import PackedAudioChirpletSynthesis
from .audio_media import PackedAudioClips
from .sampled_fields import (
    SampledFieldDocumentErrorEnergy,
    sampled_field_document_error_energy,
    sampled_field_domains_equal,
)
from .task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
    packed_task_metric_coordinate_rows,
)


AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL = (
    "source_assigned_canonical_dual_audio_chirplet_synthesis_v2"
)
_AUDIO_SOURCE_FORM_MSE = (
    "error_after_source_assigned_chirplet_canonical_dual_mse_v2"
)


def _audio_waveform_mse_relation(
    target: PackedAudioClips,
    metric_columns: torch.Tensor,
) -> TaskMetricRelation:
    return TaskMetricRelation(
        basis_name=AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL,
        retained_population_tables=("secondary_document",),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=packed_task_metric_coordinate_rows(
                    target.sample_ids[:, None]
                ),
                metric_names=(_AUDIO_SOURCE_FORM_MSE,),
                metric_columns=metric_columns,
            ),
        ),
    )


def measure_audio_waveform_synthesis_relation(
    target: PackedAudioClips,
    reconstruction: PackedAudioChirpletSynthesis,
) -> tuple[TaskMetricRelation, PackedAudioChirpletSynthesis | None]:
    """Measure only named waveform MSE after exact canonical-dual synthesis."""

    target_samples = target.samples
    reconstructed_samples = reconstruction.samples
    compatible = sampled_field_domains_equal(
        target_samples.geometry,
        reconstructed_samples.geometry,
    ) and torch.equal(
        reconstruction.sample_rates,
        torch.full_like(reconstruction.sample_rates, target.sample_rate),
    )
    match compatible:
        case False:
            metric_columns = target_samples.values.new_full(
                (target.sample_ids.shape[0], 1),
                torch.nan,
                dtype=torch.float64,
            )
            retained_reconstruction = None
        case True:
            match sampled_field_document_error_energy(
                target_samples,
                reconstructed_samples,
            ):
                case SampledFieldDocumentErrorEnergy(
                    squared_error=squared_error,
                    scalar_counts=scalar_counts,
                ):
                    pass
            metric_columns = (
                squared_error
                / scalar_counts.to(torch.float64).clamp_min(1.0)
            )[:, None]
            retained_reconstruction = reconstruction
    return (
        _audio_waveform_mse_relation(target, metric_columns),
        retained_reconstruction,
    )


__all__ = [
    "AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL",
    "measure_audio_waveform_synthesis_relation",
]
