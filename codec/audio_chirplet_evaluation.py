"""Audio-chirplet-owned secondary evaluation operations."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from codec.document_presentation import (
    SourceFormArtifactArrival,
    publish_source_form_audio_artifacts,
)
from codec.field_temporal_metric_relation import (
    packed_field_domains_match,
    selected_representative_packed_field_pairs,
)
from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.audio_chirplet_rate_authority import (
    AudioChirpletSourceEvidence,
)
from src.data.header import (
    PackedBasisRows,
    PackedAudioChirpletSynthesis,
    TaskMetricRelation,
    synthesize_audio_chirplets,
)
from src.data.audio_waveform_relation import (
    AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL,
    audio_mel_relation_config_from_mapping,
    measure_audio_waveform_synthesis_relation,
)
from src.data.task_basis_types import CoefficientRowSelectionPreparation


_AUDIO_PRESENTATION_FUNCTIONAL = (
    "sampled_waveform_amplitude_after_source_assigned_chirplet_canonical_dual"
)


def audio_chirplet_evaluation_context() -> Mapping[str, object]:
    """Publish the source-owned interpretation and presentation identities."""

    return {
        "secondary_interpretation": AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL,
        "presentation": _AUDIO_PRESENTATION_FUNCTIONAL,
    }


def _audio_source_forms_match(target, reconstruction) -> bool:
    samples = reconstruction.samples
    return (
        torch.equal(
            reconstruction.sample_rates,
            torch.full_like(reconstruction.sample_rates, target.sample_rate),
        )
        and packed_field_domains_match(
            target.samples,
            samples,
        )
    )


def interpret_audio_chirplet_output(
    evaluation_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> TaskBasisInterpretation:
    """Synthesize from decoded geometry and measure the named source dual."""

    reconstruction = synthesize_audio_chirplets(rows, geometry)
    match prepared.source_reference:
        case AudioChirpletSourceEvidence(source_clips=target):
            pass
        case unsupported:
            raise TypeError(
                f"audio interpretation has no source evidence {unsupported!r}"
            )
    relation = measure_audio_waveform_synthesis_relation(
        target,
        reconstruction,
        audio_mel_relation_config_from_mapping(
            evaluation_configuration["secondary_metrics"]["audio_synthesis"]
        ),
    )
    return TaskBasisInterpretation(
        relation=relation,
        target=target,
        reconstruction=(
            reconstruction
            if _audio_source_forms_match(target, reconstruction)
            else None
        ),
    )


def publish_audio_chirplet_evaluation_artifacts(
    device: torch.device,
    interpretation: TaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection_preparation: CoefficientRowSelectionPreparation,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
) -> SourceFormArtifactArrival | None:
    """Publish only selected waveform forms and their ``4 * difference``."""

    target = interpretation.target
    reconstruction = interpretation.reconstruction
    match target, reconstruction:
        case (None, _) | (_, None):
            return None
        case target, PackedAudioChirpletSynthesis() as reconstruction:
            pass
    selected, target_waveforms, reconstruction_waveforms = (
        selected_representative_packed_field_pairs(
            relation,
            target.samples,
            reconstruction.samples,
            representative_source_identities,
        )
    )
    return publish_source_form_audio_artifacts(
        device,
        selected,
        target_waveforms,
        reconstruction_waveforms,
        selection=selection_preparation,
        representative_source_identities=representative_source_identities,
        source_form_functional=AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL,
        presentation_functional=_AUDIO_PRESENTATION_FUNCTIONAL,
        target_sample_rate=target.sample_rate,
        reconstruction_sample_rate=int(reconstruction.sample_rates[0]),
        difference_video_frame_count=int(
            configuration["difference_video_frame_count"]
        ),
        difference_video_size=int(configuration["difference_video_size"]),
        difference_video_frame_rate=int(
            configuration["difference_video_frame_rate"]
        ),
        difference_magnification=4.0,
    )


__all__ = [
    "audio_chirplet_evaluation_context",
    "interpret_audio_chirplet_output",
    "publish_audio_chirplet_evaluation_artifacts",
]
