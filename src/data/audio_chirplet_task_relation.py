"""Audio chirplet measurements lowered to the shared task-table grammar."""

from __future__ import annotations

import torch

from .audio_chirplet_rate_authority import AudioChirpletSourceEvidence
from .audio_chirplet_relation import measure_audio_chirplet_relation
from .audio_chirplet_types import AudioChirpletConfig
from .header import PackedBasisRows, TaskMetricRelation, TaskMetricTable
from .task_basis_types import PreparedTaskBasisAutoencoding


def _audio_codec_donor_rate_table(
    prepared: PreparedTaskBasisAutoencoding,
    source_evidence: AudioChirpletSourceEvidence,
) -> TaskMetricTable:
    """Retain only source-owned Opus evidence, without selection receipts."""

    evidence = source_evidence.donor_evidence
    return TaskMetricTable(
        name="codec_donor_rate",
        axis_names=("source_identity",),
        axis_coordinates=source_evidence.analysis.sample_ids[:, None],
        metric_names=(
            "donor_comparator_coefficient_rows",
            "opus_encoded_bytes",
            "opus_configured_bits_per_second",
            "opus_actual_bits_per_second",
            "zero_reconstruction_coefficient_distortion",
            "opus_coefficient_distortion",
            "opus_positive_coefficient_distortion_reduction",
        ),
        metric_columns=torch.stack(
            (
                evidence.comparator_coefficient_counts,
                evidence.encoded_byte_counts,
                evidence.configured_bitrate_bits_per_second,
                evidence.actual_bitrate_bits_per_second,
                prepared.target.complete.coefficient_energy,
                evidence.coefficient_distortion,
                evidence.positive_distortion_reduction,
            ),
            dim=1,
        ).to(torch.float64),
    )


def audio_chirplet_task_metric_relation(
    basis: AudioChirpletConfig,
    prepared: PreparedTaskBasisAutoencoding,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    """Measure the exact source-assigned chirplet task representation."""

    match prepared.source_reference:
        case AudioChirpletSourceEvidence() as source_evidence:
            measured = measure_audio_chirplet_relation(
                source_evidence.analysis,
                prepared.target,
                conditioning_rows,
                conditioning_energy,
                reconstruction,
                prepared.encoder.complete_layout,
            )
            donor_table = _audio_codec_donor_rate_table(
                prepared,
                source_evidence,
            )
        case unsupported:
            raise TypeError(
                f"audio task relation has no codec donor evidence {unsupported!r}"
            )
    return TaskMetricRelation(
        basis_name=measured.basis_name,
        retained_population_tables=measured.retained_population_tables,
        tables=(*measured.tables, donor_table),
    )


__all__ = ["audio_chirplet_task_metric_relation"]
