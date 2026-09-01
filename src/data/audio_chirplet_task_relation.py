"""Audio chirplet measurements lowered to the shared task-table grammar."""

from __future__ import annotations

import torch

from .audio_chirplet_rate_authority import (
    AudioChirpletSourceEvidence,
    PackedAudioChirpletDonorMetricReceipt,
)
from .audio_chirplet_relation import measure_audio_chirplet_relation
from .header import (
    PackedBasisRows,
    PreparedTaskBasisAutoencoding,
    TaskBasisCoefficientMetricSummary,
    TaskMetricRelation,
    TaskMetricTable,
    recovered_audio_chirplet_functional,
)


def _audio_codec_donor_rate_table(
    prepared: PreparedTaskBasisAutoencoding,
    source_evidence: AudioChirpletSourceEvidence,
    evidence: PackedAudioChirpletDonorMetricReceipt,
) -> TaskMetricTable:
    """Retain only source-owned Opus evidence, without selection receipts."""

    bitrate_count, document_count = evidence.coefficient_distortion.shape
    rate_evidence = evidence.rate_evidence
    source_identities = source_evidence.source_clips.sample_ids[None].expand(
        bitrate_count,
        document_count,
    )
    comparator_counts = evidence.comparator_coefficient_counts[None].expand(
        bitrate_count,
        document_count,
    )
    zero_distortion = prepared.target.complete.coefficient_energy[None].expand(
        bitrate_count,
        document_count,
    )
    return TaskMetricTable(
        name="codec_donor_rate",
        axis_names=(
            "source_identity",
            "opus_configured_bits_per_second",
        ),
        axis_coordinates=torch.stack(
            (
                source_identities,
                rate_evidence.configured_bitrate_bits_per_second,
            ),
            dim=2,
        ).reshape(-1, 2),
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
                comparator_counts.to(torch.float64),
                rate_evidence.encoded_byte_counts.to(torch.float64),
                rate_evidence.configured_bitrate_bits_per_second.to(
                    torch.float64
                ),
                rate_evidence.actual_bitrate_bits_per_second.to(torch.float64),
                zero_distortion.to(torch.float64),
                evidence.coefficient_distortion.to(torch.float64),
                evidence.positive_distortion_reduction.to(torch.float64),
            ),
            dim=2,
        ).reshape(-1, 7),
    )


def audio_chirplet_task_metric_relation(
    prepared: PreparedTaskBasisAutoencoding,
    conditioning_energy: torch.Tensor,
    summary: TaskBasisCoefficientMetricSummary,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    """Measure the exact source-assigned chirplet task representation."""

    match prepared.source_reference:
        case AudioChirpletSourceEvidence() as source_evidence:
            measured = measure_audio_chirplet_relation(
                source_evidence.source_clips,
                recovered_audio_chirplet_functional(
                    prepared.target.geometry,
                ),
                prepared.target,
                conditioning_energy,
                summary,
                reconstruction,
                prepared.encoder.complete_layout,
            )
        case unsupported:
            raise TypeError(
                f"audio task relation has no codec donor evidence {unsupported!r}"
            )
    match source_evidence.donor_receipts:
        case ():
            return measured
        case (donor_receipt,):
            return measured._replace(
                tables=(
                    *measured.tables,
                    _audio_codec_donor_rate_table(
                        prepared,
                        source_evidence,
                        donor_receipt,
                    ),
                ),
            )
        case unsupported:
            raise TypeError(
                "audio source evidence contains multiple codec donor "
                f"receipts {unsupported!r}"
            )


__all__ = ["audio_chirplet_task_metric_relation"]
