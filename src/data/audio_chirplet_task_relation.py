"""Audio chirplet measurements lowered to the shared task-table grammar."""

from __future__ import annotations

import torch

from .audio_chirplet_autoencoding import PlannedAudioChirpletSource
from .audio_chirplet_rate_authority import (
    PackedAudioChirpletDonorMetricReceipt,
)
from .header import (
    AudioChirpletTimeMetricSummary,
    PreparedTaskBasisAutoencoding,
    TaskBasisCoefficientMetricSummary,
    TaskMetricRelation,
    TaskMetricTable,
    measure_audio_chirplet_relation,
    recovered_audio_chirplet_functional,
)


def _audio_codec_donor_rate_table(
    planned: PlannedAudioChirpletSource,
    evidence: PackedAudioChirpletDonorMetricReceipt,
) -> TaskMetricTable:
    """Retain only source-owned Opus evidence, without selection receipts."""

    distortion = (
        evidence.operating_point_to_terminal_reference_coefficient_distortion
    )
    bitrate_count, document_count = distortion.shape
    rate_evidence = evidence.rate_evidence
    source_identities = planned.selection.source_schedule.sample_ids[
        None
    ].to(device=distortion.device).expand(
        bitrate_count,
        document_count,
    )
    comparator_counts = (
        evidence.terminal_reference_comparator_coefficient_counts[None].expand(
            bitrate_count,
            document_count,
        )
    )
    zero_distortion = (
        evidence.terminal_reference_zero_reconstruction_coefficient_distortion[
            None
        ].expand(
            bitrate_count,
            document_count,
        )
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
            "terminal_reference_comparator_coefficient_rows",
            "opus_encoded_bytes",
            "opus_configured_bits_per_second",
            "opus_actual_bits_per_second",
            (
                "terminal_reference_zero_reconstruction_"
                "coefficient_distortion"
            ),
            "opus_to_terminal_reference_coefficient_distortion",
            (
                "opus_to_terminal_reference_positive_coefficient_"
                "distortion_reduction"
            ),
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
                distortion.to(torch.float64),
                evidence.positive_terminal_reference_distortion_reduction.to(
                    torch.float64
                ),
            ),
            dim=2,
        ).reshape(-1, 7),
    )


def audio_chirplet_task_metric_relation(
    prepared: PreparedTaskBasisAutoencoding,
    conditioning_energy: torch.Tensor,
    summary: TaskBasisCoefficientMetricSummary,
    time_summary: AudioChirpletTimeMetricSummary,
) -> TaskMetricRelation:
    """Measure the exact source-assigned chirplet task representation."""

    match prepared.source_authority.source_plan:
        case PlannedAudioChirpletSource() as planned:
            measured = measure_audio_chirplet_relation(
                planned.selection,
                recovered_audio_chirplet_functional(
                    prepared.target.geometry,
                ),
                conditioning_energy,
                summary,
                time_summary,
            )
        case unsupported:
            raise TypeError(
                f"audio task relation has no planned source {unsupported!r}"
            )
    match prepared.prior_evidence:
        case ():
            return measured
        case PackedAudioChirpletDonorMetricReceipt() as donor_receipt:
            return measured._replace(
                tables=(
                    *measured.tables,
                    _audio_codec_donor_rate_table(
                        planned,
                        donor_receipt,
                    ),
                ),
            )
        case unsupported:
            raise TypeError(
                "audio selection has unsupported external prior evidence "
                f"{unsupported!r}"
            )


__all__ = ["audio_chirplet_task_metric_relation"]
