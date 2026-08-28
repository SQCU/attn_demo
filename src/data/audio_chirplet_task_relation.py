"""Audio chirplet measurements lowered to the shared task-table grammar."""

from __future__ import annotations

import torch

from .audio_chirplet_relation import measure_audio_chirplet_relation
from .audio_chirplet_rate_authority import PackedAudioChirpletRateExample
from .basis_rows import PackedBasisRows
from .audio_chirplet_types import AudioChirpletConfig
from .task_metric_relation import TaskMetricRelation, TaskMetricTable, sum_by
from .task_basis_types import PreparedTaskBasisAutoencoding


def _audio_codec_donor_rate_table(
    prepared: PreparedTaskBasisAutoencoding,
) -> TaskMetricTable:
    match prepared.source_reference:
        case PackedAudioChirpletRateExample() as example:
            target = example.complete_target
            evidence = example.donor_evidence
        case unsupported:
            raise TypeError(
                f"audio task relation has no codec donor evidence {unsupported!r}"
            )
    document_count = target.sample_ids.shape[0]
    coefficient_documents = target.complete_rows.document_ids
    zero_distortion = sum_by(
        evidence.zero_reconstruction_coefficient_distortion,
        coefficient_documents,
        document_count,
    )
    opus_distortion = sum_by(
        evidence.coefficient_distortion,
        coefficient_documents,
        document_count,
    )
    positive_reduction = sum_by(
        evidence.positive_distortion_reduction,
        coefficient_documents,
        document_count,
    )
    return TaskMetricTable(
        name="codec_donor_rate",
        axis_names=("source_identity",),
        axis_coordinates=target.sample_ids[:, None],
        metric_names=(
            "policy_coefficient_row_budget",
            "achieved_conditioning_coefficient_rows",
            "mandatory_coefficient_row_floor",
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
                example.policy_row_budgets,
                example.achieved_conditioning_rows,
                example.mandatory_row_floor,
                evidence.comparator_document_offsets.diff(),
                evidence.encoded_byte_counts,
                evidence.configured_bitrate_bits_per_second,
                evidence.actual_bitrate_bits_per_second,
                zero_distortion,
                opus_distortion,
                positive_reduction,
            ),
            dim=1,
        ).to(torch.float64),
    )


def _audio_epsilon_rate_observation_table(
    prepared: PreparedTaskBasisAutoencoding,
) -> TaskMetricTable:
    match prepared.source_reference:
        case PackedAudioChirpletRateExample() as example:
            pass
        case unsupported:
            raise TypeError(
                f"audio task relation has no epsilon-rate evidence {unsupported!r}"
            )
    observed_documents = torch.nonzero(example.rate_observed).flatten()
    return TaskMetricTable(
        name="epsilon_rate_observation",
        axis_names=("source_identity",),
        axis_coordinates=example.complete_target.sample_ids.index_select(
            0,
            observed_documents,
        )[:, None],
        metric_names=(
            "observed_log_critical_epsilon",
            "achieved_intrinsic_coefficient_rows",
        ),
        metric_columns=torch.stack(
            (
                example.sampled_log_epsilon.index_select(
                    0, observed_documents
                ),
                example.achieved_intrinsic_rows.index_select(
                    0, observed_documents
                ),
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
    target = prepared.target
    measured = measure_audio_chirplet_relation(
        target,
        conditioning_rows,
        conditioning_energy,
        reconstruction,
        prepared.encoder.complete_layout,
    )
    frame_sample_ids = target.sample_ids[measured.frame_document_ids]
    component_sample_ids = target.sample_ids[measured.component_document_ids]
    return TaskMetricRelation(
        basis_name="complete_complex_audio_chirplet_frame_v1",
        retained_population_tables=(
            "document",
            "codec_donor_rate",
            "epsilon_rate_observation",
            "coefficient_time",
            "coefficient_component_histogram",
            "coefficient_error_covariance",
        ),
        tables=(
            TaskMetricTable(
                name="document",
                axis_names=(
                    "source_identity",
                    "duration_index",
                    "artifact_id",
                    "media_start_sample",
                ),
                axis_coordinates=torch.stack(
                    (
                        target.sample_ids,
                        target.duration_indices,
                        target.artifact_ids,
                        target.media_start_samples,
                    ),
                    dim=1,
                ),
                metric_names=measured.document_metric_names,
                metric_columns=measured.document_metric_columns,
            ),
            _audio_codec_donor_rate_table(prepared),
            _audio_epsilon_rate_observation_table(prepared),
            TaskMetricTable(
                name="coefficient_time",
                axis_names=(
                    "source_identity",
                    "time_bin_24hz",
                ),
                axis_coordinates=torch.cat(
                    (frame_sample_ids[:, None], measured.frame_coordinates),
                    dim=1,
                ),
                metric_names=measured.frame_metric_names,
                metric_columns=measured.frame_metric_columns,
            ),
            TaskMetricTable(
                name="coefficient_component_histogram",
                axis_names=("source_identity", "channel", "complex_part"),
                axis_coordinates=torch.stack(
                    (
                        component_sample_ids,
                        measured.component_channels,
                        measured.component_complex_parts,
                    ),
                    dim=1,
                ),
                metric_names=("coefficient_histogram_kl",),
                metric_columns=measured.component_histogram_kl[:, None],
            ),
            TaskMetricTable(
                name="coefficient_error_covariance",
                axis_names=("source_identity",),
                axis_coordinates=target.sample_ids[:, None],
                metric_names=measured.coordinate_covariance_names,
                metric_columns=measured.coordinate_error_covariance,
            ),
            TaskMetricTable(
                name="coefficient_union",
                axis_names=(
                    "source_identity",
                    "causal_root_span_position",
                    "window_family",
                    "window_ordinal",
                    "signed_frequency",
                    "chirp_rate_index",
                ),
                axis_coordinates=torch.cat(
                    (
                        target.sample_ids[measured.union_document_ids, None],
                        measured.union_root_span_positions[:, None],
                        measured.union_addresses,
                    ),
                    dim=1,
                ),
                metric_names=(
                    "target_present",
                    "reconstruction_present",
                    "squared_error",
                ),
                metric_columns=torch.stack(
                    (
                        measured.union_target_present.to(torch.float32),
                        measured.union_reconstruction_present.to(torch.float32),
                        measured.union_squared_error,
                    ),
                    dim=1,
                ),
            ),
        ),
    )


__all__ = ["audio_chirplet_task_metric_relation"]
