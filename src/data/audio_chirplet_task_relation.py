"""Audio chirplet measurements lowered to the shared task-table grammar."""

from __future__ import annotations

import torch

from .audio_chirplet_analysis import audio_chirplet_values_at_coordinates
from .audio_chirplet_relation import (
    audio_chirplet_coefficient_union,
    measure_audio_chirplet_relation,
)
from .basis_rows import PackedBasisRows
from .audio_chirplet_types import AudioChirpletConfig
from .task_metric_relation import TaskMetricRelation, TaskMetricTable
from .task_basis_types import PreparedTaskBasisAutoencoding


def audio_chirplet_task_metric_relation(
    basis: AudioChirpletConfig,
    prepared: PreparedTaskBasisAutoencoding,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    union = audio_chirplet_coefficient_union(target, reconstruction)
    measured = measure_audio_chirplet_relation(
        target,
        reconstruction,
        audio_chirplet_values_at_coordinates(
            prepared.source_reference,
            basis,
            union.addresses,
            union.document_ids,
        ),
    )
    frame_sample_ids = target.sample_ids[measured.frame_document_ids]
    component_sample_ids = target.sample_ids[measured.component_document_ids]
    return TaskMetricRelation(
        basis_name="complete_complex_audio_chirplet_frame_v1",
        retained_population_tables=(
            "document",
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
                    "scale_index",
                    "time_ordinal",
                    "signed_frequency_index",
                    "chirp_rate_index",
                ),
                axis_coordinates=torch.cat(
                    (
                        target.sample_ids[measured.union_document_ids, None],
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
