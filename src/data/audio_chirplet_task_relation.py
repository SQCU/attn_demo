"""Audio chirplet measurement lowered to the shared task-table grammar."""

import torch

from .audio_chirplet_relation import measure_audio_chirplet_relation
from .audio_chirplet_types import PackedAudioChirpletDocuments
from .task_metric_relation import TaskMetricRelation, TaskMetricTable


def audio_chirplet_task_metric_relation(
    target: PackedAudioChirpletDocuments,
    reconstruction: PackedAudioChirpletDocuments,
) -> TaskMetricRelation:
    measured = measure_audio_chirplet_relation(target, reconstruction)
    return TaskMetricRelation(
        basis_name="adaptive_complex_block_chirplet_v1",
        tables=(
            TaskMetricTable(
                name="document",
                axis_names=(
                    "sample_id",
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
                name="time_block",
                axis_names=(
                    "sample_id",
                    "block_ordinal",
                    "chirp_rate_index",
                ),
                axis_coordinates=torch.stack(
                    (
                        target.sample_ids[measured.block_document_ids],
                        measured.block_ordinals,
                        measured.block_chirp_rate_indices,
                    ),
                    dim=1,
                ),
                metric_names=measured.block_metric_names,
                metric_columns=measured.block_metric_columns,
            ),
            TaskMetricTable(
                name="support_union",
                axis_names=(
                    "sample_id",
                    "block_ordinal",
                    "frequency_index",
                ),
                axis_coordinates=torch.stack(
                    (
                        target.sample_ids[measured.union_document_ids],
                        measured.union_block_ordinals,
                        measured.union_frequency_indices,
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
