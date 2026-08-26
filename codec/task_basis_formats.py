"""One format authority for complete task-basis training and evaluation."""

TASK_BASIS_CHECKPOINT_FORMAT = (
    "sit_task_basis_training_v7_traversed_realized_graph_autoembedding"
)
TASK_BASIS_EVALUATION_FORMAT = (
    "sit_task_basis_evaluation_v10_mel_time_relation"
)
TASK_BASIS_EVALUATION_SERIES_FORMAT = (
    "sit_task_basis_evaluation_series_v10_mel_time_relation"
)
TASK_BASIS_TRAINING_TRAJECTORY_FORMAT = (
    "task_basis_training_trajectory_v10_mel_time_relation"
)


__all__ = [
    "TASK_BASIS_CHECKPOINT_FORMAT",
    "TASK_BASIS_EVALUATION_FORMAT",
    "TASK_BASIS_EVALUATION_SERIES_FORMAT",
    "TASK_BASIS_TRAINING_TRAJECTORY_FORMAT",
]
