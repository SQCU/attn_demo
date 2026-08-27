"""One format authority for complete task-basis training and evaluation."""

TASK_BASIS_CHECKPOINT_FORMAT = (
    "sit_task_basis_training_v12_joint_exhaustive_covers"
)
TASK_BASIS_EVALUATION_FORMAT = (
    "sit_task_basis_evaluation_v16_task_metric_relations"
)
TASK_BASIS_EVALUATION_SERIES_FORMAT = (
    "sit_task_basis_evaluation_series_v16_bound_checkpoint_reports"
)
TASK_BASIS_TRAINING_TRAJECTORY_FORMAT = (
    "task_basis_training_trajectory_v16_generic_rate_coordinates"
)
TASK_BASIS_MATCHED_WALLCLOCK_RELATION_FORMAT = (
    "task_basis_matched_wallclock_relation_v2_separate_autoembedding"
)


__all__ = [
    "TASK_BASIS_CHECKPOINT_FORMAT",
    "TASK_BASIS_EVALUATION_FORMAT",
    "TASK_BASIS_EVALUATION_SERIES_FORMAT",
    "TASK_BASIS_MATCHED_WALLCLOCK_RELATION_FORMAT",
    "TASK_BASIS_TRAINING_TRAJECTORY_FORMAT",
]
