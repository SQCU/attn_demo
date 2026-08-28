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
    "task_basis_training_trajectory_v17_policy_response_receipts"
)
TASK_BASIS_MATCHED_WALLCLOCK_RELATION_FORMAT = (
    "task_basis_matched_wallclock_relation_v3_common_time_trajectory"
)
TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT = (
    "attn-demo.production-autoembedding-series/v1"
)


__all__ = [
    "TASK_BASIS_CHECKPOINT_FORMAT",
    "TASK_BASIS_EVALUATION_FORMAT",
    "TASK_BASIS_EVALUATION_SERIES_FORMAT",
    "TASK_BASIS_MATCHED_WALLCLOCK_RELATION_FORMAT",
    "TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT",
    "TASK_BASIS_TRAINING_TRAJECTORY_FORMAT",
]
