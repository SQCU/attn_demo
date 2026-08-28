"""One format authority for complete task-basis training and evaluation."""

TASK_BASIS_CHECKPOINT_FORMAT = (
    "sit_task_basis_training_v16_uniform_source_microbatches"
)
TASK_BASIS_EVALUATION_FORMAT = (
    "sit_task_basis_evaluation_v19_exact_nested_row_metrics"
)
TASK_BASIS_EVALUATION_SERIES_FORMAT = (
    "sit_task_basis_evaluation_series_v19_exact_nested_row_metrics"
)
TASK_BASIS_TRAINING_TRAJECTORY_FORMAT = (
    "task_basis_training_trajectory_v22_exact_nested_row_metrics"
)
TASK_BASIS_MATCHED_WALLCLOCK_RELATION_FORMAT = (
    "task_basis_matched_wallclock_relation_v8_exact_nested_row_metrics"
)
TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT = (
    "attn-demo.production-autoembedding-series/"
    "v5-exact-nested-row-metrics-source-synthesis"
)


__all__ = [
    "TASK_BASIS_CHECKPOINT_FORMAT",
    "TASK_BASIS_EVALUATION_FORMAT",
    "TASK_BASIS_EVALUATION_SERIES_FORMAT",
    "TASK_BASIS_MATCHED_WALLCLOCK_RELATION_FORMAT",
    "TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT",
    "TASK_BASIS_TRAINING_TRAJECTORY_FORMAT",
]
