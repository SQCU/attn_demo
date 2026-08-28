"""One format authority for complete task-basis training and evaluation."""

TASK_BASIS_CHECKPOINT_FORMAT = (
    "sit_task_basis_training_v17_canonical_selected_rows_population_rms"
)
TASK_BASIS_EVALUATION_FORMAT = (
    "sit_task_basis_evaluation_v20_canonical_selected_rows_population_rms"
)
TASK_BASIS_EVALUATION_SERIES_FORMAT = (
    "sit_task_basis_evaluation_series_v20_canonical_selected_rows_population_rms"
)
TASK_BASIS_TRAINING_TRAJECTORY_FORMAT = (
    "task_basis_training_trajectory_v23_canonical_selected_rows_population_rms"
)
TASK_BASIS_MATCHED_WALLCLOCK_RELATION_FORMAT = (
    "task_basis_matched_wallclock_relation_v9_population_rms"
)
TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT = (
    "attn-demo.production-autoembedding-series/"
    "v6-population-rms-source-synthesis"
)


__all__ = [
    "TASK_BASIS_CHECKPOINT_FORMAT",
    "TASK_BASIS_EVALUATION_FORMAT",
    "TASK_BASIS_EVALUATION_SERIES_FORMAT",
    "TASK_BASIS_MATCHED_WALLCLOCK_RELATION_FORMAT",
    "TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT",
    "TASK_BASIS_TRAINING_TRAJECTORY_FORMAT",
]
