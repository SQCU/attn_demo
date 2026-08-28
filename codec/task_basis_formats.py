"""One format authority for complete task-basis training and evaluation."""

TASK_BASIS_CHECKPOINT_FORMAT = (
    "sit_task_basis_training_v18_header_once_exact_continuation_population_rms"
)
TASK_BASIS_EVALUATION_FORMAT = (
    "sit_task_basis_evaluation_v21_header_once_exact_continuation_population_rms"
)
TASK_BASIS_EVALUATION_SERIES_FORMAT = (
    "sit_task_basis_evaluation_series_v21_header_once_exact_continuation_population_rms"
)
TASK_BASIS_TRAINING_TRAJECTORY_FORMAT = (
    "task_basis_training_trajectory_v24_header_once_exact_continuation_population_rms"
)
TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT = (
    "task_basis_training_telemetry_record_v1_header_once_exact_continuation_population_rms"
)
TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT = (
    "task_basis_training_telemetry_relation_v1_header_once_exact_continuation_population_rms"
)
TASK_BASIS_MATCHED_WALLCLOCK_RELATION_FORMAT = (
    "task_basis_matched_wallclock_relation_v9_population_rms"
)
TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT = (
    "attn-demo.production-autoembedding-series/"
    "v7-graph-stage-projection-population-rms-source-synthesis"
)


__all__ = [
    "TASK_BASIS_CHECKPOINT_FORMAT",
    "TASK_BASIS_EVALUATION_FORMAT",
    "TASK_BASIS_EVALUATION_SERIES_FORMAT",
    "TASK_BASIS_MATCHED_WALLCLOCK_RELATION_FORMAT",
    "TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT",
    "TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT",
    "TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT",
    "TASK_BASIS_TRAINING_TRAJECTORY_FORMAT",
]
