"""One format authority for complete task-basis training and evaluation."""

TASK_BASIS_CHECKPOINT_FORMAT = (
    "sit_task_basis_training_v22_named_complete_row_pdf_budget_"
    "fp32_master_wallclock_population_rms_packed_ragged_320_640"
)
TASK_BASIS_MODEL_STATE_SCOPE = "complete_task_basis_autoencoder"
TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT = (
    "sit_task_basis_production_autoembedding_v1_fp32_master_population_rms"
)
TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE = (
    "production_coarsest_refined_coefficient_affine_pair"
)
TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT = (
    "sit_task_basis_production_autoembedding_telemetry_v1"
)
TASK_BASIS_EVALUATION_FORMAT = (
    "sit_task_basis_evaluation_v25_document_row_budget_distribution_"
    "model_reconstruction_mse_histogram_kl"
)
TASK_BASIS_EVALUATION_SERIES_FORMAT = (
    "sit_task_basis_evaluation_series_v25_document_row_budget_distribution_"
    "model_reconstruction_mse_histogram_kl"
)
TASK_BASIS_TRAINING_TRAJECTORY_FORMAT = (
    "task_basis_training_trajectory_v29_document_row_budget_distribution_"
    "documents_loss_mse_histogram_kl"
)
TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT = (
    "source_selected_presentation_artifacts_v4_literal_source_case_"
    "document_row_budget_distribution"
)
TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT = (
    "task_basis_training_telemetry_record_v5_documents_loss_derivative"
)
TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT = (
    "task_basis_training_telemetry_relation_v5_documents_loss_derivative"
)
__all__ = [
    "TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT",
    "TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE",
    "TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT",
    "TASK_BASIS_CHECKPOINT_FORMAT",
    "TASK_BASIS_EVALUATION_FORMAT",
    "TASK_BASIS_EVALUATION_SERIES_FORMAT",
    "TASK_BASIS_MODEL_STATE_SCOPE",
    "TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT",
    "TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT",
    "TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT",
    "TASK_BASIS_TRAINING_TRAJECTORY_FORMAT",
]
