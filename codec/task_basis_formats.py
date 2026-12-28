"""One format authority for complete task-basis training and evaluation."""

from typing import NamedTuple


class DifferenceColor(NamedTuple):
    """Exact shared signed-RGB difference presentation."""

    gain: float
    lane_reduction: str
    signed_rgb: tuple[str, str, str]
    clamp: tuple[float, float]
    denominator_law: str


IMAGE_DIFFERENCE_COLOR = DifferenceColor(
    gain=4.0,
    lane_reduction="mean",
    signed_rgb=("positive", "absolute", "negative"),
    clamp=(0.0, 1.0),
    denominator_law="unit",
)
TEMPORAL_DIFFERENCE_COLOR = IMAGE_DIFFERENCE_COLOR._replace(
    denominator_law="target_linf_clamped_float32_tiny",
)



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
    "sit_task_basis_evaluation_v26_pdf_budget_"
    "model_reconstruction_mse_histogram_kl"
)
TASK_BASIS_EVALUATION_SERIES_FORMAT = (
    "sit_task_basis_evaluation_series_v26_pdf_budget_"
    "model_reconstruction_mse_histogram_kl"
)
TASK_BASIS_TRAINING_TRAJECTORY_FORMAT = (
    "task_basis_training_trajectory_v30_pdf_budget_"
    "documents_loss_mse_histogram_kl"
)
TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT = (
    "source_selected_presentation_artifacts_v6_literal_source_case_pdf_budget"
)
TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT = (
    "task_basis_training_telemetry_record_v5_documents_loss_derivative"
)
TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT = (
    "task_basis_training_telemetry_relation_v5_documents_loss_derivative"
)
__all__ = [
    "DifferenceColor",
    "IMAGE_DIFFERENCE_COLOR",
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
    "TEMPORAL_DIFFERENCE_COLOR",
]
