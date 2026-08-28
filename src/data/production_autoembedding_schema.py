"""Literal schema for the one production coefficient-autoembedding relation."""

from .coefficient_population_preconditioning import (
    COEFFICIENT_POPULATION_PRECONDITIONING_LAW,
)

PRODUCTION_AUTOEMBEDDING_BASIS_NAME = (
    "production_coefficient_autoembedding_v5_graph_stage_projection_"
    "population_root_mean_square"
)
PRODUCTION_AUTOEMBEDDING_NORMALIZATION_LAW = (
    COEFFICIENT_POPULATION_PRECONDITIONING_LAW
)
PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS = (
    "selected_autoembedding_coefficient_rows",
    "selected_autoembedding_coefficient_scalars",
    "selected_autoembedding_target_coefficient_rms_after_c_out",
    "selected_autoembedding_output_coefficient_rms_after_c_out",
    "selected_autoembedding_raw_coefficient_mse_after_c_out",
    "selected_autoembedding_target_normalized_coefficient_squared_sum_before_c_out",
    "selected_autoembedding_output_normalized_coefficient_squared_sum_before_c_out",
    "selected_autoembedding_normalized_coefficient_squared_error_sum_before_c_out",
    "selected_autoembedding_target_normalized_coefficient_rms_before_c_out",
    "selected_autoembedding_output_normalized_coefficient_rms_before_c_out",
    "selected_autoembedding_normalized_coefficient_mse_before_c_out",
    "selected_autoembedding_normalized_coefficient_error_to_target_energy_ratio_before_c_out",
)
PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS = (
    "selected_autoembedding_coefficient_rows",
    "selected_autoembedding_coefficient_scalars",
    "selected_autoembedding_density_out_of_bound_scalars",
    "selected_autoembedding_nonfinite_scalars",
    "selected_autoembedding_raw_coefficient_mse_after_c_out",
    "selected_autoembedding_target_normalized_coefficient_squared_sum_before_c_out",
    "selected_autoembedding_output_normalized_coefficient_squared_sum_before_c_out",
    "selected_autoembedding_normalized_coefficient_squared_error_sum_before_c_out",
    "selected_autoembedding_target_normalized_coefficient_rms_before_c_out",
    "selected_autoembedding_output_normalized_coefficient_rms_before_c_out",
    "selected_autoembedding_normalized_coefficient_mse_before_c_out",
    "selected_autoembedding_normalized_coefficient_error_to_target_energy_ratio_before_c_out",
)
PRODUCTION_AUTOEMBEDDING_POPULATION_METRICS = (
    "selected_autoembedding_coefficient_rows",
    "selected_autoembedding_coefficient_scalars",
    "population_root_mean_square",
    "selected_autoembedding_density_out_of_bound_scalars",
    "selected_autoembedding_nonfinite_scalars",
    "selected_autoembedding_raw_coefficient_mse_after_c_out",
    "selected_autoembedding_target_normalized_coefficient_squared_sum_before_c_out",
    "selected_autoembedding_output_normalized_coefficient_squared_sum_before_c_out",
    "selected_autoembedding_normalized_coefficient_squared_error_sum_before_c_out",
    "selected_autoembedding_target_normalized_coefficient_rms_before_c_out",
    "selected_autoembedding_output_normalized_coefficient_rms_before_c_out",
    "selected_autoembedding_normalized_coefficient_mse_before_c_out",
    "selected_autoembedding_normalized_coefficient_error_to_target_energy_ratio_before_c_out",
)
PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES = (
    "coarsest",
    "refined",
)
PRODUCTION_AUTOEMBEDDING_DENSITY_NAME = (
    "normalized_coefficient_transport_density_v1"
)
PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT = 64
PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM = -8.0
PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM = 8.0


__all__ = [
    "PRODUCTION_AUTOEMBEDDING_BASIS_NAME",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_NAME",
    "PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS",
    "PRODUCTION_AUTOEMBEDDING_NORMALIZATION_LAW",
    "PRODUCTION_AUTOEMBEDDING_POPULATION_METRICS",
    "PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES",
    "PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS",
]
