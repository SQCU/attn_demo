"""Literal schema for the one production coefficient-autoembedding relation."""

PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS = (
    "selected_autoembedding_coefficient_rows",
    "selected_autoembedding_coefficient_scalars",
    "selected_autoembedding_target_coefficient_rms",
    "selected_autoembedding_output_coefficient_rms",
    "selected_autoembedding_coefficient_mse",
    "selected_autoembedding_normalized_coefficient_mse",
)
PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS = (
    "selected_autoembedding_coefficient_rows",
    "selected_autoembedding_coefficient_scalars",
    "selected_autoembedding_density_out_of_bound_scalars",
    "selected_autoembedding_nonfinite_scalars",
    "selected_autoembedding_normalized_coefficient_mse",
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
    "PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM",
    "PRODUCTION_AUTOEMBEDDING_DENSITY_NAME",
    "PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS",
    "PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES",
    "PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS",
]
