"""Train the tied field autoencoder with one-token variable-support VQ."""

from __future__ import annotations

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codec.token_autoencoder import TokenAutoencoderCodec
from tools.train_codex_iii import (
    CodecTrainingAdapter,
    main as shared_training_main,
)


class TiedVariableSupportTrainingAdapter(CodecTrainingAdapter):
    """Critical-batch training semantics for the tied sparse autoencoder."""

    scheme = "token_ae"
    field_scheme = "token_ae"
    requires_calibration = False
    amplitude_initialization = (
        "analytic_mean_measure_field_bound_uniform_slot_partition"
    )
    microbatch_kind = "measured_constant_full_rate_safe_batch"

    def initial_amplitudes(
        self,
        calibration: torch.Tensor,
        spec,
    ) -> torch.Tensor:
        levels = int(spec.codebook.entries) // int(spec.codebook.dim)
        if levels < 2 or levels % 2:
            raise ValueError(
                "analytic sparse-VQ initialization needs an even amplitude count"
            )
        packed = (
            int(spec.experiment.field_basis_heads)
            * int(spec.experiment.channels)
        )
        coefficient_radius = 0.5 * math.sqrt(packed)
        maximum = float(spec.codebook.maximum_amplitude)
        if not math.isclose(
            maximum,
            coefficient_radius,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "token-AE maximum_amplitude must equal the Cauchy field bound "
                "0.5*sqrt(field_basis_heads*channels)"
            )
        positive_count = levels // 2
        per_slot_radius = coefficient_radius / int(
            spec.codebook.max_components
        )
        positive = (
            torch.arange(
                1,
                positive_count + 1,
                device=calibration.device,
                dtype=torch.get_default_dtype(),
            )
            * (per_slot_radius / positive_count)
        )
        return torch.cat((-positive.flip(0), positive))

    def build_model(self, spec, amplitudes: torch.Tensor):
        return TokenAutoencoderCodec(spec, amplitudes)

    def calibrate_model(
        self,
        model,
        calibration: torch.Tensor,
        layout,
        spec,
    ) -> None:
        del model, calibration, layout, spec

    def validate_task_objective(self, experiment) -> None:
        auxiliary = {
            "centered_weight": experiment.centered_weight,
            "coarse_weight": experiment.coarse_weight,
            "chroma_weight": experiment.chroma_weight,
            "chroma_covariance_weight": (
                experiment.chroma_covariance_weight
            ),
            "gradient_weight": experiment.gradient_weight,
            "sparse_pursuit_weight": experiment.sparse_pursuit_weight,
            "commitment_weight": experiment.commitment_weight,
            "codebook_weight": experiment.codebook_weight,
        }
        active = {
            name: float(value)
            for name, value in auxiliary.items()
            if float(value) != 0.0
        }
        if active:
            raise ValueError(
                "the task-gradient token AE admits only reconstruction loss; "
                f"remove auxiliary objective weights {active}"
            )

    def active_components(self, encoding) -> torch.Tensor:
        if encoding.active_components is None:
            raise RuntimeError(
                "variable-support tokenization omitted its support count"
            )
        return encoding.active_components

    def intercode_protocol(self, experiment) -> dict:
        del experiment
        return {
            "kind": "none",
            "vector_path": "tied_basis_vector_directly_to_sparse_vq",
            "per_position_learned_conditioner": False,
            "radial_compander": False,
            "corpus_calibration": False,
            "router_input": "unmodified_greedy_residual",
            "router_score": (
                "negative_squared_distance_plus_learned_linear_policy"
            ),
            "router_gradient": (
                "task_loss_vjp_through_zero_forward_soft_row_expectation"
            ),
        }

    def architecture_protocol(self, spec) -> dict:
        return {
            "kind": "tied_learned_coordinate_basis_autoencoder",
            "analysis_synthesis_contract": (
                "shared_basis_analysis_and_exact_adjoint_synthesis"
            ),
            "spatial_rows": "reduced_qr_orthonormal",
            "channel_lift": "shared_row_orthogonal",
            "tokens": int(spec.codebook.tokens),
            "vector_width": int(spec.codebook.dim),
            "spatial_heads_per_token": int(
                spec.experiment.field_basis_heads
            ),
            "physical_coefficients_per_token": (
                int(spec.experiment.field_basis_heads)
                * int(spec.experiment.channels)
            ),
            "decoder_null_code_dimensions": (
                int(spec.codebook.dim)
                - int(spec.experiment.field_basis_heads)
                * int(spec.experiment.channels)
            ),
            "coordinate_feature_dimensions": int(
                spec.experiment.field_basis_model
            ),
            "maximum_spatial_rows": int(
                spec.codebook.tokens
                * spec.experiment.field_basis_heads
            ),
            "field_measure": "mean_square_discrete_measure",
            "analysis_scale": "1/sqrt(height*width)",
            "synthesis_scale": "sqrt(height*width)",
            "continuous_jacobian_product": (
                "U_transpose_U_with_resolution_scales_cancelled"
            ),
            "coefficient_state": "none",
            "corpus_calibration": False,
            "separately_initialized_decoder": False,
        }

    def field_protocol(self) -> dict:
        return {
            "coefficient_serialization": (
                "learned_query_rows_over_morton_ordered_rectangular_field"
            ),
            "decoder_coefficient_order": (
                "same_learned_query_prefix_shared_with_analysis"
            ),
            "code_order_semantics": "ordered_learned_basis_prefix",
        }


def main():
    return shared_training_main(TiedVariableSupportTrainingAdapter())


if __name__ == "__main__":
    raise SystemExit(main())
