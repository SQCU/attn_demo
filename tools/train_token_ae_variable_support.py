"""Train the tied field autoencoder with one-token variable-support VQ."""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codec.codex_experiment import calibrated_amplitudes
from codec.token_autoencoder import TokenAutoencoderCodec
from tools.train_codex_iii import (
    CodecTrainingAdapter,
    main as shared_training_main,
    set_quantizer_amplitudes_,
)


class TiedVariableSupportTrainingAdapter(CodecTrainingAdapter):
    """Critical-batch training semantics for the tied sparse autoencoder."""

    scheme = "token_ae"
    field_scheme = "token_ae"
    amplitude_initialization = "tied_encoder_vector_quantiles"
    microbatch_kind = "measured_constant_full_rate_safe_batch"

    def initial_amplitudes(
        self,
        calibration: torch.Tensor,
        spec,
    ) -> torch.Tensor:
        return calibrated_amplitudes(
            calibration - 0.5,
            entries=int(spec.codebook.entries),
            dimension=int(spec.codebook.dim),
        )

    def build_model(self, spec, amplitudes: torch.Tensor):
        return TokenAutoencoderCodec(spec, amplitudes)

    @torch.no_grad()
    def calibrate_model(
        self,
        model,
        calibration: torch.Tensor,
        layout,
        spec,
    ) -> None:
        budget = int(spec.experiment.train_token_max)
        model.eval()
        model.analysis.basis.set_calibration_scales(
            calibration,
            layout,
            budget=budget,
        )
        batch = int(spec.experiment.calibration_batch)
        vectors = []
        for start in range(0, calibration.shape[0], batch):
            vectors.append(
                model.analysis.vectors(
                    calibration[start : start + batch],
                    layout,
                    budget=budget,
                )
            )
        amplitudes = calibrated_amplitudes(
            torch.cat(vectors),
            entries=int(spec.codebook.entries),
            dimension=int(spec.codebook.dim),
        )
        set_quantizer_amplitudes_(model, amplitudes)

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
            "coordinate_feature_dimensions": int(
                spec.experiment.field_basis_model
            ),
            "maximum_spatial_rows": int(
                spec.codebook.tokens
                * spec.experiment.field_basis_heads
            ),
            "coefficient_scale_update": str(
                getattr(
                    spec.experiment,
                    "field_coefficient_scale_update",
                    "ema",
                )
            ),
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
