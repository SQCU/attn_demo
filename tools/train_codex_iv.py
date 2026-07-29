"""Train Codex IV through the shared variable-rate progressive codec loop."""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codec.codex_experiment import (
    CodecIVCodec,
    calibrated_amplitudes,
)
from tools.train_codex_iii import (
    CodecTrainingAdapter,
    main as shared_training_main,
    set_quantizer_amplitudes_,
)


class CodexIVTrainingAdapter(CodecTrainingAdapter):
    """Codex-IV construction, calibration, and telemetry semantics."""

    scheme = "codex_iv"
    field_scheme = "codex_iv"
    amplitude_initialization = (
        "conditioned_reversible_vector_quantiles_after_rms_initialization"
    )

    def build_model(self, spec, amplitudes: torch.Tensor):
        return CodecIVCodec(spec, amplitudes)

    @torch.no_grad()
    def calibrate_model(
        self,
        model,
        calibration: torch.Tensor,
        ordinals: torch.Tensor,
        spec,
    ) -> None:
        batch = int(spec.experiment.calibration_batch)
        budget = int(spec.experiment.train_token_max)
        raw_vectors = []
        model.eval()
        for start in range(0, calibration.shape[0], batch):
            coefficients = calibration[start : start + batch]
            raw_vectors.append(model.analysis(coefficients, budget))
        raw_vectors = torch.cat(raw_vectors)
        model.quantizer.conditioner.set_axis_scales_(raw_vectors)

        conditioned_vectors = []
        for start in range(0, raw_vectors.shape[0], batch):
            conditioned_vectors.append(
                model.quantizer.continuous_encode(
                    raw_vectors[start : start + batch]
                )
            )
        amplitudes = calibrated_amplitudes(
            torch.cat(conditioned_vectors),
            entries=int(spec.codebook.entries),
            dimension=int(spec.codebook.dim),
        )
        set_quantizer_amplitudes_(model, amplitudes)

    def intercode_protocol(self, experiment) -> dict:
        return {
            "kind": "paired_bounded_radial_log_sqrt",
            "analytic_inverse": True,
            "zero_exact": True,
            "token_only_decode_side_information": False,
            "axis_units": "calibrated_learned_per_token_per_axis_rms",
            "packed_row_readout": "learned_parallel_private_slices",
            "radius_knee_initial": float(
                experiment.intercode_radius_knee
            ),
            "companding_scale_initial": float(
                experiment.intercode_companding_scale
            ),
            "output_radius": float(experiment.intercode_output_radius),
            "maximum_decoded_radius": float(
                experiment.intercode_maximum_decoded_radius
            ),
            "tokenizer_temperature": float(
                experiment.tokenizer_temperature
            ),
            "tokenizer_router_strength": float(
                experiment.tokenizer_router_strength
            ),
        }

    def architecture_protocol(self, spec) -> dict:
        kernel = str(spec.reversible.kernel)
        if kernel == "identity_v0":
            return {
                "kind": "exact_identity_backbone_ablation",
                "version": 0,
                "kernel": kernel,
                "reversible": {
                    "blocks": 0,
                    "analysis": "identity",
                    "synthesis": "same_identity_inverse",
                },
                "ablated": {
                    "routed_sparse_attention": True,
                    "sparse_expert_ffn": True,
                    "additive_coupling": True,
                },
            }
        if kernel == "streamed_householder_v2":
            householder = spec.reversible.householder
            return {
                "kind": "identity_initialized_streamed_householder",
                "version": 2,
                "kernel": kernel,
                "reversible": {
                    "blocks": 0,
                    "analysis": "ordered_product_of_learned_reflectors",
                    "synthesis": "reverse_order_same_parameter_reflectors",
                    "orthogonal_for_every_parameter_value": True,
                    "condition_number": 1.0,
                    "reflectors": int(householder.reflectors),
                    "identity_initialization": (
                        "adjacent_equal_independently_learnable_pairs"
                    ),
                    "initialization_seed": int(
                        householder.initialization_seed
                    ),
                    "accumulation_dtype": str(
                        householder.accumulation_dtype
                    ),
                },
                "streaming": {
                    "dense_matrix_materialized": False,
                    "compact_wy_panels": True,
                    "value_rows": int(householder.value_rows),
                    "coordinates": int(householder.coordinates),
                    "reflector_panel": int(
                        householder.reflector_panel
                    ),
                },
                "ablated": {
                    "routed_sparse_attention": True,
                    "sparse_expert_ffn": True,
                    "additive_coupling": True,
                },
            }
        if kernel != "routed_sparse_v1":
            raise ValueError(
                f"unknown Codec IV architecture kernel {kernel!r}"
            )
        return {
            "kind": "exact_reversible_sparse_coupling",
            "version": 6,
            "kernel": kernel,
            "normalization": {
                "kind": (
                    "rms_prenorm_sparse_branches_with_bounded_source_relative_"
                    "coupling_update"
                ),
                "eps": float(spec.norm.eps),
                "residual_topology": (
                    "unnormalized_identity_stream_preconditioned_branches"
                ),
                "coupling_update_reduction": (
                    "per_sample_causal_prefix_sequence_and_feature"
                ),
                "coupling_update_denominator": (
                    "max_causal_prefix_rms_current_position_rms_"
                    "and_source_prefix_rms"
                ),
                "source_scale": (
                    "zero_preserving_power_over_regularized_rms"
                ),
            },
            "reversible": {
                "blocks": int(spec.reversible.blocks),
                "projection_bias": bool(
                    spec.reversible.projection_bias
                ),
                "input_initialization_std": float(
                    spec.reversible.input_initialization_std
                ),
                "output_initialization_std": float(
                    spec.reversible.output_initialization_std
                ),
                "gate_initialization": float(
                    spec.reversible.gate_initialization
                ),
                "maximum_update_fraction": float(
                    spec.reversible.maximum_update_fraction
                ),
                "gate_parameterization": (
                    "bounded_tanh_scalar_per_update"
                ),
            },
            "sparse_attention": {
                "block_size": int(spec.sparse_attention.block_size),
                "routes": int(spec.sparse_attention.routes),
                "selected_routes": int(
                    spec.sparse_attention.selected_routes
                ),
                "source_capacity": int(
                    spec.sparse_attention.source_capacity
                ),
                "causal": bool(spec.sparse_attention.causal),
                "router_temperature": float(
                    spec.sparse_attention.router_temperature
                ),
                "support_temperature": float(
                    spec.sparse_attention.support_temperature
                ),
                "router_bias": bool(
                    spec.sparse_attention.router_bias
                ),
            },
            "sparse_ffn": {
                "experts": int(spec.sparse_ffn.experts),
                "rank": int(spec.sparse_ffn.rank),
                "top_k": int(spec.sparse_ffn.top_k),
                "capacity": (
                    None
                    if spec.sparse_ffn.capacity is None
                    else int(spec.sparse_ffn.capacity)
                ),
                "capacity_factor": float(
                    spec.sparse_ffn.capacity_factor
                ),
                "router_bias": bool(spec.sparse_ffn.router_bias),
            },
        }


def main() -> int:
    return shared_training_main(CodexIVTrainingAdapter())


if __name__ == "__main__":
    raise SystemExit(main())
