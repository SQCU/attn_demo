"""Pulse-echo-owned interpretation of finite-product chirplet outputs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.finite_product_chirplet_evaluation import (
    finite_product_dual_secondary_relation,
)
from codec.pulse_echo_artifacts import (
    consume_pulse_echo_artifacts,
    publish_pulse_echo_artifacts,
)
from codec.metric_figure_rendering import metric_figure_layout_from_mapping
from codec.task_basis_metric_types import TaskBasisSecondaryRelation
from src.data.basis_rows import BasisRejectionPolicy, PackedBasisRows
from src.data.pulse_echo_source_documents import (
    PulseEchoConfig,
    analyze_pulse_echo_chirplets,
    sample_pulse_echo_source,
    synthesize_pulse_echo_chirplets,
)
from src.data import basis_geometry as geometry_schema
from src.data.task_metric_relation import TaskMetricRelation


class PulseEchoTaskBasisInterpretation(NamedTuple):
    """One named dual synthesis and its secondary measurement relation."""

    reconstruction: object
    relation: TaskBasisSecondaryRelation


def pulse_echo_evaluation_context() -> Mapping[str, object]:
    return {
        "secondary_interpretation": (
            "finite_product_chirplet_exact_dual_pulse_echo_field"
        ),
        "presentation": (
            "slow_time_range_beam_maximum_projection_phase_false_color"
        ),
    }


def model_free_pulse_echo_relation(
    basis: PulseEchoConfig,
    source,
    source_configuration: Mapping[str, object],
    device: torch.device,
    source_identity: int,
) -> TaskBasisSecondaryRelation:
    fields = sample_pulse_echo_source(
        source,
        source_configuration,
        device,
        (source_identity,),
    )
    complete = analyze_pulse_echo_chirplets(
        fields,
        basis,
        geometry_schema.BASIS_GEOMETRY_MINIMUM_DESCRIPTOR_WIDTH,
    )
    reconstruction = synthesize_pulse_echo_chirplets(
        complete.rows,
        complete.geometry,
    )
    return finite_product_dual_secondary_relation(
        fields,
        reconstruction,
        functional_name="finite_product_pulse_echo_chirplet_exact_dual",
    )


def interpret_pulse_echo_output(
    evaluation_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    decoded_metadata,
) -> PulseEchoTaskBasisInterpretation:
    reconstruction = synthesize_pulse_echo_chirplets(
        rows,
        decoded_metadata.geometry,
    )
    return PulseEchoTaskBasisInterpretation(
        reconstruction=reconstruction,
        relation=finite_product_dual_secondary_relation(
            prepared.source_reference,
            reconstruction,
            functional_name="finite_product_pulse_echo_chirplet_exact_dual",
        ),
    )


def pulse_echo_secondary_relation(
    interpretation: PulseEchoTaskBasisInterpretation,
) -> TaskBasisSecondaryRelation:
    return interpretation.relation


def publish_pulse_echo_evaluation_artifacts(
    device: torch.device,
    prepared,
    rows: PackedBasisRows,
    interpretation: PulseEchoTaskBasisInterpretation,
    relation: TaskMetricRelation,
    policy: BasisRejectionPolicy,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
):
    return publish_pulse_echo_artifacts(
        device,
        prepared.source_reference,
        interpretation.reconstruction,
        prepared.target,
        rows,
        relation,
        policy_name=policy.name,
        critical_epsilon=policy.critical_epsilon,
        child_logit_tail_mass=policy.child_logit_tail_mass,
        representative_source_identities=representative_source_identities,
        video_size=int(configuration["video_size"]),
        video_frame_rate=int(configuration["video_frame_rate"]),
        coefficient_atlas_size=int(configuration["coefficient_atlas_size"]),
        coefficient_error_magnification=float(
            configuration["coefficient_error_magnification"]
        ),
        metric_figure_layout=metric_figure_layout_from_mapping(
            configuration["metric_figures"]
        ),
    )


__all__ = [
    "PulseEchoTaskBasisInterpretation",
    "consume_pulse_echo_artifacts",
    "interpret_pulse_echo_output",
    "model_free_pulse_echo_relation",
    "publish_pulse_echo_evaluation_artifacts",
    "pulse_echo_evaluation_context",
    "pulse_echo_secondary_relation",
]
