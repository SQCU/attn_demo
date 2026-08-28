"""Pulse-echo-owned interpretation of finite-product chirplet outputs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.field_temporal_metric_relation import (
    packed_field_temporal_metric_relation,
)
from codec.pulse_echo_artifacts import (
    consume_pulse_echo_artifacts,
    publish_pulse_echo_artifacts,
)
from codec.metric_figure_rendering import metric_figure_layout_from_mapping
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
    relation: TaskMetricRelation


def _pulse_echo_receiver_field_relation(
    target,
    reconstruction,
) -> TaskMetricRelation:
    return packed_field_temporal_metric_relation(
        target.source_identities,
        target.document_offsets,
        target.domain_extents,
        target.runtime_scalar_counts,
        target.values,
        reconstruction.values[:, : target.values.shape[1]],
        functional_name=(
            "finite_product_pulse_echo_chirplet_exact_dual_receiver_field"
        ),
        temporal_axis_names=(
            "slow_time_sample",
            "fast_time_sample",
        ),
        temporal_axis_ordinals=(0, 1),
        support_axis_names=("elevation", "azimuth"),
        support_axis_ordinals=(2, 3),
    )


def pulse_echo_evaluation_context() -> Mapping[str, object]:
    return {
        "secondary_interpretation": (
            "finite_product_pulse_echo_chirplet_exact_dual_receiver_field"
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
) -> TaskMetricRelation:
    fields = sample_pulse_echo_source(
        source,
        source_configuration,
        device,
        (source_identity,),
    )
    complete = analyze_pulse_echo_chirplets(
        fields,
        source,
        basis,
        geometry_schema.BASIS_GEOMETRY_MINIMUM_DESCRIPTOR_WIDTH,
    )
    reconstruction = synthesize_pulse_echo_chirplets(
        complete.rows,
        complete.geometry,
    )
    return _pulse_echo_receiver_field_relation(
        fields,
        reconstruction,
    )


def interpret_pulse_echo_output(
    evaluation_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> PulseEchoTaskBasisInterpretation:
    reconstruction = synthesize_pulse_echo_chirplets(
        rows,
        geometry,
    )
    return PulseEchoTaskBasisInterpretation(
        reconstruction=reconstruction,
        relation=_pulse_echo_receiver_field_relation(
            prepared.source_reference,
            reconstruction,
        ),
    )


def pulse_echo_secondary_relation(
    interpretation: PulseEchoTaskBasisInterpretation,
) -> TaskMetricRelation:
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
        prepared.encoder.complete_layout,
        relation,
        interpretation.relation,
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
