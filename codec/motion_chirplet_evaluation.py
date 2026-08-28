"""Motion-chirplet-owned exact-dual interpretation and bounded evidence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.field_temporal_metric_relation import (
    packed_field_temporal_metric_relation,
)
from codec.metric_figure_rendering import metric_figure_layout_from_mapping
from codec.motion_chirplet_artifacts import (
    consume_motion_chirplet_artifacts,
    publish_motion_chirplet_artifacts,
)
from src.data.basis_rows import BasisRejectionPolicy, PackedBasisRows
from src.data.motion_chirplet_source_documents import (
    MOTION_MINIMUM_DESCRIPTOR_WIDTH,
    MotionChirpletConfig,
    analyze_motion_chirplets,
    sample_motion_chirplet_source,
    synthesize_motion_chirplets,
)
from src.data.task_metric_relation import TaskMetricRelation


class MotionChirpletInterpretation(NamedTuple):
    reconstruction: object
    relation: TaskMetricRelation


def _motion_chromatic_field_relation(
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
            "finite_product_motion_chirplet_exact_dual_chromatic_field"
        ),
        temporal_axis_names=("time_frame",),
        temporal_axis_ordinals=(0,),
        support_axis_names=("vertical", "horizontal"),
        support_axis_ordinals=(1, 2),
    )


def motion_chirplet_evaluation_context() -> Mapping[str, object]:
    return {
        "secondary_interpretation": (
            "finite_product_motion_chirplet_exact_dual_chromatic_field"
        ),
        "presentation": "chromatic_motion_target_reconstruction_difference",
    }


def model_free_motion_chirplet_relation(
    basis: MotionChirpletConfig,
    source,
    source_configuration: Mapping[str, object],
    device: torch.device,
    source_identity: int,
) -> TaskMetricRelation:
    fields = sample_motion_chirplet_source(
        source,
        source_configuration,
        device,
        (source_identity,),
    )
    complete = analyze_motion_chirplets(
        fields,
        source,
        basis,
        descriptor_width=MOTION_MINIMUM_DESCRIPTOR_WIDTH,
    )
    reconstruction = synthesize_motion_chirplets(
        complete.rows,
        complete.geometry,
    )
    return _motion_chromatic_field_relation(
        fields,
        reconstruction,
    )


def interpret_motion_chirplet_output(
    evaluation_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> MotionChirpletInterpretation:
    reconstruction = synthesize_motion_chirplets(
        rows,
        geometry,
    )
    return MotionChirpletInterpretation(
        reconstruction=reconstruction,
        relation=_motion_chromatic_field_relation(
            prepared.source_reference,
            reconstruction,
        ),
    )


def motion_chirplet_secondary_relation(
    interpretation: MotionChirpletInterpretation,
) -> TaskMetricRelation:
    return interpretation.relation


def publish_motion_chirplet_evaluation_artifacts(
    device: torch.device,
    prepared,
    rows: PackedBasisRows,
    interpretation: MotionChirpletInterpretation,
    relation: TaskMetricRelation,
    policy: BasisRejectionPolicy,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
):
    return publish_motion_chirplet_artifacts(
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
    "MotionChirpletInterpretation",
    "consume_motion_chirplet_artifacts",
    "interpret_motion_chirplet_output",
    "model_free_motion_chirplet_relation",
    "motion_chirplet_evaluation_context",
    "motion_chirplet_secondary_relation",
    "publish_motion_chirplet_evaluation_artifacts",
]
