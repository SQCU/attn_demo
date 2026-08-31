"""Pulse-echo exact-dual evaluation and explicit chromatic presentation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.document_presentation import (
    SourceFormArtifactArrival,
    consume_source_form_artifacts,
    publish_source_form_video_artifacts,
    selected_packed_document_fields,
)
from codec.field_temporal_metric_relation import (
    packed_field_temporal_metric_relation,
)
from codec.task_basis_artifacts import (
    representative_document_indices,
    task_metric_table,
)
from src.data.header import (
    PackedBasisRows,
    TaskMetricRelation,
    TaskMetricTable,
    synthesize_finite_product_chirplets,
)
from src.data.task_basis_types import CoefficientRowSelectionPreparation
from src.data.pulse_echo_source_documents import (
    PulseEchoSourceEvidence,
)


_PULSE_ECHO_SOURCE_FORM_FUNCTIONAL = (
    "finite_product_pulse_echo_chirplet_exact_dual_receiver_field"
)
_PULSE_ECHO_PRESENTATION_FUNCTIONAL = (
    "slow_time_range_beam_maximum_projection_phase_false_color"
)


class PulseEchoTaskBasisInterpretation(NamedTuple):
    reconstruction: object | None
    relation: TaskMetricRelation


def _pulse_echo_source_fields(source_reference):
    match source_reference:
        case PulseEchoSourceEvidence(fields=fields):
            return fields
        case unsupported:
            raise TypeError(
                "pulse-echo interpretation has no source evidence "
                f"{unsupported!r}"
            )


def pulse_echo_evaluation_context() -> Mapping[str, object]:
    return {
        "secondary_interpretation": _PULSE_ECHO_SOURCE_FORM_FUNCTIONAL,
        "presentation": _PULSE_ECHO_PRESENTATION_FUNCTIONAL,
    }


def chromatic_range_beam_projection(values: torch.Tensor) -> torch.Tensor:
    """Apply the pulse-selected chromatic range/beam projection."""

    spectrum = torch.fft.fftshift(
        torch.fft.fftn(
            values.to(torch.float32),
            dim=(1, 2, 3),
            norm="ortho",
        ),
        dim=(1, 2, 3),
    ).mean(-1)
    magnitude = spectrum.abs()
    selected_range = magnitude.argmax(1, keepdim=True)
    selected = spectrum.gather(1, selected_range).squeeze(1)
    selected_magnitude = selected.abs()
    phase = torch.angle(selected)
    return selected_magnitude[..., None] * torch.stack(
        (
            0.5 + 0.5 * torch.cos(phase),
            0.5 + 0.5 * torch.cos(phase - 2.0 * math.pi / 3.0),
            0.5 + 0.5 * torch.cos(phase + 2.0 * math.pi / 3.0),
        ),
        dim=-1,
    )


def _pulse_echo_domains_match(target, reconstruction) -> bool:
    return (
        tuple(target.values.shape) == tuple(reconstruction.values.shape)
        and torch.equal(target.document_offsets, reconstruction.document_offsets)
        and torch.equal(target.domain_extents, reconstruction.domain_extents)
        and torch.equal(
            target.runtime_scalar_counts,
            reconstruction.runtime_scalar_counts,
        )
    )


def _undefined_pulse_echo_receiver_field_relation(target) -> TaskMetricRelation:
    amplitude_metric = (
        f"error_after_{_PULSE_ECHO_SOURCE_FORM_FUNCTIONAL}_mse"
    )
    color_metric = (
        "channel_histogram_kl_after_"
        f"{_PULSE_ECHO_SOURCE_FORM_FUNCTIONAL}"
    )
    covariance_names = (
        "spatial_error_covariance_elevation_elevation",
        "spatial_error_covariance_elevation_azimuth",
        "spatial_error_covariance_azimuth_azimuth",
    )
    document_count = target.source_identities.shape[0]
    undefined = target.values.new_full(
        (document_count, 1),
        torch.nan,
        dtype=torch.float32,
    )
    return TaskMetricRelation(
        basis_name=_PULSE_ECHO_SOURCE_FORM_FUNCTIONAL,
        retained_population_tables=(
            "secondary_document",
            "secondary_channel_histogram_time",
        ),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=target.source_identities[:, None],
                metric_names=(amplitude_metric,),
                metric_columns=undefined,
            ),
            TaskMetricTable(
                name="secondary_field_time",
                axis_names=(
                    "source_identity",
                    "slow_time_sample",
                    "fast_time_sample",
                ),
                axis_coordinates=target.source_identities.new_empty((0, 3)),
                metric_names=(amplitude_metric, color_metric) + covariance_names,
                metric_columns=undefined.new_empty(
                    (0, 2 + len(covariance_names))
                ),
            ),
            TaskMetricTable(
                name="secondary_channel_histogram_time",
                axis_names=(
                    "source_identity",
                    "slow_time_sample",
                    "fast_time_sample",
                    "channel",
                ),
                axis_coordinates=target.source_identities.new_empty((0, 4)),
                metric_names=(color_metric,),
                metric_columns=undefined.new_empty((0, 1)),
            ),
        ),
    )


def _pulse_echo_receiver_field_relation(
    target,
    reconstruction,
) -> TaskMetricRelation:
    return packed_field_temporal_metric_relation(
        target.source_identities,
        reconstruction.document_offsets,
        reconstruction.domain_extents,
        reconstruction.runtime_scalar_counts,
        target.values,
        reconstruction.values,
        functional_name=_PULSE_ECHO_SOURCE_FORM_FUNCTIONAL,
        temporal_axis_names=(
            "slow_time_sample",
            "fast_time_sample",
        ),
        temporal_axis_ordinals=(0, 1),
        support_axis_names=("elevation", "azimuth"),
        support_axis_ordinals=(2, 3),
    )


def interpret_pulse_echo_output(
    evaluation_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> PulseEchoTaskBasisInterpretation:
    del evaluation_configuration
    target = _pulse_echo_source_fields(prepared.source_reference)
    reconstruction = synthesize_finite_product_chirplets(geometry, rows)
    match _pulse_echo_domains_match(target, reconstruction):
        case True:
            return PulseEchoTaskBasisInterpretation(
                reconstruction=reconstruction,
                relation=_pulse_echo_receiver_field_relation(
                    target,
                    reconstruction,
                ),
            )
        case False:
            return PulseEchoTaskBasisInterpretation(
                reconstruction=None,
                relation=_undefined_pulse_echo_receiver_field_relation(
                    target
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
    selection_preparation: CoefficientRowSelectionPreparation,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
) -> SourceFormArtifactArrival | None:
    del rows
    match interpretation.reconstruction:
        case None:
            return None
        case reconstruction:
            target = _pulse_echo_source_fields(prepared.source_reference)
            selected = representative_document_indices(
                task_metric_table(relation, "document"),
                representative_source_identities,
            )
            selected_documents = tuple(int(value) for value in selected)
            target_fields = selected_packed_document_fields(
                target.values,
                target.document_offsets,
                target.domain_extents,
                target.runtime_scalar_counts,
                selected_documents,
            )
            reconstruction_fields = selected_packed_document_fields(
                reconstruction.values,
                reconstruction.document_offsets,
                reconstruction.domain_extents,
                reconstruction.runtime_scalar_counts,
                selected_documents,
            )
            return publish_source_form_video_artifacts(
                device,
                selected,
                tuple(
                    chromatic_range_beam_projection(field)
                    for field in target_fields
                ),
                tuple(
                    chromatic_range_beam_projection(field)
                    for field in reconstruction_fields
                ),
                selection=selection_preparation,
                representative_source_identities=(
                    representative_source_identities
                ),
                source_form_functional=_PULSE_ECHO_SOURCE_FORM_FUNCTIONAL,
                presentation_functional=_PULSE_ECHO_PRESENTATION_FUNCTIONAL,
                video_size=int(configuration["video_size"]),
                video_frame_rate=int(configuration["video_frame_rate"]),
                difference_magnification=float(
                    configuration["difference_magnification"]
                ),
            )


def consume_pulse_echo_artifacts(
    arrival: SourceFormArtifactArrival,
    output_directory: str,
) -> dict[str, object]:
    return consume_source_form_artifacts(arrival, output_directory)


__all__ = [
    "PulseEchoTaskBasisInterpretation",
    "consume_pulse_echo_artifacts",
    "interpret_pulse_echo_output",
    "publish_pulse_echo_evaluation_artifacts",
    "pulse_echo_evaluation_context",
    "pulse_echo_secondary_relation",
]
