"""Haar-owned secondary evaluation and explicit raster presentation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

from codec.document_presentation import (
    SourceFormArtifactArrival,
    consume_source_form_artifacts,
    publish_source_form_image_artifacts,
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
)
from src.data.task_basis_types import UniformCoefficientRowPDFPreparation
from src.data.haar_coefficient_types import HaarTaskBasisSourceEvidence
from src.data.haar_task_basis import HaarTaskBasisConfig
from src.data.haar_source_form import (
    HaarSynthesisGeometry,
    PackedHaarRasterSynthesis,
    haar_synthesis_geometry,
    synthesize_haar_raster_amplitudes,
)


_HAAR_SOURCE_FORM_FUNCTIONAL = (
    "orthonormal_haar_2d_inverse_synthesis_raster_amplitude"
)
_HAAR_PRESENTATION_FUNCTIONAL = (
    "raster_amplitude_after_orthonormal_haar_2d_inverse_synthesis"
)


class HaarTaskBasisInterpretation(NamedTuple):
    target_geometry: HaarSynthesisGeometry | None
    reconstruction_geometry: HaarSynthesisGeometry | None
    target: PackedHaarRasterSynthesis | None
    reconstruction: PackedHaarRasterSynthesis | None
    relation: TaskMetricRelation


def haar_task_basis_evaluation_context(
    basis: HaarTaskBasisConfig,
) -> Mapping[str, object]:
    return {
        "secondary_interpretation": _HAAR_SOURCE_FORM_FUNCTIONAL,
        "presentation": _HAAR_PRESENTATION_FUNCTIONAL,
        "transform": basis.transform,
    }


def _undefined_haar_raster_amplitude_relation(
    source_identities: torch.Tensor,
    reference_values: torch.Tensor,
) -> TaskMetricRelation:
    """Retain the named secondary schema when decoded geometry is undefined."""

    amplitude_metric = f"error_after_{_HAAR_SOURCE_FORM_FUNCTIONAL}_mse"
    color_metric = (
        f"channel_histogram_kl_after_{_HAAR_SOURCE_FORM_FUNCTIONAL}"
    )
    covariance_names = (
        "spatial_error_covariance_vertical_vertical",
        "spatial_error_covariance_vertical_horizontal",
        "spatial_error_covariance_horizontal_horizontal",
    )
    document_count = source_identities.shape[0]
    undefined = reference_values.new_full(
        (document_count, 1),
        torch.nan,
        dtype=torch.float32,
    )
    return TaskMetricRelation(
        basis_name=_HAAR_SOURCE_FORM_FUNCTIONAL,
        retained_population_tables=(
            "secondary_document",
            "secondary_channel_histogram_time",
        ),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=source_identities[:, None],
                metric_names=(amplitude_metric,),
                metric_columns=undefined,
            ),
            TaskMetricTable(
                name="secondary_field_time",
                axis_names=("source_identity",),
                axis_coordinates=source_identities[:, None],
                metric_names=(amplitude_metric, color_metric) + covariance_names,
                metric_columns=undefined.expand(
                    document_count,
                    2 + len(covariance_names),
                ),
            ),
            TaskMetricTable(
                name="secondary_channel_histogram_time",
                axis_names=("source_identity", "channel"),
                axis_coordinates=source_identities.new_empty((0, 2)),
                metric_names=(color_metric,),
                metric_columns=undefined.new_empty((0, 1)),
            ),
        ),
    )


def _haar_raster_amplitude_relation(
    source_identities: torch.Tensor,
    target: PackedHaarRasterSynthesis,
    reconstruction: PackedHaarRasterSynthesis,
) -> TaskMetricRelation:
    """Measure the named inverse-Haar interpretation when domains agree."""

    match (
        tuple(target.values.shape) == tuple(reconstruction.values.shape),
        torch.equal(target.document_offsets, reconstruction.document_offsets),
        torch.equal(target.heights, reconstruction.heights),
        torch.equal(target.widths, reconstruction.widths),
        torch.equal(target.channel_counts, reconstruction.channel_counts),
    ):
        case True, True, True, True, True:
            return packed_field_temporal_metric_relation(
                source_identities,
                target.document_offsets,
                torch.stack((target.heights, target.widths), dim=1),
                target.channel_counts,
                target.values,
                reconstruction.values,
                functional_name=_HAAR_SOURCE_FORM_FUNCTIONAL,
                temporal_axis_names=(),
                temporal_axis_ordinals=(),
                support_axis_names=("vertical", "horizontal"),
                support_axis_ordinals=(0, 1),
            )
        case _:
            return _undefined_haar_raster_amplitude_relation(
                source_identities,
                target.values,
            )


def interpret_haar_task_basis_output(
    evaluation_configuration: Mapping[str, object],
    prepared,
    rows: PackedBasisRows,
    geometry,
) -> HaarTaskBasisInterpretation:
    del evaluation_configuration
    match prepared.source_reference:
        case HaarTaskBasisSourceEvidence() as source_evidence:
            pass
        case unsupported:
            raise TypeError(
                f"Haar interpretation has no source evidence {unsupported!r}"
            )
    target_geometry = haar_synthesis_geometry(
        prepared.target.geometry,
        prepared.encoder.complete_layout,
    )
    reconstruction_geometry = haar_synthesis_geometry(
        geometry,
        prepared.encoder.complete_layout,
    )
    match target_geometry, reconstruction_geometry:
        case (
            HaarSynthesisGeometry() as target_domain,
            HaarSynthesisGeometry() as reconstructed_domain,
        ):
            domains_match = (
                torch.equal(target_domain.heights, reconstructed_domain.heights)
                and torch.equal(target_domain.widths, reconstructed_domain.widths)
                and torch.equal(target_domain.levels, reconstructed_domain.levels)
                and torch.equal(
                    target_domain.channel_counts,
                    reconstructed_domain.channel_counts,
                )
            )
        case _:
            domains_match = False
    match domains_match:
        case True:
            target = synthesize_haar_raster_amplitudes(
                prepared.target.complete.rows,
                target_domain,
            )
            reconstruction = synthesize_haar_raster_amplitudes(
                rows,
                reconstructed_domain,
            )
            relation = _haar_raster_amplitude_relation(
                source_evidence.sample_ids,
                target,
                reconstruction,
            )
        case False:
            target = None
            reconstruction = None
            relation = _undefined_haar_raster_amplitude_relation(
                source_evidence.sample_ids,
                prepared.target.complete.rows.values,
            )
    return HaarTaskBasisInterpretation(
        target_geometry,
        reconstruction_geometry,
        target,
        reconstruction,
        relation,
    )


def haar_task_basis_secondary_relation(
    interpretation: HaarTaskBasisInterpretation,
) -> TaskMetricRelation:
    return interpretation.relation


def publish_haar_task_basis_evaluation_artifacts(
    device: torch.device,
    prepared,
    rows: PackedBasisRows,
    interpretation: HaarTaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection_preparation: UniformCoefficientRowPDFPreparation,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
) -> SourceFormArtifactArrival | None:
    del prepared, rows
    match interpretation.target, interpretation.reconstruction:
        case (
            PackedHaarRasterSynthesis() as target,
            PackedHaarRasterSynthesis() as reconstruction,
        ):
            selected = representative_document_indices(
                task_metric_table(relation, "document"),
                representative_source_identities,
            )
            selected_documents = tuple(int(value) for value in selected)
            target_fields = selected_packed_document_fields(
                target.values,
                target.document_offsets,
                torch.stack((target.heights, target.widths), dim=1),
                target.channel_counts,
                selected_documents,
            )
            reconstruction_fields = selected_packed_document_fields(
                reconstruction.values,
                reconstruction.document_offsets,
                torch.stack(
                    (reconstruction.heights, reconstruction.widths),
                    dim=1,
                ),
                reconstruction.channel_counts,
                selected_documents,
            )
            return publish_source_form_image_artifacts(
                device,
                selected,
                target_fields,
                reconstruction_fields,
                selection=selection_preparation,
                representative_source_identities=(
                    representative_source_identities
                ),
                source_form_functional=_HAAR_SOURCE_FORM_FUNCTIONAL,
                presentation_functional=_HAAR_PRESENTATION_FUNCTIONAL,
                image_size=int(configuration["image_size"]),
                difference_magnification=float(
                    configuration["difference_magnification"]
                ),
            )
        case _:
            return None


def consume_haar_task_basis_artifacts(
    arrival: SourceFormArtifactArrival,
    output_directory: str,
) -> dict[str, object]:
    return consume_source_form_artifacts(arrival, output_directory)


__all__ = [
    "HaarTaskBasisInterpretation",
    "consume_haar_task_basis_artifacts",
    "haar_task_basis_evaluation_context",
    "haar_task_basis_secondary_relation",
    "interpret_haar_task_basis_output",
    "publish_haar_task_basis_evaluation_artifacts",
]
