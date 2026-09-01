"""Named source-form MSE and terminal sampled-field presentation selection."""

from collections.abc import Sequence

import torch

from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.header import (
    PackedSampledFields,
    SampledFieldDocumentErrorEnergy,
    TaskMetricRelation,
    TaskMetricTable,
    packed_task_metric_coordinate_rows,
    sampled_field_document_error_energy,
    sampled_field_domains_equal,
    task_metric_table,
)
from codec.task_basis_evaluation import representative_document_indices


def _source_form_mse_relation(
    source_identities: torch.Tensor,
    metric_columns: torch.Tensor,
    functional_name: str,
) -> TaskMetricRelation:
    return TaskMetricRelation(
        basis_name=functional_name,
        retained_population_tables=("secondary_document",),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=packed_task_metric_coordinate_rows(
                    source_identities[:, None]
                ),
                metric_names=(f"error_after_{functional_name}_mse",),
                metric_columns=metric_columns,
            ),
        ),
    )


def packed_field_source_form_interpretation(
    source_identities: torch.Tensor,
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
    *,
    functional_name: str,
) -> TaskBasisInterpretation:
    """Measure only named source-form MSE after exact source synthesis."""

    match sampled_field_domains_equal(target.geometry, reconstruction.geometry):
        case False:
            metric_columns = target.values.new_full(
                (source_identities.shape[0], 1),
                torch.nan,
                dtype=torch.float64,
            )
            retained_reconstruction = None
        case True:
            match sampled_field_document_error_energy(target, reconstruction):
                case SampledFieldDocumentErrorEnergy(
                    squared_error=squared_error,
                    scalar_counts=scalar_counts,
                ):
                    pass
            metric_columns = (
                squared_error
                / scalar_counts.to(torch.float64).clamp_min(1.0)
            )[:, None]
            retained_reconstruction = reconstruction
    return TaskBasisInterpretation(
        relation=_source_form_mse_relation(
            source_identities,
            metric_columns,
            functional_name,
        ),
        target=target,
        reconstruction=retained_reconstruction,
    )


def undefined_packed_field_source_form_interpretation(
    source_identities: torch.Tensor,
    reference: torch.Tensor,
    *,
    functional_name: str,
) -> TaskBasisInterpretation:
    """Retain undefined named MSE when decoded source geometry is incompatible."""

    return TaskBasisInterpretation(
        relation=_source_form_mse_relation(
            source_identities,
            reference.new_full(
                (source_identities.shape[0], 1),
                torch.nan,
                dtype=torch.float64,
            ),
            functional_name,
        ),
        target=None,
        reconstruction=None,
    )


def _selected_packed_field_documents(
    fields: PackedSampledFields,
    selected_documents: Sequence[int],
) -> tuple[torch.Tensor, ...]:
    """Extract only explicitly selected terminal presentation fields."""

    return tuple(
        fields.values[
            int(fields.geometry.document_offsets[document]) : int(
                fields.geometry.document_offsets[document + 1]
            ),
            : int(fields.geometry.runtime_scalar_counts[document]),
        ].reshape(
            *(int(value) for value in fields.geometry.domain_extents[document]),
            int(fields.geometry.runtime_scalar_counts[document]),
        )
        for document in selected_documents
    )


def selected_representative_packed_field_pairs(
    relation: TaskMetricRelation,
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
    representative_source_identities: tuple[int, ...],
) -> tuple[
    torch.Tensor,
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
]:
    """Resolve and extract the terminal representative field pairs once."""

    selected = representative_document_indices(
        task_metric_table(relation, "document"),
        representative_source_identities,
    )
    selected_documents = tuple(int(value) for value in selected)
    return (
        selected,
        _selected_packed_field_documents(target, selected_documents),
        _selected_packed_field_documents(reconstruction, selected_documents),
    )


__all__ = [
    "packed_field_source_form_interpretation",
    "selected_representative_packed_field_pairs",
    "undefined_packed_field_source_form_interpretation",
]
