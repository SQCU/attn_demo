"""Named source-form MSE and terminal sampled-field presentation selection."""

from collections.abc import Sequence
from typing import NamedTuple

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
from codec.task_basis_artifacts import representative_document_indices


class SampledFieldSourceFormFunctional(NamedTuple):
    """Exact sampled-field synthesis identity and its named error column."""

    basis_name: str
    metric_name: str


def _source_form_mse_relation(
    source_identities: torch.Tensor,
    metric_columns: torch.Tensor,
    functional: SampledFieldSourceFormFunctional,
    additional_document_metrics: tuple[tuple[str, torch.Tensor], ...],
) -> TaskMetricRelation:
    additional_names = tuple(name for name, _ in additional_document_metrics)
    additional_columns = tuple(
        values.to(dtype=torch.float64)[:, None]
        for _, values in additional_document_metrics
    )
    return TaskMetricRelation(
        basis_name=functional.basis_name,
        retained_population_tables=("secondary_document",),
        tables=(
            TaskMetricTable(
                name="secondary_document",
                axis_names=("source_identity",),
                axis_coordinates=packed_task_metric_coordinate_rows(
                    source_identities[:, None]
                ),
                metric_names=(functional.metric_name, *additional_names),
                metric_columns=torch.cat(
                    (metric_columns, *additional_columns),
                    dim=1,
                ),
            ),
        ),
    )


def packed_field_source_form_interpretation(
    source_identities: torch.Tensor,
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
    *,
    functional: SampledFieldSourceFormFunctional,
    additional_compatibility: bool = True,
    additional_document_metrics: tuple[tuple[str, torch.Tensor], ...] = (),
) -> TaskBasisInterpretation:
    """Measure the named source-form relation after exact source synthesis."""

    match (
        sampled_field_domains_equal(target.geometry, reconstruction.geometry)
        and additional_compatibility
    ):
        case False:
            raise ValueError(
                f"{functional.basis_name} produced an incompatible target and "
                "reconstruction sampled-field relation"
            )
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
    return TaskBasisInterpretation(
        relation=_source_form_mse_relation(
            source_identities,
            metric_columns,
            functional,
            additional_document_metrics,
        ),
        target=target,
        reconstruction=reconstruction,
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


def packed_sampled_field_documents(
    fields: PackedSampledFields,
) -> tuple[torch.Tensor, ...]:
    """Expose every ragged sampled-field document at its native geometry."""

    return _selected_packed_field_documents(
        fields,
        range(fields.geometry.domain_extents.shape[0]),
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
    "SampledFieldSourceFormFunctional",
    "packed_field_source_form_interpretation",
    "packed_sampled_field_documents",
    "selected_representative_packed_field_pairs",
]
