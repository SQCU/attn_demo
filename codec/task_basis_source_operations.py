"""Named operations over the ONE declared-document task-basis source case.

Every production member is a configuration row of the same case: sampled
fields enter the one ``(T, R)`` declared functional, the one selection law,
the one preconditioning bind, and the one encoder packet.  Nothing here
matches on a member or a kind — sampler dispatch is the literal sampler case
string inside the member's ``source`` block (configuration data), and basis
behavior is dictated entirely by the declared temporal axis count.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from codec.document_presentation import (
    OutputFormArtifactArrival,
    consume_output_form_artifacts,
    output_form_signature,
    publish_output_form_artifacts,
)
from codec.field_temporal_metric_relation import (
    packed_field_temporal_metric_relation,
)
from src.data.header import (
    AnalyzedDeclaredTaskSource,
    PackedBasisAutoencoding,
    PackedBasisRows,
    PackedFieldSamples,
    TaskBasisSelection,
    analyze_declared_task_documents,
    declared_document_task_metric_relation,
    field_source_metrics,
    open_field_source,
    pack_basis_autoencoding_packets,
    prepare_declared_task_autoencoding,
    sample_field_source,
    synthesize_declared_documents,
)
from src.data.coefficient_population_preconditioning import (
    CoefficientPopulationPreconditioning,
)
from src.data.task_basis_source_case import (
    DeclaredDocumentConfig,
    TaskBasisSourceCase,
    TaskBasisSourceMember,
)
from src.data.task_basis_microbatch_sampling import (
    TaskBasisMicrobatchSelection,
    task_basis_microbatch_source_groups,
)
from src.data.task_basis_types import (
    PreparedTaskBasisAutoencoding,
    PreparedTaskBasisMicrobatch,
    PreparedTaskBasisSourceGroup,
)
from src.data.task_metric_relation import (
    TaskMetricRelation,
)


class DeclaredDocumentInterpretation(NamedTuple):
    """One exact-dual field synthesis and its secondary field relation."""

    reconstruction: object
    relation: TaskMetricRelation


def open_task_basis_source(
    source_case: TaskBasisSourceCase,
    *,
    model_configuration: Mapping[str, object],
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) -> object:
    match source_case:
        case DeclaredDocumentConfig():
            del model_configuration
            return open_field_source(
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
                device=device,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def sample_task_basis_source(
    source_case: TaskBasisSourceCase,
    source: object,
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
) -> PackedFieldSamples:
    match source_case:
        case DeclaredDocumentConfig():
            del source_configuration
            return sample_field_source(source, device, sample_ids)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def analyze_task_basis_source(
    source_case: TaskBasisSourceCase,
    source: object,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
) -> AnalyzedDeclaredTaskSource:
    match source_case:
        case DeclaredDocumentConfig() as basis:
            return analyze_declared_task_documents(
                sample_task_basis_source(
                    basis,
                    source,
                    source_configuration,
                    device,
                    sample_ids,
                ),
                basis,
                descriptor_width=int(
                    model_configuration["metadata_rvq"]["descriptor_width"]
                ),
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def prepare_analyzed_task_basis_source_autoencoding(
    source_case: TaskBasisSourceCase,
    analyzed: AnalyzedDeclaredTaskSource,
    policy: TaskBasisSelection,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    match source_case, analyzed:
        case DeclaredDocumentConfig(), AnalyzedDeclaredTaskSource():
            return prepare_declared_task_autoencoding(
                analyzed,
                policy,
                coefficient_preconditioning,
            )
        case unsupported:
            raise TypeError(
                f"unsupported analyzed task-basis source case {unsupported!r}"
            )


def prepare_task_basis_source_autoencoding(
    source_case: TaskBasisSourceCase,
    source: object,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    policy: TaskBasisSelection,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    analyzed = analyze_task_basis_source(
        source_case,
        source,
        model_configuration,
        source_configuration,
        device,
        sample_ids,
    )
    return prepare_analyzed_task_basis_source_autoencoding(
        source_case,
        analyzed,
        policy,
        coefficient_preconditioning,
    )


def _member_selection(
    member: TaskBasisSourceMember,
    policy: TaskBasisSelection,
) -> TaskBasisSelection:
    """A member's declared selection fragment wins over the stepped policy."""

    match member.selection:
        case None:
            return policy
        case declared:
            return declared


def _prepare_task_basis_microbatch_source_groups(
    source_members: tuple[TaskBasisSourceMember, ...],
    sources: Mapping[str, object],
    model_configuration: Mapping[str, object],
    device: torch.device,
    selections: tuple[TaskBasisMicrobatchSelection, ...],
    policy: TaskBasisSelection,
) -> tuple[PreparedTaskBasisSourceGroup, ...]:
    """Prepare each sampled source subset once inside one physical microbatch."""

    return tuple(
        PreparedTaskBasisSourceGroup(
            member_name=group.member.name,
            prepared=prepare_task_basis_source_autoencoding(
                group.member.source_case,
                sources[group.member.name],
                model_configuration,
                group.member.source_configuration,
                device,
                group.source_identities,
                _member_selection(group.member, policy),
                group.member.coefficient_preconditioning,
            ),
        )
        for group in task_basis_microbatch_source_groups(
            source_members,
            selections,
        )
    )


def prepare_task_basis_autoencoding_microbatch(
    source_members: tuple[TaskBasisSourceMember, ...],
    sources: Mapping[str, object],
    model_configuration: Mapping[str, object],
    device: torch.device,
    selections: tuple[TaskBasisMicrobatchSelection, ...],
    policy: TaskBasisSelection,
) -> PreparedTaskBasisMicrobatch:
    """Lower one heterogeneous ragged physical microbatch in one data call."""

    prepared_groups = _prepare_task_basis_microbatch_source_groups(
        source_members,
        sources,
        model_configuration,
        device,
        selections,
        policy,
    )
    return PreparedTaskBasisMicrobatch(
        autoencoding=pack_basis_autoencoding_packets(
            tuple(
                PackedBasisAutoencoding(
                    complete_rows=group.prepared.target.complete_rows,
                    encoder=group.prepared.encoder,
                )
                for group in prepared_groups
            )
        ),
        document_member_names=tuple(
            group.member_name
            for group in prepared_groups
            for _ in range(
                group.prepared.encoder.rows.document_offsets.shape[0] - 1
            )
        ),
    )


def task_basis_source_metrics(
    source_case: TaskBasisSourceCase,
    source: object,
) -> Mapping[str, float | int]:
    match source_case:
        case DeclaredDocumentConfig():
            return field_source_metrics(source)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def conditioned_task_basis_metric_relation(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    match source_case:
        case DeclaredDocumentConfig():
            target = prepared.target
            return declared_document_task_metric_relation(
                target,
                target.rows,
                target.retained_coefficient_energy,
                reconstruction,
                prepared.encoder.complete_layout,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def _declared_axis_names(
    source_case: DeclaredDocumentConfig,
) -> tuple[tuple[str, ...], tuple[int, ...], tuple[str, ...], tuple[int, ...]]:
    temporal_names = tuple(
        f"temporal_axis_{axis}"
        for axis in range(source_case.temporal_axis_count)
    )
    support_names = tuple(
        f"support_axis_{axis}"
        for axis in range(
            source_case.temporal_axis_count,
            source_case.total_axis_count,
        )
    )
    return (
        temporal_names,
        tuple(range(source_case.temporal_axis_count)),
        support_names,
        tuple(
            range(
                source_case.temporal_axis_count,
                source_case.total_axis_count,
            )
        ),
    )


def task_basis_evaluation_context(
    source_case: TaskBasisSourceCase,
) -> Mapping[str, object]:
    match source_case:
        case DeclaredDocumentConfig():
            return {
                "secondary_interpretation": (
                    "declared_finite_product_document_exact_dual_field"
                ),
                "presentation": "declared_document_field",
            }
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def interpret_task_basis_output(
    source_case: TaskBasisSourceCase,
    evaluation_configuration: Mapping[str, object],
    prepared: PreparedTaskBasisAutoencoding,
    rows: PackedBasisRows,
    geometry: object,
) -> DeclaredDocumentInterpretation:
    match source_case:
        case DeclaredDocumentConfig() as basis:
            del evaluation_configuration
            reconstruction = synthesize_declared_documents(rows, geometry)
            samples = prepared.source_reference
            (
                temporal_names,
                temporal_ordinals,
                support_names,
                support_ordinals,
            ) = _declared_axis_names(basis)
            return DeclaredDocumentInterpretation(
                reconstruction=reconstruction,
                relation=packed_field_temporal_metric_relation(
                    samples.source_identities,
                    samples.document_offsets,
                    samples.domain_extents,
                    samples.channel_counts,
                    samples.values,
                    reconstruction.values[:, : samples.values.shape[1]],
                    functional_name=(
                        "declared_finite_product_document_exact_dual_field"
                    ),
                    temporal_axis_names=temporal_names,
                    temporal_axis_ordinals=temporal_ordinals,
                    support_axis_names=support_names,
                    support_axis_ordinals=support_ordinals,
                ),
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def task_basis_secondary_relation(
    source_case: TaskBasisSourceCase,
    interpretation: DeclaredDocumentInterpretation,
) -> TaskMetricRelation:
    match source_case:
        case DeclaredDocumentConfig():
            return interpretation.relation
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def publish_task_basis_evaluation_artifacts(
    source_case: TaskBasisSourceCase,
    device: torch.device,
    prepared: PreparedTaskBasisAutoencoding,
    rows: PackedBasisRows,
    interpretation: DeclaredDocumentInterpretation,
    relation: TaskMetricRelation,
    policy: TaskBasisSelection,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
):
    match source_case, interpretation:
        case DeclaredDocumentConfig(), DeclaredDocumentInterpretation(
            reconstruction=None
        ):
            return None
        case DeclaredDocumentConfig() as basis, DeclaredDocumentInterpretation(
            reconstruction=reconstruction,
            relation=secondary_relation,
        ):
            samples = prepared.source_reference
            (
                temporal_names,
                _temporal_ordinals,
                support_names,
                _support_ordinals,
            ) = _declared_axis_names(basis)
            signature = output_form_signature(
                temporal_axis_count=basis.temporal_axis_count,
                total_axis_count=basis.total_axis_count,
                channel_count=int(samples.channel_counts.max()),
                temporal_axis_names=temporal_names,
                support_axis_names=support_names,
                functional_name=secondary_relation.basis_name,
            )
            return publish_output_form_artifacts(
                device,
                signature,
                samples,
                reconstruction.values,
                prepared.target.rows,
                rows,
                prepared.encoder.complete_layout,
                relation,
                secondary_relation,
                selection=policy,
                representative_source_identities=(
                    representative_source_identities
                ),
                configuration=configuration,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def consume_task_basis_artifacts(
    source_case: TaskBasisSourceCase,
    arrival: object,
    output_directory: str,
) -> dict[str, object]:
    match source_case, arrival:
        case DeclaredDocumentConfig(), OutputFormArtifactArrival() as retained:
            return consume_output_form_artifacts(retained, output_directory)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


__all__ = [
    "DeclaredDocumentInterpretation",
    "analyze_task_basis_source",
    "consume_task_basis_artifacts",
    "interpret_task_basis_output",
    "open_task_basis_source",
    "prepare_analyzed_task_basis_source_autoencoding",
    "prepare_task_basis_autoencoding_microbatch",
    "prepare_task_basis_source_autoencoding",
    "publish_task_basis_evaluation_artifacts",
    "sample_task_basis_source",
    "conditioned_task_basis_metric_relation",
    "task_basis_evaluation_context",
    "task_basis_secondary_relation",
    "task_basis_source_metrics",
]
