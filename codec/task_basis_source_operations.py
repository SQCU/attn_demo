"""Named operations over the configured pure-data task-basis source case."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from codec.audio_chirplet_evaluation import (
    audio_chirplet_evaluation_context,
    audio_chirplet_secondary_relation,
    consume_audio_chirplet_artifacts,
    interpret_audio_chirplet_output,
    model_free_audio_chirplet_relation,
    publish_audio_chirplet_evaluation_artifacts,
)
from codec.haar_task_basis_evaluation import (
    consume_haar_task_basis_artifacts,
    haar_task_basis_evaluation_context,
    haar_task_basis_secondary_relation,
    interpret_haar_task_basis_output,
    model_free_haar_task_basis_relation,
    publish_haar_task_basis_evaluation_artifacts,
)
from codec.motion_chirplet_evaluation import (
    consume_motion_chirplet_artifacts,
    interpret_motion_chirplet_output,
    model_free_motion_chirplet_relation,
    motion_chirplet_evaluation_context,
    motion_chirplet_secondary_relation,
    publish_motion_chirplet_evaluation_artifacts,
)
from codec.pulse_echo_evaluation import (
    consume_pulse_echo_artifacts,
    interpret_pulse_echo_output,
    model_free_pulse_echo_relation,
    publish_pulse_echo_evaluation_artifacts,
    pulse_echo_evaluation_context,
    pulse_echo_secondary_relation,
)
from src.data.audio_chirplet_autoencoding import (
    audio_chirplet_source_metrics,
    open_audio_chirplet_source,
    prepare_audio_chirplet_autoencoding,
    sample_audio_chirplet_source,
)
from src.data.audio_chirplet_task_relation import (
    audio_chirplet_task_metric_relation,
)
from src.data.audio_chirplet_types import AudioChirpletConfig
from src.data.basis_rows import BasisRejectionPolicy, PackedBasisRows
from src.data.basis_document_covers import (
    coefficient_node_basis_document_covers,
    group_basis_document_covers,
)
from src.data.haar_task_basis import (
    HaarTaskBasisConfig,
    haar_task_basis_source_metrics,
    haar_task_metric_relation,
    open_haar_task_basis_source,
    prepare_haar_task_basis_autoencoding,
    sample_haar_task_basis_source,
)
from src.data.motion_chirplet_source_documents import (
    MotionChirpletConfig,
    motion_chirplet_source_metrics,
    motion_chirplet_task_metric_relation,
    open_motion_chirplet_source,
    prepare_motion_chirplet_autoencoding,
    sample_motion_chirplet_source,
)
from src.data.pulse_echo_source_documents import (
    PulseEchoConfig,
    open_pulse_echo_source,
    prepare_pulse_echo_autoencoding,
    pulse_echo_source_metrics,
    pulse_echo_task_metric_relation,
    sample_pulse_echo_source,
)
from src.data.model_tensor_packets import (
    pack_basis_encoder_packets,
    slice_complete_packed_basis_rows,
    slice_selected_packed_basis_rows,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceCase,
    TaskBasisSourceMember,
)
from src.data.task_basis_cover_schedule import TaskBasisMemberCoverAllocation
from src.data.task_basis_cover_execution import (
    prepare_task_basis_cover_targets,
    task_basis_cover_encoder_packet,
)
from src.data.task_basis_types import (
    PreparedJointTaskBasisAutoencoding,
    PreparedTaskBasisAutoencoding,
    PreparedTaskBasisMember,
)
from src.data.task_metric_relation import (
    BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES,
    TaskMetricRelation,
    TaskMetricTable,
)


def open_task_basis_source(
    source_case: TaskBasisSourceCase,
    *,
    model_configuration: Mapping[str, object],
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) -> object:
    match source_case:
        case AudioChirpletConfig():
            return open_audio_chirplet_source(
                model_configuration=model_configuration,
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
                device=device,
            )
        case HaarTaskBasisConfig() as basis:
            return open_haar_task_basis_source(
                basis,
                model_configuration=model_configuration,
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
                device=device,
            )
        case MotionChirpletConfig():
            return open_motion_chirplet_source(
                model_configuration=model_configuration,
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
                device=device,
            )
        case PulseEchoConfig():
            return open_pulse_echo_source(
                model_configuration=model_configuration,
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
) -> object:
    match source_case:
        case AudioChirpletConfig():
            return sample_audio_chirplet_source(
                source,
                source_configuration,
                device,
                sample_ids,
            )
        case HaarTaskBasisConfig():
            return sample_haar_task_basis_source(source, sample_ids)
        case MotionChirpletConfig():
            return sample_motion_chirplet_source(
                source,
                source_configuration,
                device,
                sample_ids,
            )
        case PulseEchoConfig():
            return sample_pulse_echo_source(
                source,
                source_configuration,
                device,
                sample_ids,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def prepare_task_basis_source_autoencoding(
    source_case: TaskBasisSourceCase,
    source: object,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    policy: BasisRejectionPolicy,
) -> PreparedTaskBasisAutoencoding:
    match source_case:
        case AudioChirpletConfig() as basis:
            return prepare_audio_chirplet_autoencoding(
                source,
                basis,
                model_configuration,
                source_configuration,
                device,
                sample_ids,
                policy,
            )
        case HaarTaskBasisConfig() as basis:
            return prepare_haar_task_basis_autoencoding(
                source,
                basis,
                model_configuration,
                device,
                sample_ids,
                policy,
            )
        case MotionChirpletConfig() as basis:
            return prepare_motion_chirplet_autoencoding(
                source,
                basis,
                model_configuration,
                source_configuration,
                device,
                sample_ids,
                policy,
            )
        case PulseEchoConfig() as basis:
            return prepare_pulse_echo_autoencoding(
                source,
                basis,
                model_configuration,
                source_configuration,
                device,
                sample_ids,
                policy,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def prepare_joint_task_basis_autoencoding(
    source_members: tuple[TaskBasisSourceMember, ...],
    sources: tuple[object, ...],
    model_configuration: Mapping[str, object],
    device: torch.device,
    allocations: tuple[TaskBasisMemberCoverAllocation, ...],
    policy: BasisRejectionPolicy,
    physical_cover_row_capacity: int,
) -> PreparedJointTaskBasisAutoencoding:
    """Prepare one bounded visit from every source in one packed operand."""

    prepared_member_list = []
    for allocation in allocations:
        source_member = source_members[allocation.member_ordinal]
        source_identities = tuple(
            visit.source_identity for visit in allocation.visits
        )
        full = prepare_task_basis_source_autoencoding(
            source_member.source_case,
            sources[allocation.member_ordinal],
            model_configuration,
            source_member.source_configuration,
            device,
            source_identities,
            policy,
        )
        atomic_covers = coefficient_node_basis_document_covers(
            full.target.complete_rows,
            full.target.intrinsic_graph,
            full.target.geometry,
        )
        covers = group_basis_document_covers(
            atomic_covers,
            physical_cover_row_capacity,
        )
        cover_targets = prepare_task_basis_cover_targets(
            full,
            full.target.complete_rows,
            covers,
            allocation.visits,
        )
        cover_packet = task_basis_cover_encoder_packet(
            cover_targets,
            physical_cover_row_capacity,
        )
        prepared_member_list.append(
            PreparedTaskBasisMember(
                ordinal=allocation.member_ordinal,
                name=allocation.member_name,
                source_case=source_member.source_case,
                source_identities=source_identities,
                prepared=full._replace(encoder=cover_packet),
                cover_targets=cover_targets,
                document_covers=covers,
            )
        )
    prepared_members = tuple(prepared_member_list)
    return PreparedJointTaskBasisAutoencoding(
        members=prepared_members,
        encoder=pack_basis_encoder_packets(
            tuple(member.prepared.encoder for member in prepared_members)
        ),
        policy=policy,
    )


def split_joint_complete_task_basis_rows(
    prepared: PreparedJointTaskBasisAutoencoding,
    reconstruction: PackedBasisRows,
) -> tuple[PackedBasisRows, ...]:
    """Restore complete decoder outputs from source-authored layouts."""

    packets = tuple(member.prepared.encoder for member in prepared.members)
    return tuple(
        slice_complete_packed_basis_rows(
            reconstruction,
            packets,
            local_member_ordinal,
        )
        for local_member_ordinal, _ in enumerate(prepared.members)
    )


def split_joint_selected_task_basis_rows(
    prepared: PreparedJointTaskBasisAutoencoding,
    reconstruction: PackedBasisRows,
) -> tuple[PackedBasisRows, ...]:
    """Restore selected production-autoembedding outputs."""

    packets = tuple(member.prepared.encoder for member in prepared.members)
    return tuple(
        slice_selected_packed_basis_rows(
            reconstruction,
            packets,
            local_member_ordinal,
        )
        for local_member_ordinal, _ in enumerate(prepared.members)
    )


def _joint_complete_task_basis_member_relations(
    prepared: PreparedJointTaskBasisAutoencoding,
    rows: tuple[PackedBasisRows, ...],
) -> tuple[TaskMetricRelation, ...]:
    """Measure complete decoder rows against each member's complete target."""

    return tuple(
        complete_task_basis_metric_relation(
            member.source_case,
            member.prepared,
            member_rows,
        )
        for member, member_rows in zip(
            prepared.members,
            rows,
            strict=True,
        )
    )


def _joint_selected_task_basis_member_relations(
    prepared: PreparedJointTaskBasisAutoencoding,
    rows: tuple[PackedBasisRows, ...],
) -> tuple[TaskMetricRelation, ...]:
    """Measure production autoembedding against selected target rows."""

    return tuple(
        selected_task_basis_metric_relation(
            member.source_case,
            member.prepared,
            member_rows,
        )
        for member, member_rows in zip(
            prepared.members,
            rows,
            strict=True,
        )
    )


def _task_metric_document_table(
    relation: TaskMetricRelation,
) -> TaskMetricTable:
    selected = []
    for table in relation.tables:
        match table.name:
            case "document":
                selected.append(table)
            case _:
                pass
    match tuple(selected):
        case (table,):
            return table
        case malformed:
            raise KeyError(
                f"document metric table is not unique: {malformed!r}"
            )


def _shared_document_metric_columns(
    table: TaskMetricTable,
) -> torch.Tensor:
    positions = torch.tensor(
        tuple(
            table.metric_names.index(name)
            for name in BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES
        ),
        dtype=torch.int64,
        device=table.metric_columns.device,
    )
    return table.metric_columns.index_select(1, positions)


def _joint_task_basis_metric_relation(
    prepared: PreparedJointTaskBasisAutoencoding,
    relations: tuple[TaskMetricRelation, ...],
) -> TaskMetricRelation:
    """Retain member relations and one unweighted joint document population."""

    document_tables = tuple(
        _task_metric_document_table(relation) for relation in relations
    )
    joint_coordinates = torch.cat(
        tuple(
            document.metric_columns.new_tensor(
                tuple(
                    (member.ordinal, source_identity)
                    for source_identity in member.source_identities
                ),
                dtype=torch.int64,
            )
            for member, document in zip(
                prepared.members,
                document_tables,
                strict=True,
            )
        )
    )
    retained_member_tables = tuple(
        f"{member.name}.{table_name}"
        for member, relation in zip(
            prepared.members,
            relations,
            strict=True,
        )
        for table_name in relation.retained_population_tables
    )
    return TaskMetricRelation(
        basis_name="joint_task_basis_sources_v1",
        retained_population_tables=("document",) + retained_member_tables,
        tables=(
            TaskMetricTable(
                name="document",
                axis_names=("source_member_ordinal", "source_identity"),
                axis_coordinates=joint_coordinates,
                metric_names=BASIS_COEFFICIENT_DOCUMENT_METRIC_NAMES,
                metric_columns=torch.cat(
                    tuple(
                        _shared_document_metric_columns(table)
                        for table in document_tables
                    )
                ),
            ),
        )
        + tuple(
            TaskMetricTable(
                name=f"{member.name}.{table.name}",
                axis_names=table.axis_names,
                axis_coordinates=table.axis_coordinates,
                metric_names=table.metric_names,
                metric_columns=table.metric_columns,
            )
            for member, relation in zip(
                prepared.members,
                relations,
                strict=True,
            )
            for table in relation.tables
        ),
    )


def joint_complete_task_basis_metric_relation(
    prepared: PreparedJointTaskBasisAutoencoding,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    """Measure complete decoder output under complete-layout authority."""

    return _joint_task_basis_metric_relation(
        prepared,
        _joint_complete_task_basis_member_relations(
            prepared,
            split_joint_complete_task_basis_rows(prepared, reconstruction),
        ),
    )


def joint_selected_task_basis_metric_relation(
    prepared: PreparedJointTaskBasisAutoencoding,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    """Measure selected production autoembedding without target expansion."""

    return _joint_task_basis_metric_relation(
        prepared,
        _joint_selected_task_basis_member_relations(
            prepared,
            split_joint_selected_task_basis_rows(prepared, reconstruction),
        ),
    )


def task_basis_source_metrics(
    source_case: TaskBasisSourceCase,
    source: object,
) -> Mapping[str, float | int]:
    match source_case:
        case AudioChirpletConfig():
            return audio_chirplet_source_metrics(source)
        case HaarTaskBasisConfig():
            return haar_task_basis_source_metrics(source)
        case MotionChirpletConfig():
            return motion_chirplet_source_metrics(source)
        case PulseEchoConfig():
            return pulse_echo_source_metrics(source)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def _task_basis_metric_relation(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    metric_target_rows: PackedBasisRows,
    metric_target_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    match source_case:
        case AudioChirpletConfig() as basis:
            return audio_chirplet_task_metric_relation(
                basis,
                prepared,
                metric_target_rows,
                metric_target_energy,
                reconstruction,
            )
        case HaarTaskBasisConfig():
            return haar_task_metric_relation(
                prepared,
                metric_target_rows,
                metric_target_energy,
                reconstruction,
            )
        case MotionChirpletConfig() as basis:
            return motion_chirplet_task_metric_relation(
                basis,
                prepared,
                metric_target_rows,
                metric_target_energy,
                reconstruction,
            )
        case PulseEchoConfig() as basis:
            return pulse_echo_task_metric_relation(
                basis,
                prepared,
                metric_target_rows,
                metric_target_energy,
                reconstruction,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def complete_task_basis_metric_relation(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    return _task_basis_metric_relation(
        source_case,
        prepared,
        target.complete_rows,
        target.complete_coefficient_energy,
        reconstruction,
    )


def selected_task_basis_metric_relation(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    return _task_basis_metric_relation(
        source_case,
        prepared,
        target.rows,
        target.retained_coefficient_energy,
        reconstruction,
    )


def task_basis_evaluation_context(
    source_case: TaskBasisSourceCase,
) -> Mapping[str, object]:
    match source_case:
        case AudioChirpletConfig():
            return audio_chirplet_evaluation_context()
        case HaarTaskBasisConfig() as basis:
            return haar_task_basis_evaluation_context(basis)
        case MotionChirpletConfig():
            return motion_chirplet_evaluation_context()
        case PulseEchoConfig():
            return pulse_echo_evaluation_context()
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def model_free_task_basis_relation(
    source_case: TaskBasisSourceCase,
    source: object,
    source_configuration: Mapping[str, object],
    device: torch.device,
    source_identity: int,
):
    match source_case:
        case AudioChirpletConfig() as basis:
            return model_free_audio_chirplet_relation(
                basis,
                source,
                source_configuration,
                device,
                source_identity,
            )
        case HaarTaskBasisConfig():
            return model_free_haar_task_basis_relation(
                source,
                source_configuration,
                device,
                source_identity,
            )
        case MotionChirpletConfig() as basis:
            return model_free_motion_chirplet_relation(
                basis,
                source,
                source_configuration,
                device,
                source_identity,
            )
        case PulseEchoConfig() as basis:
            return model_free_pulse_echo_relation(
                basis,
                source,
                source_configuration,
                device,
                source_identity,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def interpret_task_basis_output(
    source_case: TaskBasisSourceCase,
    evaluation_configuration: Mapping[str, object],
    prepared: PreparedTaskBasisAutoencoding,
    rows: PackedBasisRows,
    decoded_metadata: object,
) -> object:
    match source_case:
        case AudioChirpletConfig():
            return interpret_audio_chirplet_output(
                evaluation_configuration,
                prepared,
                rows,
                decoded_metadata,
            )
        case HaarTaskBasisConfig():
            return interpret_haar_task_basis_output(
                evaluation_configuration,
                prepared,
                rows,
                decoded_metadata,
            )
        case MotionChirpletConfig():
            return interpret_motion_chirplet_output(
                evaluation_configuration,
                prepared,
                rows,
                decoded_metadata,
            )
        case PulseEchoConfig():
            return interpret_pulse_echo_output(
                evaluation_configuration,
                prepared,
                rows,
                decoded_metadata,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def task_basis_secondary_relation(
    source_case: TaskBasisSourceCase,
    interpretation: object,
):
    match source_case:
        case AudioChirpletConfig():
            return audio_chirplet_secondary_relation(interpretation)
        case HaarTaskBasisConfig():
            return haar_task_basis_secondary_relation(interpretation)
        case MotionChirpletConfig():
            return motion_chirplet_secondary_relation(interpretation)
        case PulseEchoConfig():
            return pulse_echo_secondary_relation(interpretation)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def publish_task_basis_evaluation_artifacts(
    source_case: TaskBasisSourceCase,
    device: torch.device,
    prepared: PreparedTaskBasisAutoencoding,
    rows: PackedBasisRows,
    interpretation: object,
    relation: TaskMetricRelation,
    policy: BasisRejectionPolicy,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
):
    match source_case:
        case AudioChirpletConfig():
            return publish_audio_chirplet_evaluation_artifacts(
                device,
                prepared,
                rows,
                interpretation,
                relation,
                policy,
                representative_source_identities,
                configuration,
            )
        case HaarTaskBasisConfig():
            return publish_haar_task_basis_evaluation_artifacts(
                device,
                prepared,
                rows,
                interpretation,
                relation,
                policy,
                representative_source_identities,
                configuration,
            )
        case MotionChirpletConfig():
            return publish_motion_chirplet_evaluation_artifacts(
                device,
                prepared,
                rows,
                interpretation,
                relation,
                policy,
                representative_source_identities,
                configuration,
            )
        case PulseEchoConfig():
            return publish_pulse_echo_evaluation_artifacts(
                device,
                prepared,
                rows,
                interpretation,
                relation,
                policy,
                representative_source_identities,
                configuration,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def consume_task_basis_artifacts(
    source_case: TaskBasisSourceCase,
    arrival: object,
    output_directory: str,
) -> dict[str, object]:
    match source_case:
        case AudioChirpletConfig():
            return consume_audio_chirplet_artifacts(arrival, output_directory)
        case HaarTaskBasisConfig():
            return consume_haar_task_basis_artifacts(arrival, output_directory)
        case MotionChirpletConfig():
            return consume_motion_chirplet_artifacts(arrival, output_directory)
        case PulseEchoConfig():
            return consume_pulse_echo_artifacts(arrival, output_directory)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


__all__ = [
    "consume_task_basis_artifacts",
    "complete_task_basis_metric_relation",
    "interpret_task_basis_output",
    "model_free_task_basis_relation",
    "open_task_basis_source",
    "prepare_joint_task_basis_autoencoding",
    "prepare_task_basis_source_autoencoding",
    "publish_task_basis_evaluation_artifacts",
    "sample_task_basis_source",
    "selected_task_basis_metric_relation",
    "split_joint_complete_task_basis_rows",
    "split_joint_selected_task_basis_rows",
    "task_basis_evaluation_context",
    "joint_complete_task_basis_metric_relation",
    "joint_selected_task_basis_metric_relation",
    "task_basis_secondary_relation",
    "task_basis_source_metrics",
]
