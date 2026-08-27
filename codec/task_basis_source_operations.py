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
    AnalyzedAudioChirpletSource,
    analyze_audio_chirplet_source,
    audio_chirplet_source_metrics,
    open_audio_chirplet_source,
    prepare_analyzed_audio_chirplet_autoencoding,
    sample_audio_chirplet_source,
)
from src.data.audio_chirplet_task_relation import (
    audio_chirplet_task_metric_relation,
)
from src.data.audio_chirplet_types import (
    AudioChirpletConfig,
    PackedAudioChirpletDocuments,
)
from src.data.basis_rows import BasisRejectionPolicy, PackedBasisRows
from src.data.basis_document_covers import (
    coefficient_node_basis_document_covers,
    group_basis_document_covers,
)
from src.data.haar_task_basis import (
    HaarTaskBasisConfig,
    analyze_haar_task_basis_source,
    haar_task_basis_source_metrics,
    haar_task_metric_relation,
    open_haar_task_basis_source,
    prepare_analyzed_haar_task_basis_autoencoding,
    sample_haar_task_basis_source,
)
from src.data.haar_coefficient_types import (
    HaarCoefficientRelation,
    PackedHaarDocuments,
)
from src.data.motion_chirplet_source_documents import (
    AnalyzedMotionChirpletSource,
    MotionChirpletConfig,
    PackedMotionChirpletDocuments,
    analyze_motion_chirplet_source,
    motion_chirplet_source_metrics,
    motion_chirplet_task_metric_relation,
    open_motion_chirplet_source,
    prepare_analyzed_motion_chirplet_autoencoding,
    sample_motion_chirplet_source,
)
from src.data.pulse_echo_source_documents import (
    AnalyzedPulseEchoSource,
    PackedPulseEchoDocuments,
    PulseEchoConfig,
    analyze_pulse_echo_source,
    open_pulse_echo_source,
    prepare_analyzed_pulse_echo_autoencoding,
    pulse_echo_source_metrics,
    pulse_echo_task_metric_relation,
    sample_pulse_echo_source,
)
from src.data.model_tensor_packets import pack_basis_encoder_packets
from src.data.task_basis_source_case import (
    TaskBasisSourceCase,
    TaskBasisSourceMember,
    task_basis_source_case_name,
)
from src.data.task_basis_cover_schedule import (
    BasisDocumentCoverCursor,
    TaskBasisMemberCoverCursors,
)
from src.data.task_basis_cover_execution import (
    prepare_task_basis_cover_targets,
    task_basis_cover_encoder_packet,
)
from src.data.task_basis_types import (
    PreparedJointTaskBasisAutoencoding,
    PreparedTaskBasisAutoencoding,
    PreparedTaskBasisCover,
    RetainedTaskBasisDocument,
    TaskBasisRetainedCoverVisit,
)
from src.data.task_metric_relation import (
    TaskMetricRelation,
    selected_autoembedding_coefficient_relation,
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
    )


def analyze_task_basis_source(
    source_case: TaskBasisSourceCase,
    source: object,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
) -> object:
    match source_case:
        case AudioChirpletConfig() as basis:
            return analyze_audio_chirplet_source(
                source,
                basis,
                model_configuration,
                source_configuration,
                device,
                sample_ids,
            )
        case HaarTaskBasisConfig() as basis:
            return analyze_haar_task_basis_source(
                source,
                basis,
                model_configuration,
                sample_ids,
            )
        case MotionChirpletConfig() as basis:
            return analyze_motion_chirplet_source(
                source,
                basis,
                model_configuration,
                source_configuration,
                device,
                sample_ids,
            )
        case PulseEchoConfig() as basis:
            return analyze_pulse_echo_source(
                source,
                basis,
                model_configuration,
                source_configuration,
                device,
                sample_ids,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def prepare_analyzed_task_basis_source_autoencoding(
    source_case: TaskBasisSourceCase,
    analyzed: object,
    policy: BasisRejectionPolicy,
) -> PreparedTaskBasisAutoencoding:
    match source_case, analyzed:
        case AudioChirpletConfig(), AnalyzedAudioChirpletSource():
            return prepare_analyzed_audio_chirplet_autoencoding(
                analyzed,
                policy,
            )
        case HaarTaskBasisConfig(), HaarCoefficientRelation():
            return prepare_analyzed_haar_task_basis_autoencoding(
                analyzed,
                policy,
            )
        case MotionChirpletConfig(), AnalyzedMotionChirpletSource():
            return prepare_analyzed_motion_chirplet_autoencoding(
                analyzed,
                policy,
            )
        case PulseEchoConfig(), AnalyzedPulseEchoSource():
            return prepare_analyzed_pulse_echo_autoencoding(
                analyzed,
                policy,
            )
        case unsupported:
            raise TypeError(
                f"unsupported analyzed task-basis source case {unsupported!r}"
            )


def retain_joint_task_basis_documents(
    source_members: tuple[TaskBasisSourceMember, ...],
    sources: tuple[object, ...],
    model_configuration: Mapping[str, object],
    device: torch.device,
    cover_cursors: tuple[TaskBasisMemberCoverCursors, ...],
    policy: BasisRejectionPolicy,
    physical_cover_row_capacity: int,
) -> tuple[RetainedTaskBasisDocument, ...]:
    """Prepare each independently sampled logical document exactly once."""

    retained = []
    for member_cursors in cover_cursors:
        source_member = source_members[member_cursors.member_ordinal]
        for lane_ordinal, cursor in enumerate(member_cursors.cursors):
            full = prepare_task_basis_source_autoencoding(
                source_member.source_case,
                sources[member_cursors.member_ordinal],
                model_configuration,
                source_member.source_configuration,
                device,
                (cursor.source_identity,),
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
            retained.append(
                RetainedTaskBasisDocument(
                    document_ordinal=len(retained),
                    member_ordinal=member_cursors.member_ordinal,
                    member_name=member_cursors.member_name,
                    lane_ordinal=lane_ordinal,
                    source_identity=cursor.source_identity,
                    initial_visit_ordinal=cursor.visit_ordinal,
                    source_case=source_member.source_case,
                    prepared=full,
                    document_covers=covers,
                    cover_count=int(
                        covers.document_cover_offsets.diff()[0]
                        .detach()
                        .to("cpu")
                    ),
                )
            )
    return tuple(retained)


def task_basis_retained_cover_visits(
    documents: tuple[RetainedTaskBasisDocument, ...],
) -> tuple[TaskBasisRetainedCoverVisit, ...]:
    """Interleave physical cover ordinals across retained documents."""

    visits = []
    maximum_cover_count = max(
        document.cover_count for document in documents
    )
    for cover_ordinal in range(maximum_cover_count):
        for document in documents:
            match cover_ordinal < document.cover_count:
                case True:
                    visits.append(
                        TaskBasisRetainedCoverVisit(
                            document_ordinal=document.document_ordinal,
                            cover_ordinal=cover_ordinal,
                        )
                    )
                case False:
                    pass
    return tuple(visits)


def prepare_joint_task_basis_cover_tranche(
    documents: tuple[RetainedTaskBasisDocument, ...],
    visits: tuple[TaskBasisRetainedCoverVisit, ...],
    policy: BasisRejectionPolicy,
    physical_cover_row_capacity: int,
) -> PreparedJointTaskBasisAutoencoding:
    """Lower independent covers from retained same-identity authorities."""

    prepared_covers = []
    for visit in visits:
        document = documents[visit.document_ordinal]
        cursor = BasisDocumentCoverCursor(
            source_identity=document.source_identity,
            visit_ordinal=(
                document.initial_visit_ordinal + visit.cover_ordinal
            ),
            cover_ordinal=visit.cover_ordinal,
        )
        cover_targets = prepare_task_basis_cover_targets(
            document.prepared,
            document.prepared.target.complete_rows,
            document.document_covers,
            (cursor,),
        )
        packet = task_basis_cover_encoder_packet(
            cover_targets,
            physical_cover_row_capacity,
        )
        prepared_covers.append(
            PreparedTaskBasisCover(
                document_ordinal=document.document_ordinal,
                member_ordinal=document.member_ordinal,
                member_name=document.member_name,
                lane_ordinal=document.lane_ordinal,
                source_identity=document.source_identity,
                cover_ordinal=visit.cover_ordinal,
                source_case=document.source_case,
                full_prepared=document.prepared,
                cover_targets=cover_targets,
                encoder=packet,
            )
        )
    covers = tuple(prepared_covers)
    return PreparedJointTaskBasisAutoencoding(
        covers=covers,
        encoder=pack_basis_encoder_packets(
            tuple(cover.encoder for cover in covers)
        ),
        policy=policy,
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
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    match source_case:
        case AudioChirpletConfig() as basis:
            return audio_chirplet_task_metric_relation(
                basis,
                prepared,
                conditioning_rows,
                conditioning_energy,
                reconstruction,
            )
        case HaarTaskBasisConfig():
            return haar_task_metric_relation(
                prepared,
                conditioning_rows,
                conditioning_energy,
                reconstruction,
            )
        case MotionChirpletConfig() as basis:
            return motion_chirplet_task_metric_relation(
                basis,
                prepared,
                conditioning_rows,
                conditioning_energy,
                reconstruction,
            )
        case PulseEchoConfig() as basis:
            return pulse_echo_task_metric_relation(
                basis,
                prepared,
                conditioning_rows,
                conditioning_energy,
                reconstruction,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def conditioned_task_basis_metric_relation(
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


def selected_task_basis_autoembedding_metric_relation(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    autoembedding: PackedBasisRows,
) -> TaskMetricRelation:
    """Measure only selected rows through production embed/unembed weights."""

    match source_case, prepared.target:
        case AudioChirpletConfig(), PackedAudioChirpletDocuments() as target:
            source_identities = target.sample_ids
        case HaarTaskBasisConfig(), PackedHaarDocuments() as target:
            source_identities = target.sample_ids
        case MotionChirpletConfig(), PackedMotionChirpletDocuments() as target:
            source_identities = target.source_identities
        case PulseEchoConfig(), PackedPulseEchoDocuments() as target:
            source_identities = target.source_identities
        case unsupported:
            raise TypeError(
                "unsupported selected-autoembedding source relation "
                f"{unsupported!r}"
            )
    return selected_autoembedding_coefficient_relation(
        source_identities,
        prepared.encoder.rows,
        autoembedding,
        basis_name=task_basis_source_case_name(source_case),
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
    geometry: object,
) -> object:
    match source_case:
        case AudioChirpletConfig():
            return interpret_audio_chirplet_output(
                evaluation_configuration,
                prepared,
                rows,
                geometry,
            )
        case HaarTaskBasisConfig():
            return interpret_haar_task_basis_output(
                evaluation_configuration,
                prepared,
                rows,
                geometry,
            )
        case MotionChirpletConfig():
            return interpret_motion_chirplet_output(
                evaluation_configuration,
                prepared,
                rows,
                geometry,
            )
        case PulseEchoConfig():
            return interpret_pulse_echo_output(
                evaluation_configuration,
                prepared,
                rows,
                geometry,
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
    "analyze_task_basis_source",
    "consume_task_basis_artifacts",
    "interpret_task_basis_output",
    "model_free_task_basis_relation",
    "open_task_basis_source",
    "prepare_joint_task_basis_cover_tranche",
    "prepare_analyzed_task_basis_source_autoencoding",
    "prepare_task_basis_source_autoencoding",
    "publish_task_basis_evaluation_artifacts",
    "retain_joint_task_basis_documents",
    "sample_task_basis_source",
    "conditioned_task_basis_metric_relation",
    "selected_task_basis_autoembedding_metric_relation",
    "task_basis_evaluation_context",
    "task_basis_retained_cover_visits",
    "task_basis_secondary_relation",
    "task_basis_source_metrics",
]
