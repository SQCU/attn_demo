"""Named operations over the configured pure-data task-basis source case."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from codec.audio_chirplet_evaluation import (
    audio_chirplet_evaluation_context,
    audio_chirplet_secondary_relation,
    consume_audio_chirplet_artifacts,
    interpret_audio_chirplet_output,
    publish_audio_chirplet_evaluation_artifacts,
)
from codec.haar_task_basis_evaluation import (
    consume_haar_task_basis_artifacts,
    haar_task_basis_evaluation_context,
    haar_task_basis_secondary_relation,
    interpret_haar_task_basis_output,
    publish_haar_task_basis_evaluation_artifacts,
)
from codec.motion_chirplet_evaluation import (
    consume_motion_chirplet_artifacts,
    interpret_motion_chirplet_output,
    motion_chirplet_evaluation_context,
    motion_chirplet_secondary_relation,
    publish_motion_chirplet_evaluation_artifacts,
)
from codec.pulse_echo_evaluation import (
    consume_pulse_echo_artifacts,
    interpret_pulse_echo_output,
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
)
from src.data.header import (
    CoefficientPopulationPreconditioning,
    PackedBasisAutoencoding,
    PackedBasisRows,
    TaskMetricRelation,
    pack_basis_autoencoding_packets,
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
)
from src.data.motion_chirplet_source_documents import (
    AnalyzedMotionChirpletSource,
    MotionChirpletConfig,
    analyze_motion_chirplet_source,
    motion_chirplet_source_metrics,
    motion_chirplet_task_metric_relation,
    open_motion_chirplet_source,
    prepare_analyzed_motion_chirplet_autoencoding,
    sample_motion_chirplet_source,
)
from src.data.pulse_echo_source_documents import (
    AnalyzedPulseEchoSource,
    PulseEchoConfig,
    analyze_pulse_echo_source,
    open_pulse_echo_source,
    prepare_analyzed_pulse_echo_autoencoding,
    pulse_echo_source_metrics,
    pulse_echo_task_metric_relation,
    sample_pulse_echo_source,
)
from src.data.task_basis_source_case import (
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
    UniformCoefficientRowPDFPreparation,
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
    selection_preparation: UniformCoefficientRowPDFPreparation,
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
        selection_preparation,
        coefficient_preconditioning,
    )


def _prepare_task_basis_microbatch_source_groups(
    source_members: tuple[TaskBasisSourceMember, ...],
    sources: Mapping[str, object],
    model_configuration: Mapping[str, object],
    device: torch.device,
    selections: tuple[TaskBasisMicrobatchSelection, ...],
    selection_preparation: UniformCoefficientRowPDFPreparation,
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
                selection_preparation,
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
    selection_preparation: UniformCoefficientRowPDFPreparation,
) -> PreparedTaskBasisMicrobatch:
    """Lower one heterogeneous ragged physical microbatch in one data call."""

    prepared_groups = _prepare_task_basis_microbatch_source_groups(
        source_members,
        sources,
        model_configuration,
        device,
        selections,
        selection_preparation,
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
    selection_preparation: UniformCoefficientRowPDFPreparation,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    match source_case, analyzed:
        case AudioChirpletConfig(), AnalyzedAudioChirpletSource():
            return prepare_analyzed_audio_chirplet_autoencoding(
                analyzed,
                selection_preparation,
                coefficient_preconditioning,
            )
        case HaarTaskBasisConfig(), HaarCoefficientRelation():
            return prepare_analyzed_haar_task_basis_autoencoding(
                analyzed,
                selection_preparation,
                coefficient_preconditioning,
            )
        case MotionChirpletConfig(), AnalyzedMotionChirpletSource():
            return prepare_analyzed_motion_chirplet_autoencoding(
                analyzed,
                selection_preparation,
                coefficient_preconditioning,
            )
        case PulseEchoConfig(), AnalyzedPulseEchoSource():
            return prepare_analyzed_pulse_echo_autoencoding(
                analyzed,
                selection_preparation,
                coefficient_preconditioning,
            )
        case unsupported:
            raise TypeError(
                f"unsupported analyzed task-basis source case {unsupported!r}"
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
) -> TaskMetricRelation:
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
    selection_preparation: UniformCoefficientRowPDFPreparation,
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
                selection_preparation,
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
                selection_preparation,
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
                selection_preparation,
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
                selection_preparation,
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
