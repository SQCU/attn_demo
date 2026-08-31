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
    audio_chirplet_coefficient_row_boundary,
    audio_chirplet_source_metrics,
    open_audio_chirplet_source,
    sample_audio_chirplet_source,
)
from src.data.audio_chirplet_rate_authority import AudioChirpletSourceEvidence
from src.data.audio_chirplet_task_relation import (
    audio_chirplet_task_metric_relation,
)
from src.data.audio_chirplet_types import (
    AudioChirpletConfig,
)
from src.data.header import (
    CoefficientPopulationPreconditioning,
    CoefficientRowPDFSelection,
    PackedBasisAutoencoding,
    PackedBasisRows,
    TaskMetricRelation,
    bind_configured_coefficient_preconditioning,
    document_coefficient_row_budgets,
    epsilon_rate_observation_metric_table,
    pack_basis_autoencoding_packets,
    realized_coefficient_selection_metric_table,
    realize_task_basis_documents,
    task_basis_encoder_packet,
    uniform_complete_coefficient_row_pdf,
)
from src.data.haar_task_basis import (
    HaarTaskBasisConfig,
    analyze_haar_task_basis_source,
    haar_coefficient_row_boundary,
    haar_task_basis_source_metrics,
    haar_task_metric_relation,
    open_haar_task_basis_source,
    sample_haar_task_basis_source,
)
from src.data.haar_coefficient_types import (
    AnalyzedHaarTaskBasisSource,
    HaarTaskBasisSourceEvidence,
)
from src.data.motion_chirplet_source_documents import (
    AnalyzedMotionChirpletSource,
    MotionChirpletConfig,
    MotionChirpletSourceEvidence,
    analyze_motion_chirplet_source,
    motion_chirplet_source_metrics,
    motion_chirplet_task_metric_relation,
    open_motion_chirplet_source,
    sample_motion_chirplet_source,
)
from src.data.finite_product_chirplet_documents import (
    finite_product_chirplet_coefficient_row_boundary,
)
from src.data.pulse_echo_source_documents import (
    AnalyzedPulseEchoSource,
    PulseEchoConfig,
    PulseEchoSourceEvidence,
    analyze_pulse_echo_source,
    open_pulse_echo_source,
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
    CoefficientRowSelectionPreparation,
    PreparedTaskBasisAutoencoding,
    PreparedTaskBasisMicrobatch,
    PreparedTaskBasisSourceGroup,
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
    selection_preparation: CoefficientRowSelectionPreparation,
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
    selection_preparation: CoefficientRowSelectionPreparation,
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
    selection_preparation: CoefficientRowSelectionPreparation,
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
                    complete_rows=group.prepared.target.complete.rows,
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
    selection_preparation: CoefficientRowSelectionPreparation,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    match source_case, analyzed:
        case AudioChirpletConfig(), AnalyzedAudioChirpletSource():
            complete_documents = analyzed.complete
            source_identities = analyzed.evidence.sample_ids
            boundary = audio_chirplet_coefficient_row_boundary(
                complete_documents.rows
            )
            source_reference = AudioChirpletSourceEvidence(
                source_clips=analyzed.source_clips,
                donor_evidence=analyzed.donor_evidence,
                analysis=analyzed.evidence,
            )
        case HaarTaskBasisConfig(), AnalyzedHaarTaskBasisSource():
            complete_documents = analyzed.complete
            source_identities = analyzed.evidence.sample_ids
            boundary = haar_coefficient_row_boundary(complete_documents.rows)
            source_reference = analyzed.evidence
        case MotionChirpletConfig(), AnalyzedMotionChirpletSource():
            complete_documents = analyzed.task_basis.complete
            source_identities = analyzed.fields.source_identities
            boundary = finite_product_chirplet_coefficient_row_boundary(
                complete_documents.rows
            )
            source_reference = MotionChirpletSourceEvidence(
                fields=analyzed.fields,
                chirplet=analyzed.task_basis.source_evidence,
            )
        case PulseEchoConfig(), AnalyzedPulseEchoSource():
            complete_documents = analyzed.task_basis.complete
            source_identities = analyzed.fields.source_identities
            boundary = finite_product_chirplet_coefficient_row_boundary(
                complete_documents.rows
            )
            source_reference = PulseEchoSourceEvidence(
                fields=analyzed.fields,
                chirplet=analyzed.task_basis.source_evidence,
            )
        case unsupported:
            raise TypeError(
                f"unsupported analyzed task-basis source case {unsupported!r}"
            )

    budgets = document_coefficient_row_budgets(
        source_identities,
        selection_preparation.coefficient_row_budget,
        replay_seed=selection_preparation.replay_seed,
        device=complete_documents.rows.values.device,
    )
    match (
        selection_preparation.complete_coefficient_pdf_producer,
        source_case,
        analyzed,
    ):
        case "uniform_complete_coefficient_rows_v1", _, _:
            complete_coefficient_pdf = (
                uniform_complete_coefficient_row_pdf(complete_documents)
            )
        case (
            "opus_rate_telescope_complete_coefficient_rows_v1",
            AudioChirpletConfig(),
            AnalyzedAudioChirpletSource(),
        ):
            complete_coefficient_pdf = (
                analyzed.donor_evidence.complete_coefficient_pdf
            )
        case unsupported:
            raise TypeError(
                "unsupported complete coefficient-row PDF producer and "
                f"source relation {unsupported!r}"
            )
    target, selection_rate = realize_task_basis_documents(
        complete_documents,
        CoefficientRowPDFSelection(
            coefficient_row_budget=budgets,
            complete_coefficient_pdf=complete_coefficient_pdf,
        ),
        source_identities,
        replay_seed=selection_preparation.replay_seed,
    )
    return PreparedTaskBasisAutoencoding(
        source_reference=source_reference,
        target=target,
        selection_rate=selection_rate,
        encoder=task_basis_encoder_packet(
            target,
            selection_rate.rate_observations,
            bind_configured_coefficient_preconditioning(
                coefficient_preconditioning,
                boundary,
                complete_documents.rows.values,
            ),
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
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    match source_case:
        case AudioChirpletConfig() as basis:
            measured = audio_chirplet_task_metric_relation(
                basis,
                prepared,
                conditioning_rows,
                conditioning_energy,
                reconstruction,
            )
        case HaarTaskBasisConfig():
            measured = haar_task_metric_relation(
                prepared,
                conditioning_rows,
                conditioning_energy,
                reconstruction,
            )
        case MotionChirpletConfig() as basis:
            measured = motion_chirplet_task_metric_relation(
                basis,
                prepared,
                conditioning_rows,
                conditioning_energy,
                reconstruction,
            )
        case PulseEchoConfig() as basis:
            measured = pulse_echo_task_metric_relation(
                basis,
                prepared,
                conditioning_rows,
                conditioning_energy,
                reconstruction,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")

    match source_case, prepared.source_reference:
        case AudioChirpletConfig(), AudioChirpletSourceEvidence() as evidence:
            source_identities = evidence.analysis.sample_ids
        case HaarTaskBasisConfig(), HaarTaskBasisSourceEvidence() as evidence:
            source_identities = evidence.sample_ids
        case MotionChirpletConfig(), MotionChirpletSourceEvidence(
            fields=fields
        ):
            source_identities = fields.source_identities
        case PulseEchoConfig(), PulseEchoSourceEvidence(fields=fields):
            source_identities = fields.source_identities
        case unsupported:
            raise TypeError(
                f"task metric source evidence is malformed {unsupported!r}"
            )
    selection_rate = prepared.selection_rate
    return TaskMetricRelation(
        basis_name=measured.basis_name,
        retained_population_tables=measured.retained_population_tables,
        tables=(
            *measured.tables,
            realized_coefficient_selection_metric_table(
                source_identities,
                selection_rate,
            ),
            epsilon_rate_observation_metric_table(
                source_identities,
                selection_rate,
            ),
        ),
    )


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
    selection_preparation: CoefficientRowSelectionPreparation,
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
