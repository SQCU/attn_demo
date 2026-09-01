"""Named operations over the configured pure-data task-basis source case."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from codec.audio_chirplet_evaluation import (
    interpret_audio_chirplet_output,
    publish_audio_chirplet_evaluation_artifacts,
)
from codec.haar_task_basis_evaluation import (
    interpret_haar_task_basis_output,
    publish_haar_task_basis_evaluation_artifacts,
)
from codec.motion_chirplet_evaluation import (
    interpret_motion_chirplet_output,
    publish_motion_chirplet_evaluation_artifacts,
)
from codec.pulse_echo_evaluation import (
    interpret_pulse_echo_output,
    publish_pulse_echo_evaluation_artifacts,
)
from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.audio_chirplet_autoencoding import (
    analyze_audio_chirplet_source,
    audio_chirplet_coefficient_row_boundary,
    audio_chirplet_source_metrics,
    open_audio_chirplet_source,
)
from src.data.audio_chirplet_rate_authority import AudioChirpletSourceEvidence
from src.data.audio_chirplet_task_relation import (
    audio_chirplet_task_metric_relation,
)
from src.data.audio_chirplet_types import (
    AudioChirpletConfig,
)
from src.data.header import (
    AnalyzedTaskBasisSource,
    CoefficientPopulationPreconditioning,
    CoefficientRowPDFSelection,
    PackedBasisAutoencoding,
    PackedBasisRows,
    TaskMetricRelation,
    complete_task_basis_rows,
    bind_configured_coefficient_preconditioning,
    document_coefficient_row_budgets,
    epsilon_rate_observation_metric_table,
    pack_basis_autoencoding_packets,
    realized_coefficient_selection_metric_table,
    realize_task_basis_documents,
    task_basis_encoder_packet,
    uniform_complete_coefficient_row_pdf,
)
from src.data.task_basis_microbatch_sampling import (
    TaskBasisMicrobatchSelection,
    task_basis_microbatch_source_groups,
)
from src.data.haar_task_basis import (
    HaarTaskBasisConfig,
    analyze_haar_task_basis_source,
    haar_coefficient_row_boundary,
    haar_task_metric_relation,
    open_haar_task_basis_source,
)
from src.data.haar_coefficient_types import HaarTaskBasisSourceEvidence
from src.data.motion_chirplet_source_documents import (
    MotionChirpletConfig,
    PackedMotionFields,
    analyze_motion_chirplet_source,
    motion_chirplet_task_metric_relation,
    open_motion_chirplet_source,
)
from src.data.finite_product_chirplet_documents import (
    FiniteProductChirpletTaskSourceEvidence,
    finite_product_chirplet_coefficient_row_boundary,
)
from src.data.pulse_echo_source_documents import (
    PackedPulseEchoFields,
    PulseEchoConfig,
    analyze_pulse_echo_source,
    open_pulse_echo_source,
    pulse_echo_task_metric_relation,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceCase,
    TaskBasisSourceMember,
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
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) -> object:
    operands = {
        "dataset_configuration": dataset_configuration,
        "source_configuration": source_configuration,
        "device": device,
    }
    match source_case:
        case AudioChirpletConfig():
            return open_audio_chirplet_source(
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
            )
        case HaarTaskBasisConfig():
            return open_haar_task_basis_source(**operands)
        case MotionChirpletConfig():
            return open_motion_chirplet_source(**operands)
        case PulseEchoConfig():
            return open_pulse_echo_source(**operands)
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
    selection_replay_seed: int,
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
        selection_replay_seed,
        coefficient_preconditioning,
    )


def _prepare_task_basis_microbatch_source_groups(
    source_members: tuple[TaskBasisSourceMember, ...],
    sources: Mapping[str, object],
    model_configuration: Mapping[str, object],
    device: torch.device,
    selections: tuple[TaskBasisMicrobatchSelection, ...],
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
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
                selection_replay_seed,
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
    selection_replay_seed: int,
) -> PreparedTaskBasisMicrobatch:
    """Lower one heterogeneous ragged physical microbatch in one data call."""

    prepared_groups = _prepare_task_basis_microbatch_source_groups(
        source_members,
        sources,
        model_configuration,
        device,
        selections,
        selection_preparation,
        selection_replay_seed,
    )
    return PreparedTaskBasisMicrobatch(
        autoencoding=pack_basis_autoencoding_packets(
            tuple(
                PackedBasisAutoencoding(
                    complete_rows=complete_task_basis_rows(
                        group.prepared.target.complete
                    ),
                    encoder=group.prepared.encoder,
                )
                for group in prepared_groups
            )
        ),
        document_member_names=tuple(
            group.member_name
            for group in prepared_groups
            for _ in range(
                group.prepared.encoder.rows.layout.document_offsets.shape[0]
                - 1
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
) -> AnalyzedTaskBasisSource:
    operands = (
        source,
        source_case,
        model_configuration,
        sample_ids,
    )
    match source_case:
        case AudioChirpletConfig():
            return analyze_audio_chirplet_source(
                source,
                source_case,
                model_configuration,
                source_configuration,
                device,
                sample_ids,
            )
        case HaarTaskBasisConfig():
            return analyze_haar_task_basis_source(*operands)
        case MotionChirpletConfig():
            return analyze_motion_chirplet_source(*operands)
        case PulseEchoConfig():
            return analyze_pulse_echo_source(*operands)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def prepare_analyzed_task_basis_source_autoencoding(
    source_case: TaskBasisSourceCase,
    analyzed: AnalyzedTaskBasisSource,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    match analyzed:
        case AnalyzedTaskBasisSource(
            complete=complete_documents,
            source_reference=source_reference,
        ):
            pass
        case unsupported:
            raise TypeError(
                f"unsupported analyzed task-basis source {unsupported!r}"
            )
    complete_rows = complete_task_basis_rows(complete_documents)
    match source_case, source_reference:
        case AudioChirpletConfig(), AudioChirpletSourceEvidence():
            boundary = audio_chirplet_coefficient_row_boundary(
                complete_rows
            )
        case HaarTaskBasisConfig(), HaarTaskBasisSourceEvidence():
            boundary = haar_coefficient_row_boundary(complete_rows)
        case MotionChirpletConfig(), FiniteProductChirpletTaskSourceEvidence(
                fields=PackedMotionFields()
        ):
            boundary = finite_product_chirplet_coefficient_row_boundary(
                complete_rows
            )
        case PulseEchoConfig(), FiniteProductChirpletTaskSourceEvidence(
                fields=PackedPulseEchoFields()
        ):
            boundary = finite_product_chirplet_coefficient_row_boundary(
                complete_rows
            )
        case unsupported:
            raise TypeError(
                f"unsupported analyzed task-basis source case {unsupported!r}"
            )

    source_identities = _task_basis_source_identities(
        source_case,
        source_reference,
    )
    budgets = document_coefficient_row_budgets(
        source_identities,
        selection_preparation.coefficient_row_budget,
        replay_seed=selection_replay_seed,
        device=complete_documents.values.device,
    )
    match (
        selection_preparation.complete_coefficient_pdf_producer,
        source_case,
        source_reference,
    ):
        case "uniform_complete_coefficient_rows_v1", _, _:
            complete_coefficient_pdf = (
                uniform_complete_coefficient_row_pdf(
                    complete_documents.layout.prepared.rows
                )
            )
        case (
            "opus_rate_telescope_complete_coefficient_rows_v1",
            AudioChirpletConfig(),
            AudioChirpletSourceEvidence(donor_evidence=donor_evidence),
        ):
            complete_coefficient_pdf = (
                donor_evidence.complete_coefficient_pdf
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
        replay_seed=selection_replay_seed,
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
                complete_documents.values,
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
        case HaarTaskBasisConfig() | MotionChirpletConfig() | PulseEchoConfig():
            return {}
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def _task_basis_source_identities(
    source_case: TaskBasisSourceCase,
    source_reference: object,
) -> torch.Tensor:
    """Project source identities through the one evidence-case match."""

    match source_case, source_reference:
        case AudioChirpletConfig(), AudioChirpletSourceEvidence(
            analysis=analysis
        ):
            return analysis.sample_ids
        case HaarTaskBasisConfig(), HaarTaskBasisSourceEvidence(
            sample_ids=sample_ids
        ):
            return sample_ids
        case MotionChirpletConfig(), FiniteProductChirpletTaskSourceEvidence(
            fields=PackedMotionFields(source_identities=source_identities)
        ):
            return source_identities
        case PulseEchoConfig(), FiniteProductChirpletTaskSourceEvidence(
            fields=PackedPulseEchoFields(source_identities=source_identities)
        ):
            return source_identities
        case unsupported:
            raise TypeError(
                f"task source evidence is malformed {unsupported!r}"
            )


def conditioned_task_basis_metric_relation(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    conditioning_rows = target.rows
    conditioning_energy = target.retained_coefficient_energy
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

    source_identities = _task_basis_source_identities(
        source_case,
        prepared.source_reference,
    )
    selection_rate = prepared.selection_rate
    return measured._replace(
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


def task_basis_evaluation_context(
    source_case: TaskBasisSourceCase,
) -> Mapping[str, object]:
    match source_case:
        case AudioChirpletConfig():
            return {
                "secondary_interpretation": (
                    "source_assigned_canonical_dual_audio_chirplet_"
                    "synthesis_v2"
                ),
                "presentation": (
                    "sampled_waveform_amplitude_after_source_assigned_"
                    "chirplet_canonical_dual"
                ),
            }
        case HaarTaskBasisConfig():
            return {
                "secondary_interpretation": (
                    "orthonormal_haar_2d_inverse_synthesis_raster_amplitude"
                ),
                "presentation": (
                    "raster_amplitude_after_orthonormal_haar_2d_"
                    "inverse_synthesis"
                ),
                "transform": "haar",
            }
        case MotionChirpletConfig():
            return {
                "secondary_interpretation": (
                    "finite_product_motion_chirplet_exact_dual_"
                    "chromatic_field"
                ),
                "presentation": "chromatic_motion_field",
            }
        case PulseEchoConfig():
            return {
                "secondary_interpretation": (
                    "finite_product_pulse_echo_chirplet_exact_dual_"
                    "receiver_field"
                ),
                "presentation": (
                    "slow_time_range_beam_maximum_projection_phase_"
                    "false_color"
                ),
            }
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def interpret_task_basis_output(
    source_case: TaskBasisSourceCase,
    evaluation_configuration: Mapping[str, object],
    prepared: PreparedTaskBasisAutoencoding,
    rows: PackedBasisRows,
    geometry: object,
) -> TaskBasisInterpretation:
    match source_case:
        case AudioChirpletConfig():
            return interpret_audio_chirplet_output(
                evaluation_configuration,
                prepared,
                rows,
                geometry,
            )
        case HaarTaskBasisConfig():
            return interpret_haar_task_basis_output(prepared, rows, geometry)
        case MotionChirpletConfig():
            return interpret_motion_chirplet_output(prepared, rows, geometry)
        case PulseEchoConfig():
            return interpret_pulse_echo_output(prepared, rows, geometry)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def publish_task_basis_evaluation_artifacts(
    source_case: TaskBasisSourceCase,
    device: torch.device,
    interpretation: TaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
):
    operands = (
        device,
        interpretation,
        relation,
        selection_preparation,
        selection_replay_seed,
        representative_source_identities,
        configuration,
    )
    match source_case:
        case AudioChirpletConfig():
            return publish_audio_chirplet_evaluation_artifacts(*operands)
        case HaarTaskBasisConfig():
            return publish_haar_task_basis_evaluation_artifacts(*operands)
        case MotionChirpletConfig():
            return publish_motion_chirplet_evaluation_artifacts(*operands)
        case PulseEchoConfig():
            return publish_pulse_echo_evaluation_artifacts(*operands)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


__all__ = [
    "analyze_task_basis_source",
    "interpret_task_basis_output",
    "open_task_basis_source",
    "prepare_analyzed_task_basis_source_autoencoding",
    "prepare_task_basis_autoencoding_microbatch",
    "publish_task_basis_evaluation_artifacts",
    "conditioned_task_basis_metric_relation",
    "task_basis_evaluation_context",
    "task_basis_source_metrics",
]
