"""Named operations over the configured pure-data task-basis source case."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from codec.audio_chirplet_evaluation import (
    interpret_audio_chirplet_output,
    publish_audio_chirplet_evaluation_artifacts,
)
from codec.haar_task_basis_evaluation import (
    interpret_haar_task_basis_output,
    publish_haar_task_basis_evaluation_artifacts,
)
from codec.finite_product_field_evaluation import (
    finite_product_field_evaluation_context,
    interpret_finite_product_field_output,
    publish_finite_product_field_evaluation_artifacts,
)
from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.audio_chirplet_autoencoding import (
    analyze_audio_chirplet_source,
    audio_chirplet_coefficient_row_boundary,
    open_audio_chirplet_source,
    realize_audio_chirplet_complete_coefficient_pdf,
)
from src.data.audio_chirplet_rate_authority import (
    AudioChirpletSourceEvidence,
)
from src.data.audio_chirplet_task_relation import (
    audio_chirplet_task_metric_relation,
)
from src.data.audio_chirplet_relation import (
    audio_chirplet_positions_by_packed_ordinal,
    normalized_audio_chirplet_metric_coordinates,
)
from src.data.audio_chirplet_types import (
    AudioChirpletConfig,
)
from src.data.header import (
    AnalyzedTaskBasisSource,
    CoefficientPopulationPreconditioning,
    CoefficientRowSelectionPreparation,
    CoefficientRowPDFSelection,
    PackedBasisLayout,
    PackedBasisAutoencoding,
    PackedBasisRows,
    PackedSampledFieldSourceEvidence,
    PreparedTaskBasisAutoencoding,
    PreparedTaskBasisMicrobatch,
    TaskBasisMicrobatchSelection,
    TaskMetricRelation,
    TaskBasisCoefficientMetricAccumulator,
    TaskBasisCoefficientMetricSummary,
    accumulate_task_basis_coefficient_metric_cover_,
    allocate_task_basis_coefficient_metric_accumulator,
    basis_coefficient_metric_cover_from_layout,
    complete_task_basis_rows,
    bind_configured_coefficient_preconditioning,
    document_coefficient_row_budgets,
    epsilon_rate_observation_metric_table,
    finalize_task_basis_coefficient_metric_accumulator,
    haar_synthesis_geometry,
    pack_basis_autoencoding_packets,
    realized_coefficient_selection_metric_table,
    recovered_audio_chirplet_functional,
    materialize_selected_task_basis_documents,
    select_coefficient_row_pdf_budget,
    task_basis_encoder_packet,
    task_basis_microbatch_source_groups,
    uniform_complete_coefficient_row_pdf,
)
from src.data.haar_task_basis import (
    HaarTaskBasisConfig,
    analyze_haar_task_basis_source,
    haar_coefficient_row_boundary,
    haar_task_metric_relation,
    open_haar_task_basis_source,
)
from src.data.motion_chirplet_source_documents import (
    MotionChirpletConfig,
    materialize_motion_chirplet_source,
    motion_chirplet_task_metric_relation,
    open_motion_chirplet_source,
    plan_motion_chirplet_source,
)
from src.data.finite_product_chirplet_documents import (
    finite_product_chirplet_coefficient_row_boundary,
)
from src.data.finite_product_chirplet_relation import (
    finite_product_chirplet_metric_coordinate_scales,
)
from src.data.pulse_echo_source_documents import (
    PulseEchoConfig,
    materialize_pulse_echo_source,
    open_pulse_echo_source,
    plan_pulse_echo_source,
    pulse_echo_task_metric_relation,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceCase,
    TaskBasisSourceMember,
    task_basis_source_member_by_name,
)


def open_task_basis_source(
    source_case: TaskBasisSourceCase,
    *,
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) -> object:
    source_operands = {
        "dataset_configuration": dataset_configuration,
        "source_configuration": source_configuration,
    }
    match source_case:
        case AudioChirpletConfig():
            return open_audio_chirplet_source(
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
            )
        case HaarTaskBasisConfig():
            return open_haar_task_basis_source(
                **source_operands,
                device=device,
            )
        case MotionChirpletConfig():
            return open_motion_chirplet_source(**source_operands)
        case PulseEchoConfig():
            return open_pulse_echo_source(**source_operands)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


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

    autoencoding_packets = []
    document_member_names = []
    for group in task_basis_microbatch_source_groups(selections):
        member = task_basis_source_member_by_name(
            source_members,
            group.member_name,
        )
        analyzed = analyze_task_basis_source(
            member.source_case,
            sources[member.name],
            model_configuration,
            member.source_configuration,
            selection_preparation.complete_coefficient_pdf_producer,
            device,
            group.source_identities,
        )
        prepared = prepare_analyzed_task_basis_source_autoencoding(
            member.source_case,
            analyzed,
            selection_preparation,
            selection_replay_seed,
            member.coefficient_preconditioning,
        )
        autoencoding_packets.append(
            PackedBasisAutoencoding(
                complete_task_basis_rows(prepared.target.complete).values,
                prepared.encoder,
            )
        )
        document_member_names.extend(
            member.name
            for _ in range(
                prepared.encoder.rows.layout.document_offsets.shape[0] - 1
            )
        )
    return PreparedTaskBasisMicrobatch(
        pack_basis_autoencoding_packets(tuple(autoencoding_packets)),
        tuple(document_member_names),
    )


def analyze_task_basis_source(
    source_case: TaskBasisSourceCase,
    source: object,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    complete_coefficient_pdf_producer: str,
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
                complete_coefficient_pdf_producer,
                device,
                sample_ids,
            )
        case HaarTaskBasisConfig():
            return analyze_haar_task_basis_source(*operands)
        case MotionChirpletConfig():
            return materialize_motion_chirplet_source(
                plan_motion_chirplet_source(*operands, device),
                device,
            )
        case PulseEchoConfig():
            return materialize_pulse_echo_source(
                source,
                plan_pulse_echo_source(*operands, device),
                device,
            )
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
    del analyzed
    complete_rows = complete_task_basis_rows(complete_documents)
    match source_case, source_reference:
        case AudioChirpletConfig(), AudioChirpletSourceEvidence():
            boundary = audio_chirplet_coefficient_row_boundary(
                complete_rows
            )
        case HaarTaskBasisConfig(), torch.Tensor():
            boundary = haar_coefficient_row_boundary(complete_rows)
        case MotionChirpletConfig(), PackedSampledFieldSourceEvidence():
            boundary = finite_product_chirplet_coefficient_row_boundary(
                complete_rows
            )
        case PulseEchoConfig(), PackedSampledFieldSourceEvidence():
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
            AudioChirpletConfig() as chirplet,
            AudioChirpletSourceEvidence() as audio_source_evidence,
        ):
            (
                complete_coefficient_pdf,
                source_reference,
            ) = realize_audio_chirplet_complete_coefficient_pdf(
                audio_source_evidence,
                complete_documents,
                chirplet,
            )
        case unsupported:
            raise TypeError(
                "unsupported complete coefficient-row PDF producer and "
                f"source relation {unsupported!r}"
            )
    selection = CoefficientRowPDFSelection(
        coefficient_row_budget=budgets,
        complete_coefficient_pdf=complete_coefficient_pdf,
    )
    selected_layout = select_coefficient_row_pdf_budget(
        complete_documents.layout,
        selection,
        source_identities,
        replay_seed=selection_replay_seed,
    )
    target, selection_rate = materialize_selected_task_basis_documents(
        complete_documents,
        selected_layout,
        selection.coefficient_row_budget,
    )
    del complete_coefficient_pdf, selection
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
                complete_documents.values.device,
            ),
        ),
    )


def _task_basis_source_identities(
    source_case: TaskBasisSourceCase,
    source_reference: object,
) -> torch.Tensor:
    """Project source identities through the one evidence-case match."""

    match source_case, source_reference:
        case AudioChirpletConfig(), AudioChirpletSourceEvidence(
            source_clips=source_clips
        ):
            return source_clips.sample_ids
        case HaarTaskBasisConfig(), torch.Tensor() as source_identities:
            return source_identities
        case MotionChirpletConfig(), PackedSampledFieldSourceEvidence(
            source_identities=source_identities
        ):
            return source_identities
        case PulseEchoConfig(), PackedSampledFieldSourceEvidence(
            source_identities=source_identities
        ):
            return source_identities
        case unsupported:
            raise TypeError(
                f"task source evidence is malformed {unsupported!r}"
            )


class ConditionedTaskBasisMetricAccumulator(NamedTuple):
    """Compact common metric state plus source-owned coordinate operands."""

    coefficient: TaskBasisCoefficientMetricAccumulator
    coordinate_names: tuple[str, ...]
    coordinate_operands: object


def allocate_conditioned_task_basis_metric_accumulator(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
) -> ConditionedTaskBasisMetricAccumulator:
    """Allocate one common accumulator through the selected source case."""

    target = prepared.target
    complete_rows = complete_task_basis_rows(target.complete)
    document_count = complete_rows.layout.document_offsets.shape[0] - 1
    match source_case, prepared.source_reference:
        case AudioChirpletConfig(), AudioChirpletSourceEvidence():
            functional = recovered_audio_chirplet_functional(target.geometry)
            coordinate_names = (
                "window_family",
                "time",
                "signed_frequency",
                "chirp_rate",
            )
            coordinate_operands = (
                functional,
                audio_chirplet_positions_by_packed_ordinal(
                    functional.window_document_offsets,
                    functional.window_family_ordinals,
                ),
                audio_chirplet_positions_by_packed_ordinal(
                    functional.chirp_rate_document_offsets,
                    functional.chirp_rate_ordinals,
                ),
            )
            active_scalar_counts = functional.channel_counts * 2
        case HaarTaskBasisConfig(), torch.Tensor():
            geometry = haar_synthesis_geometry(target.geometry)
            coordinate_names = (
                "basis_round",
                "row",
                "column",
                "orientation",
            )
            coordinate_operands = torch.stack(
                (
                    geometry.levels.clamp_min(1),
                    geometry.heights.clamp_min(1),
                    geometry.widths.clamp_min(1),
                    torch.full_like(geometry.levels, 3),
                ),
                dim=1,
            )
            active_scalar_counts = geometry.channel_counts
        case MotionChirpletConfig(), PackedSampledFieldSourceEvidence() as fields:
            coordinate_names = (
                "block_ordinal",
                "time_frequency",
                "vertical_frequency",
                "horizontal_frequency",
                "time_chirp_rate_q16",
                "vertical_chirp_rate_q16",
                "horizontal_chirp_rate_q16",
            )
            coordinate_operands = (
                finite_product_chirplet_metric_coordinate_scales(
                    complete_rows,
                    document_count,
                )
            )
            active_scalar_counts = fields.samples.geometry.runtime_scalar_counts * 2
        case PulseEchoConfig(), PackedSampledFieldSourceEvidence() as fields:
            coordinate_names = (
                "block_ordinal",
                "slow_frequency",
                "fast_frequency",
                "elevation_frequency",
                "azimuth_frequency",
                "slow_chirp_rate_q16",
                "fast_chirp_rate_q16",
                "elevation_chirp_rate_q16",
                "azimuth_chirp_rate_q16",
            )
            coordinate_operands = (
                finite_product_chirplet_metric_coordinate_scales(
                    complete_rows,
                    document_count,
                )
            )
            active_scalar_counts = fields.samples.geometry.runtime_scalar_counts * 2
        case unsupported:
            raise TypeError(
                f"unsupported task-basis metric source case {unsupported!r}"
            )
    return ConditionedTaskBasisMetricAccumulator(
        allocate_task_basis_coefficient_metric_accumulator(
            target,
            target.rows,
            target.retained_coefficient_energy,
            prepared.encoder.complete_layout,
            active_scalar_counts,
            coordinate_count=len(coordinate_names),
        ),
        coordinate_names,
        coordinate_operands,
    )


def accumulate_conditioned_task_basis_metric_span_(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    accumulator: ConditionedTaskBasisMetricAccumulator,
    reconstruction_values: torch.Tensor,
    reconstruction_layout: PackedBasisLayout,
) -> None:
    """Fold one decoder-owned row span into the common task metric state."""

    cover = basis_coefficient_metric_cover_from_layout(
        complete_task_basis_rows(prepared.target.complete),
        reconstruction_values,
        reconstruction_layout,
    )
    match source_case, accumulator.coordinate_operands:
        case AudioChirpletConfig(), (functional, window_positions, rate_positions):
            normalized_coordinates = normalized_audio_chirplet_metric_coordinates(
                functional,
                window_positions,
                rate_positions,
                cover.document_ids,
                cover.addresses,
            )
        case (
            HaarTaskBasisConfig() | MotionChirpletConfig() | PulseEchoConfig(),
            torch.Tensor() as scales,
        ):
            normalized_coordinates = cover.addresses.to(torch.float64) / (
                scales.index_select(0, cover.document_ids).to(torch.float64)
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis metric coordinate operands {unsupported!r}"
            )
    accumulate_task_basis_coefficient_metric_cover_(
        accumulator.coefficient,
        cover,
        normalized_coordinates,
    )


def finalize_conditioned_task_basis_metric_accumulator(
    accumulator: ConditionedTaskBasisMetricAccumulator,
) -> TaskBasisCoefficientMetricSummary:
    """Finalize common metrics after the decoder's disjoint span sweep."""

    return finalize_task_basis_coefficient_metric_accumulator(
        accumulator.coefficient,
        accumulator.coordinate_names,
    )


def conditioned_task_basis_metric_relation(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    summary: TaskBasisCoefficientMetricSummary,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    conditioning_energy = target.retained_coefficient_energy
    match source_case:
        case AudioChirpletConfig():
            measured = audio_chirplet_task_metric_relation(
                prepared,
                conditioning_energy,
                summary,
                reconstruction,
            )
        case HaarTaskBasisConfig():
            measured = haar_task_metric_relation(
                prepared,
                summary,
            )
        case MotionChirpletConfig() as basis:
            measured = motion_chirplet_task_metric_relation(
                basis,
                prepared,
                summary,
                reconstruction,
            )
        case PulseEchoConfig() as basis:
            measured = pulse_echo_task_metric_relation(
                basis,
                prepared,
                summary,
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
        case MotionChirpletConfig() | PulseEchoConfig():
            return finite_product_field_evaluation_context(source_case)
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
        case MotionChirpletConfig() | PulseEchoConfig():
            return interpret_finite_product_field_output(
                source_case,
                prepared,
                rows,
                geometry,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def publish_task_basis_evaluation_artifacts(
    source_case: TaskBasisSourceCase,
    source_case_identity: str,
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
        source_case_identity,
        configuration,
    )
    match source_case:
        case AudioChirpletConfig():
            return publish_audio_chirplet_evaluation_artifacts(*operands)
        case HaarTaskBasisConfig():
            return publish_haar_task_basis_evaluation_artifacts(*operands)
        case MotionChirpletConfig() | PulseEchoConfig():
            return publish_finite_product_field_evaluation_artifacts(
                source_case,
                *operands,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


__all__ = [
    "ConditionedTaskBasisMetricAccumulator",
    "accumulate_conditioned_task_basis_metric_span_",
    "analyze_task_basis_source",
    "allocate_conditioned_task_basis_metric_accumulator",
    "conditioned_task_basis_metric_relation",
    "finalize_conditioned_task_basis_metric_accumulator",
    "interpret_task_basis_output",
    "open_task_basis_source",
    "prepare_analyzed_task_basis_source_autoencoding",
    "prepare_task_basis_autoencoding_microbatch",
    "publish_task_basis_evaluation_artifacts",
    "task_basis_evaluation_context",
]
