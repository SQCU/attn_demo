"""Configuration-selected secondary interpretation of task-basis outputs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import NamedTuple

import torch

from codec.audio_chirplet_artifacts import (
    audio_chirplet_artifact_function_product,
)
from codec.haar_task_basis_artifacts import (
    haar_task_basis_artifact_function_product,
)
from src.data.audio_chirplet import (
    AudioChirpletConfig,
    audio_chirplet_config_from_mapping,
    complete_audio_chirplet_frame_roundtrip,
    synthesize_audio_chirplets,
)
from src.data.audio_waveform_relation import (
    measure_audio_waveform_synthesis_relation,
)
from src.data.basis_rows import BasisRejectionPolicy, PackedBasisRows
from src.data.coefficients import pack_subbands, unpack_subbands
from src.data.haar_task_basis import (
    HaarTaskBasisConfig,
    haar_task_basis_config_from_mapping,
)
from src.data.task_basis_autoencoding import (
    open_task_basis_autoencoding_data_module,
)
from src.data.task_basis_types import TaskBasisSourceFunctionProduct
from src.data.task_metric_relation import TaskMetricRelation


class TaskBasisSecondaryRelation(NamedTuple):
    sample_ids: torch.Tensor
    metric_names: tuple[str, ...]
    metric_columns: torch.Tensor


class TaskBasisInterpretation(NamedTuple):
    secondary_relation: TaskBasisSecondaryRelation | None
    artifact_operand: object | None


class TaskBasisEvaluationFunctionProduct(NamedTuple):
    source: TaskBasisSourceFunctionProduct
    context: Mapping[str, object]
    model_free: Callable[[int], TaskBasisSecondaryRelation]
    interpret: Callable[[object, PackedBasisRows], TaskBasisInterpretation]
    publish: Callable[..., object | None]
    consume: Callable[[object, str], dict[str, object]]


def _audio_evaluation_product(
    data_module: TaskBasisSourceFunctionProduct,
    basis: AudioChirpletConfig,
    device: torch.device,
) -> TaskBasisEvaluationFunctionProduct:
    artifacts = audio_chirplet_artifact_function_product(device)

    def model_free(sample_id: int) -> TaskBasisSecondaryRelation:
        clips = data_module.sample((sample_id,))
        measured = complete_audio_chirplet_frame_roundtrip(clips, basis)
        return TaskBasisSecondaryRelation(
            sample_ids=torch.full(
                (measured.waveform_mse.shape[0],),
                sample_id,
                dtype=torch.int64,
                device=measured.waveform_mse.device,
            ),
            metric_names=(
                "secondary_waveform_mse",
                "complete_frame_coefficient_roundtrip_mse",
                "complete_frame_coefficient_scalar_count",
            ),
            metric_columns=torch.stack(
                (
                    measured.waveform_mse,
                    measured.coefficient_mse,
                    measured.coefficient_scalar_counts.to(torch.float32),
                ),
                dim=1,
            ),
        )

    def interpret(prepared, rows: PackedBasisRows) -> TaskBasisInterpretation:
        reconstructed_documents = prepared.target._replace(rows=rows)
        reconstructed_waveforms = synthesize_audio_chirplets(
            reconstructed_documents,
            rows.values,
            window_law=basis.window_law,
        )
        relation = measure_audio_waveform_synthesis_relation(
            prepared.source_reference,
            reconstructed_waveforms,
        )
        return TaskBasisInterpretation(
            secondary_relation=TaskBasisSecondaryRelation(
                sample_ids=relation.sample_ids,
                metric_names=relation.metric_names,
                metric_columns=relation.metric_columns,
            ),
            artifact_operand=reconstructed_waveforms,
        )

    def publish(
        prepared,
        rows: PackedBasisRows,
        interpretation: TaskBasisInterpretation,
        relation: TaskMetricRelation,
        policy: BasisRejectionPolicy,
        representative_sample_ids: tuple[int, ...],
        configuration: Mapping[str, object],
    ):
        return artifacts.publish(
            prepared.source_reference,
            interpretation.artifact_operand,
            prepared.target,
            rows,
            relation,
            policy_name=policy.name,
            critical_epsilon=policy.critical_epsilon,
            child_logit_tail_mass=policy.child_logit_tail_mass,
            representative_sample_ids=representative_sample_ids,
            coefficient_atlas_frame_count=int(
                configuration["coefficient_atlas_frame_count"]
            ),
            coefficient_atlas_size=int(configuration["coefficient_atlas_size"]),
            coefficient_error_magnification=float(
                configuration["coefficient_error_magnification"]
            ),
        )

    return TaskBasisEvaluationFunctionProduct(
        source=data_module,
        context={
            "secondary_interpretation": "canonical_dual_audio_waveform",
        },
        model_free=model_free,
        interpret=interpret,
        publish=publish,
        consume=lambda arrival, output: artifacts.consume(arrival, output),
    )


def _haar_evaluation_product(
    data_module: TaskBasisSourceFunctionProduct,
    basis: HaarTaskBasisConfig,
    device: torch.device,
) -> TaskBasisEvaluationFunctionProduct:
    artifacts = haar_task_basis_artifact_function_product(device)

    def model_free(sample_id: int) -> TaskBasisSecondaryRelation:
        coefficients = data_module.sample((sample_id,))
        errors = []
        scalar_counts = []
        for document in range(coefficients.document_count):
            source = coefficients.document(document)
            repacked = pack_subbands(
                unpack_subbands(source.bricks, source.layout),
                source.layout,
            )
            scalar_count = source.layout.coefficient_count * source.layout.channels
            errors.append(
                (source.bricks - repacked)
                .to(torch.float32)
                .square()
                .sum()
                / scalar_count
            )
            scalar_counts.append(scalar_count)
        error = torch.stack(errors)
        return TaskBasisSecondaryRelation(
            sample_ids=torch.full(
                (error.shape[0],),
                sample_id,
                dtype=torch.int64,
                device=error.device,
            ),
            metric_names=(
                "coefficient_storage_roundtrip_mse",
                "coefficient_scalar_count",
            ),
            metric_columns=torch.stack(
                (
                    error,
                    torch.tensor(
                        scalar_counts,
                        dtype=torch.float32,
                        device=error.device,
                    ),
                ),
                dim=1,
            ),
        )

    def publish(
        prepared,
        rows: PackedBasisRows,
        _interpretation: TaskBasisInterpretation,
        relation: TaskMetricRelation,
        policy: BasisRejectionPolicy,
        representative_sample_ids: tuple[int, ...],
        configuration: Mapping[str, object],
    ):
        return artifacts.publish(
            prepared.target,
            rows,
            relation,
            policy_name=policy.name,
            critical_epsilon=policy.critical_epsilon,
            child_logit_tail_mass=policy.child_logit_tail_mass,
            representative_sample_ids=representative_sample_ids,
            coefficient_atlas_size=int(configuration["coefficient_atlas_size"]),
            coefficient_error_magnification=float(
                configuration["coefficient_error_magnification"]
            ),
        )

    return TaskBasisEvaluationFunctionProduct(
        source=data_module,
        context={
            "secondary_interpretation": None,
            "coefficient_plane": "haar_mallat_coordinate_layout",
            "transform": basis.transform,
        },
        model_free=model_free,
        interpret=lambda _prepared, _rows: TaskBasisInterpretation(None, None),
        publish=publish,
        consume=lambda arrival, output: artifacts.consume(arrival, output),
    )


def open_task_basis_evaluation_function_product(
    *,
    model_configuration: Mapping[str, object],
    data_configuration: Mapping[str, object],
    device: torch.device,
) -> TaskBasisEvaluationFunctionProduct:
    """Bind all source-specific interpretation before the first model call."""

    data_module = open_task_basis_autoencoding_data_module(
        model_configuration=model_configuration,
        data_configuration=data_configuration,
        device=device,
    )
    task_basis = model_configuration["task_basis"]
    return {
        "complete_complex_audio_chirplet_frame_v1": lambda: (
            _audio_evaluation_product(
                data_module,
                audio_chirplet_config_from_mapping(task_basis["audio_chirplet"]),
                device,
            )
        ),
        "orthonormal_haar_2d_v1": lambda: _haar_evaluation_product(
            data_module,
            haar_task_basis_config_from_mapping(task_basis["image_haar"]),
            device,
        ),
    }[data_module.name]()


__all__ = [
    "TaskBasisEvaluationFunctionProduct",
    "TaskBasisInterpretation",
    "TaskBasisSecondaryRelation",
    "open_task_basis_evaluation_function_product",
]
