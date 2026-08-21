"""Construction-selected final HumanSand projection measurement products.

The native grouped-linear ABI returns newly allocated prediction storage.  The
two products below therefore own stable video/audio publication buffers.  The
ordinary product copies each native result once.  The measured product replaces
that copy with one terminal producer kernel which reads the native result once,
publishes it, and emits canonical clean-coordinate statistics at the same time.
It is deliberately not described as a native GEMM-epilogue fusion.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from codec.minimax_h3_humansand_attention import H3HumanSandOutputArtifact
from codec.minimax_h3_humansand_linear import ArtifactHumanSandH3InferenceLinear
from codec.minimax_h3_measurement import (
    H3CanonicalMeasurementWorkspace,
    H3FinalProjectionMeasurementProgram,
    allocate_h3_canonical_measurement_workspace,
    execute_h3_final_projection_measurement,
)
from codec.minimax_h3_task import H3NormalizedPoint
from src.dnn.modules.minimax_h3_measurement_epilogue import (
    H3CanonicalPairMeasurement,
    h3_publish_prediction_out,
)
from src.dnn.modules.minimax_h3_sparse_model import (
    AdaLNFreeSparseH3Denoiser,
    H3PackedExecutionLayout,
    SparseH3DenoiserHidden,
    SparseH3DenoiserOutput,
)


class H3FinalProjectionOperands(NamedTuple):
    """Flattened projection rows and the matching canonical-task point."""

    hidden: torch.Tensor
    noisy_state: torch.Tensor
    teacher_prediction: torch.Tensor
    normalized_point: H3NormalizedPoint


class H3FinalProjectionPoint(NamedTuple):
    """Graph-stable teacher/task operands bound before denoiser replay."""

    noisy_state: torch.Tensor
    teacher_prediction: torch.Tensor
    normalized_point: H3NormalizedPoint


class H3FinalProjectionOutput(NamedTuple):
    """Caller-stable native-coordinate predictions for both H3 modalities."""

    video: torch.Tensor
    audio: torch.Tensor


class H3MeasuredFinalProjectionOutput(NamedTuple):
    """Stable predictions and compact common-output measurements."""

    prediction: H3FinalProjectionOutput
    video_measurement: H3CanonicalPairMeasurement
    audio_measurement: H3CanonicalPairMeasurement


class H3MeasuredSparseDenoiserOutput(NamedTuple):
    """Teacher-compatible prediction plus final common-output evidence."""

    prediction: SparseH3DenoiserOutput
    video_measurement: H3CanonicalPairMeasurement
    audio_measurement: H3CanonicalPairMeasurement


def _prediction_buffer(
    artifact,
    point_capacity: int,
) -> torch.Tensor:
    return torch.empty(
        point_capacity,
        artifact.bias.numel(),
        dtype=torch.bfloat16,
        device=artifact.bias.device,
    )


class ArtifactHumanSandH3FinalProjection(torch.nn.Module):
    """Forward-only video/audio heads with stable publication storage."""

    def __init__(
        self,
        artifact: H3HumanSandOutputArtifact,
        video_point_capacity: int,
        audio_point_capacity: int,
    ) -> None:
        super().__init__()
        self.video_projection = ArtifactHumanSandH3InferenceLinear(
            artifact.video,
            video_point_capacity,
        )
        self.audio_projection = ArtifactHumanSandH3InferenceLinear(
            artifact.audio,
            audio_point_capacity,
        )
        self.register_buffer(
            "video_output",
            _prediction_buffer(artifact.video, video_point_capacity),
            persistent=False,
        )
        self.register_buffer(
            "audio_output",
            _prediction_buffer(artifact.audio, audio_point_capacity),
            persistent=False,
        )

    @torch.no_grad()
    def forward(
        self,
        video_hidden: torch.Tensor,
        audio_hidden: torch.Tensor,
    ) -> H3FinalProjectionOutput:
        h3_publish_prediction_out(
            self.video_projection(video_hidden),
            self.video_output,
        )
        h3_publish_prediction_out(
            self.audio_projection(audio_hidden),
            self.audio_output,
        )
        return H3FinalProjectionOutput(self.video_output, self.audio_output)


class ArtifactHumanSandH3MeasuredFinalProjection(torch.nn.Module):
    """Final heads whose publication pass also emits canonical statistics."""

    def __init__(
        self,
        artifact: H3HumanSandOutputArtifact,
        video_program: H3FinalProjectionMeasurementProgram,
        audio_program: H3FinalProjectionMeasurementProgram,
    ) -> None:
        super().__init__()
        video_capacity = video_program.teacher_state_to_clean.numel()
        audio_capacity = audio_program.teacher_state_to_clean.numel()
        self.video_projection = ArtifactHumanSandH3InferenceLinear(
            artifact.video,
            video_capacity,
        )
        self.audio_projection = ArtifactHumanSandH3InferenceLinear(
            artifact.audio,
            audio_capacity,
        )
        self.video_program = video_program
        self.audio_program = audio_program
        self.register_buffer(
            "video_output",
            _prediction_buffer(artifact.video, video_capacity),
            persistent=False,
        )
        self.register_buffer(
            "audio_output",
            _prediction_buffer(artifact.audio, audio_capacity),
            persistent=False,
        )
        self.video_workspace = self._measurement_workspace(
            artifact.video.bias,
            video_program,
        )
        self.audio_workspace = self._measurement_workspace(
            artifact.audio.bias,
            audio_program,
        )

    @staticmethod
    def _measurement_workspace(
        reference: torch.Tensor,
        program: H3FinalProjectionMeasurementProgram,
    ) -> H3CanonicalMeasurementWorkspace:
        return allocate_h3_canonical_measurement_workspace(
            reference,
            point_capacity=program.teacher_state_to_clean.numel(),
            output_width=program.canonical.metric_sqrt.numel(),
            sketch_width=program.sketch_width,
        )

    @torch.no_grad()
    def _measure(
        self,
        operands: H3FinalProjectionOperands,
        projection: ArtifactHumanSandH3InferenceLinear,
        output: torch.Tensor,
        program: H3FinalProjectionMeasurementProgram,
        workspace: H3CanonicalMeasurementWorkspace,
    ) -> H3CanonicalPairMeasurement:
        return execute_h3_final_projection_measurement(
            operands.noisy_state,
            operands.teacher_prediction,
            projection(operands.hidden),
            operands.normalized_point,
            output,
            program,
            workspace,
        )

    @torch.no_grad()
    def forward(
        self,
        video: H3FinalProjectionOperands,
        audio: H3FinalProjectionOperands,
    ) -> H3MeasuredFinalProjectionOutput:
        video_measurement = self._measure(
            video,
            self.video_projection,
            self.video_output,
            self.video_program,
            self.video_workspace,
        )
        audio_measurement = self._measure(
            audio,
            self.audio_projection,
            self.audio_output,
            self.audio_program,
            self.audio_workspace,
        )
        return H3MeasuredFinalProjectionOutput(
            H3FinalProjectionOutput(self.video_output, self.audio_output),
            video_measurement,
            audio_measurement,
        )


def _flatten_terminal_rows(hidden: torch.Tensor) -> torch.Tensor:
    return hidden.flatten(0, -2)


def _reshape_final_prediction(
    prediction: torch.Tensor,
    hidden: torch.Tensor,
) -> torch.Tensor:
    return prediction.reshape(*hidden.shape[:-1], prediction.shape[-1])


def _sparse_denoiser_output(
    hidden: SparseH3DenoiserHidden,
    prediction: H3FinalProjectionOutput,
) -> SparseH3DenoiserOutput:
    return SparseH3DenoiserOutput(
        _reshape_final_prediction(prediction.video, hidden.video),
        _reshape_final_prediction(prediction.audio, hidden.audio),
        hidden.text_refiner_routes,
        hidden.block_routes,
    )


class ArtifactHumanSandH3InferenceDenoiser(torch.nn.Module):
    """Forward-only student with projection after modality row selection."""

    def __init__(
        self,
        source: AdaLNFreeSparseH3Denoiser,
        final_projection: ArtifactHumanSandH3FinalProjection,
    ) -> None:
        super().__init__()
        self.source = source
        self.final_projection = final_projection

    @torch.no_grad()
    def forward(
        self,
        video_hidden: torch.Tensor,
        audio_hidden: torch.Tensor,
        text_hidden: torch.Tensor,
        layout: H3PackedExecutionLayout,
    ) -> SparseH3DenoiserOutput:
        hidden = self.source.forward_hidden(
            video_hidden,
            audio_hidden,
            text_hidden,
            layout,
        )
        prediction = self.final_projection(
            _flatten_terminal_rows(hidden.video),
            _flatten_terminal_rows(hidden.audio),
        )
        return _sparse_denoiser_output(hidden, prediction)


class ArtifactHumanSandH3MeasuredDenoiser(torch.nn.Module):
    """Distinct denoiser product with terminal canonical-output evidence."""

    def __init__(
        self,
        source: AdaLNFreeSparseH3Denoiser,
        final_projection: ArtifactHumanSandH3MeasuredFinalProjection,
        video_point: H3FinalProjectionPoint,
        audio_point: H3FinalProjectionPoint,
    ) -> None:
        super().__init__()
        self.source = source
        self.final_projection = final_projection
        self.video_point = video_point
        self.audio_point = audio_point

    @torch.no_grad()
    def forward(
        self,
        video_hidden: torch.Tensor,
        audio_hidden: torch.Tensor,
        text_hidden: torch.Tensor,
        layout: H3PackedExecutionLayout,
    ) -> H3MeasuredSparseDenoiserOutput:
        hidden = self.source.forward_hidden(
            video_hidden,
            audio_hidden,
            text_hidden,
            layout,
        )
        measured = self.final_projection(
            H3FinalProjectionOperands(
                _flatten_terminal_rows(hidden.video),
                self.video_point.noisy_state,
                self.video_point.teacher_prediction,
                self.video_point.normalized_point,
            ),
            H3FinalProjectionOperands(
                _flatten_terminal_rows(hidden.audio),
                self.audio_point.noisy_state,
                self.audio_point.teacher_prediction,
                self.audio_point.normalized_point,
            ),
        )
        return H3MeasuredSparseDenoiserOutput(
            _sparse_denoiser_output(hidden, measured.prediction),
            measured.video_measurement,
            measured.audio_measurement,
        )


__all__ = [
    "ArtifactHumanSandH3InferenceDenoiser",
    "ArtifactHumanSandH3FinalProjection",
    "ArtifactHumanSandH3MeasuredDenoiser",
    "ArtifactHumanSandH3MeasuredFinalProjection",
    "H3FinalProjectionOperands",
    "H3FinalProjectionOutput",
    "H3FinalProjectionPoint",
    "H3MeasuredFinalProjectionOutput",
    "H3MeasuredSparseDenoiserOutput",
]
