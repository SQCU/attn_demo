"""Stock-Comfy construction and execution of the ModelsLab H3 teacher.

This boundary deliberately imports Comfy only inside construction.  Repository
analysis code can describe the teacher without depending on ComfyUI, while a
behavior observation can only be labeled deployed when it owns the patcher,
base model, and denoiser returned together by the official loader.
"""

from __future__ import annotations

import hashlib
import os
from typing import NamedTuple

import torch

from codec.minimax_h3_checkpoint import (
    H3ModelsLabCheckpointProgram,
    H3TeacherCheckpointProvenance,
    construct_models_lab_h3_checkpoint_program,
)


class H3ComfyTeacherLoadProgram(NamedTuple):
    """The authored stock-Comfy topology/load action for this teacher study."""

    checkpoint: H3ModelsLabCheckpointProgram
    loader_symbol: str
    topology_symbol: str
    model_options: tuple[tuple[str, object], ...]
    disable_dynamic: bool


class H3TeacherCheckpointIdentityMetric(NamedTuple):
    """Expected and observed file identities with explicit metric distances."""

    expected: H3TeacherCheckpointProvenance
    observed_byte_count: int
    observed_sha256: str
    byte_count_distance: int
    sha256_bit_distance: int


class H3TeacherTopologyMetric(NamedTuple):
    """Expected and constructed topology symbols without inferred equality."""

    expected_symbol: str
    observed_symbol: str


class H3DeployedTeacherProvenance(NamedTuple):
    """Construction receipt carried by every execution result."""

    checkpoint_path: str
    checkpoint_identity: H3TeacherCheckpointIdentityMetric
    loader_symbol: str
    topology: H3TeacherTopologyMetric
    projection_keys: tuple[str, ...]


class H3ObservedTeacherCheckpoint(NamedTuple):
    """One local file observation paired with the authored load program."""

    path: str
    identity: H3TeacherCheckpointIdentityMetric
    program: H3ComfyTeacherLoadProgram


class H3DeployedTeacher(NamedTuple):
    """The inseparable official patcher/base-model/denoiser construction product."""

    program: H3ComfyTeacherLoadProgram
    provenance: H3DeployedTeacherProvenance
    model_patcher: object
    base_model: torch.nn.Module
    denoiser: torch.nn.Module


class H3DeployedTeacherCall(NamedTuple):
    """One Comfy-native H3 denoiser call with no inferred runtime options."""

    video_state: torch.Tensor
    audio_state: torch.Tensor
    timestep: torch.Tensor
    context: torch.Tensor
    transformer_options: tuple[tuple[str, object], ...]
    minimax_payload: object
    denoise_mask: torch.Tensor | None
    audio_denoise_mask: torch.Tensor | None


class H3DeployedTeacherOutput(NamedTuple):
    """Teacher behavior tied to the construction receipt that produced it."""

    provenance: H3DeployedTeacherProvenance
    video: torch.Tensor
    audio: torch.Tensor


def construct_models_lab_h3_comfy_load_program() -> H3ComfyTeacherLoadProgram:
    """Select stock UNETLoader semantics and the official H3 topology."""

    return H3ComfyTeacherLoadProgram(
        construct_models_lab_h3_checkpoint_program(),
        "comfy.sd.load_diffusion_model",
        "comfy.ldm.minimax.model.MiniMaxH3Model",
        (),
        False,
    )


def observe_models_lab_h3_teacher_checkpoint(
    checkpoint_path: str,
) -> H3ObservedTeacherCheckpoint:
    """Publish file identity distances without admitting or rejecting contents."""

    digest = hashlib.sha256()
    with open(checkpoint_path, "rb", buffering=8 * 1024 * 1024) as checkpoint:
        for chunk in iter(lambda: checkpoint.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    observed_sha256 = digest.hexdigest()
    observed_byte_count = os.stat(checkpoint_path).st_size
    program = construct_models_lab_h3_comfy_load_program()
    expected = program.checkpoint.provenance
    sha256_bit_distance = sum(
        (expected_byte ^ observed_byte).bit_count()
        for expected_byte, observed_byte in zip(
            bytes.fromhex(expected.lfs_sha256),
            bytes.fromhex(observed_sha256),
            strict=True,
        )
    )
    identity = H3TeacherCheckpointIdentityMetric(
        expected,
        observed_byte_count,
        observed_sha256,
        abs(expected.byte_count - observed_byte_count),
        sha256_bit_distance,
    )
    return H3ObservedTeacherCheckpoint(
        checkpoint_path,
        identity,
        program,
    )


def construct_models_lab_h3_deployed_teacher(
    checkpoint: H3ObservedTeacherCheckpoint,
) -> H3DeployedTeacher:
    """Construct the official quant-aware teacher under stock residency."""

    import comfy.sd

    program = checkpoint.program
    model_patcher = comfy.sd.load_diffusion_model(
        checkpoint.path,
        model_options=dict(program.model_options),
        disable_dynamic=program.disable_dynamic,
    )
    base_model = model_patcher.model
    denoiser = base_model.diffusion_model
    observed_topology = (
        f"{type(denoiser).__module__}.{type(denoiser).__qualname__}"
    )
    provenance = H3DeployedTeacherProvenance(
        checkpoint.path,
        checkpoint.identity,
        program.loader_symbol,
        H3TeacherTopologyMetric(program.topology_symbol, observed_topology),
        tuple(role.checkpoint_key for role in program.checkpoint.roles),
    )
    return H3DeployedTeacher(
        program,
        provenance,
        model_patcher,
        base_model,
        denoiser,
    )


def execute_models_lab_h3_deployed_teacher(
    teacher: H3DeployedTeacher,
    call: H3DeployedTeacherCall,
) -> H3DeployedTeacherOutput:
    """Execute only the denoiser constructed with the receipt returned above."""

    import comfy.model_management

    comfy.model_management.load_models_gpu((teacher.model_patcher,))
    video, audio = teacher.denoiser(
        [call.video_state, call.audio_state],
        call.timestep,
        call.context,
        transformer_options=dict(call.transformer_options),
        minimax_payload=call.minimax_payload,
        denoise_mask=call.denoise_mask,
        audio_denoise_mask=call.audio_denoise_mask,
    )
    return H3DeployedTeacherOutput(teacher.provenance, video, audio)


__all__ = [
    "H3ComfyTeacherLoadProgram",
    "H3DeployedTeacher",
    "H3DeployedTeacherCall",
    "H3DeployedTeacherOutput",
    "H3DeployedTeacherProvenance",
    "H3ObservedTeacherCheckpoint",
    "H3TeacherCheckpointIdentityMetric",
    "H3TeacherTopologyMetric",
    "construct_models_lab_h3_comfy_load_program",
    "construct_models_lab_h3_deployed_teacher",
    "execute_models_lab_h3_deployed_teacher",
    "observe_models_lab_h3_teacher_checkpoint",
]
