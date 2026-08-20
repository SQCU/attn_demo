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
    """The one stock-Comfy topology/load action admitted for this teacher."""

    checkpoint: H3ModelsLabCheckpointProgram
    loader_symbol: str
    topology_symbol: str
    model_options: tuple[tuple[str, object], ...]
    disable_dynamic: bool
    force_full_load: bool


class H3DeployedTeacherProvenance(NamedTuple):
    """Construction receipt carried by every execution result."""

    checkpoint: H3TeacherCheckpointProvenance
    checkpoint_path: str
    observed_byte_count: int
    observed_sha256: str
    loader_symbol: str
    topology_symbol: str
    projection_keys: tuple[str, ...]


class H3ResolvedTeacherCheckpoint(NamedTuple):
    """A local file resolved to the one admitted content-addressed program."""

    path: str
    observed_byte_count: int
    observed_sha256: str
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
        True,
    )


def resolve_models_lab_h3_teacher_checkpoint(
    checkpoint_path: str,
) -> H3ResolvedTeacherCheckpoint:
    """Resolve file contents, rather than a caller label, to the load program."""

    digest = hashlib.sha256()
    with open(checkpoint_path, "rb", buffering=8 * 1024 * 1024) as checkpoint:
        for chunk in iter(lambda: checkpoint.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    observed_sha256 = digest.hexdigest()
    observed_byte_count = os.stat(checkpoint_path).st_size
    program = construct_models_lab_h3_comfy_load_program()
    admitted = {
        (
            program.checkpoint.provenance.byte_count,
            program.checkpoint.provenance.lfs_sha256,
        ): program,
    }
    return H3ResolvedTeacherCheckpoint(
        checkpoint_path,
        observed_byte_count,
        observed_sha256,
        admitted[(observed_byte_count, observed_sha256)],
    )


def construct_models_lab_h3_deployed_teacher(
    checkpoint: H3ResolvedTeacherCheckpoint,
) -> H3DeployedTeacher:
    """Construct and fully load the official quant-aware deployed teacher."""

    import comfy.model_management
    import comfy.sd

    program = checkpoint.program
    model_patcher = comfy.sd.load_diffusion_model(
        checkpoint.path,
        model_options=dict(program.model_options),
        disable_dynamic=program.disable_dynamic,
    )
    comfy.model_management.load_models_gpu(
        (model_patcher,),
        force_full_load=program.force_full_load,
    )
    base_model = model_patcher.model
    denoiser = base_model.diffusion_model
    provenance = H3DeployedTeacherProvenance(
        program.checkpoint.provenance,
        checkpoint.path,
        checkpoint.observed_byte_count,
        checkpoint.observed_sha256,
        program.loader_symbol,
        program.topology_symbol,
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
    "H3ResolvedTeacherCheckpoint",
    "construct_models_lab_h3_comfy_load_program",
    "construct_models_lab_h3_deployed_teacher",
    "execute_models_lab_h3_deployed_teacher",
    "resolve_models_lab_h3_teacher_checkpoint",
]
