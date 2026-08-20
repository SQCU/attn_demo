"""Exact ModelsLab MiniMax-H3 mixed-NVFP4 checkpoint boundary.

The released teacher is authoritative in its deployed Comfy-native numerical
chart.  In particular, the 200 main-block matrices are decoded from their
stored E2M1 values and swizzled E4M3 block scales; this module never substitutes
an unavailable BF16 ancestor for those weights.
"""

from __future__ import annotations

from typing import NamedTuple

import torch


MODELS_LAB_H3_MAIN_BLOCKS = 50
MODELS_LAB_H3_REFINER_BLOCKS = 2
MODELS_LAB_H3_NVFP4_MARKER = b'{"format": "nvfp4"}'


class H3TeacherCheckpointProvenance(NamedTuple):
    repository: str
    filename: str
    byte_count: int
    git_oid: str
    lfs_sha256: str


class H3TeacherProjectionRole(NamedTuple):
    """One construction-authored matrix role in the deployed H3 teacher."""

    checkpoint_key: str
    stack: str
    block_index: int
    operation: str
    source_format: str
    disposition: str


class H3ModelsLabCheckpointProgram(NamedTuple):
    """Pinned checkpoint identity and its complete matrix-role interpretation."""

    provenance: H3TeacherCheckpointProvenance
    roles: tuple[H3TeacherProjectionRole, ...]
    nvfp4_marker: bytes
    nvfp4_block_width: int
    even_channel_nibble: str


class H3ComfyNVFP4Payload(NamedTuple):
    """The exact four-tensor Comfy-native NVFP4 safetensors ABI."""

    packed_e2m1: torch.Tensor
    blocked_e4m3_scale: torch.Tensor
    global_scale: torch.Tensor
    comfy_quant: torch.Tensor


class H3DeployedTeacherProjection(NamedTuple):
    """A matrix as executed by the deployed teacher and its source payload."""

    role: H3TeacherProjectionRole
    weight: torch.Tensor
    nvfp4: H3ComfyNVFP4Payload | None


class H3DeployedTeacherProjectionMap(NamedTuple):
    """The immutable compiler input extracted from one pinned teacher file."""

    program: H3ModelsLabCheckpointProgram
    projections: tuple[H3DeployedTeacherProjection, ...]


def construct_models_lab_h3_checkpoint_program() -> H3ModelsLabCheckpointProgram:
    """Declare every matrix role in the released ref2va checkpoint exactly once."""

    roles = [
        H3TeacherProjectionRole(
            "video_patch_proj.weight", "boundary", -1, "video_input", "fp32", "compile"
        ),
        H3TeacherProjectionRole(
            "audio_patch_proj.weight", "boundary", -1, "audio_input", "fp32", "compile"
        ),
        H3TeacherProjectionRole(
            "condition_proj.weight", "boundary", -1, "condition_input", "bf16", "compile"
        ),
        H3TeacherProjectionRole(
            "time_embedder.proj_in.weight", "time", -1, "input", "fp32", "compile"
        ),
        H3TeacherProjectionRole(
            "time_embedder.proj_out.weight", "time", -1, "output", "fp32", "compile"
        ),
    ]
    for block in range(MODELS_LAB_H3_MAIN_BLOCKS):
        prefix = f"blocks.{block}"
        roles.extend(
            (
                H3TeacherProjectionRole(
                    f"{prefix}.adaln_proj.linear.weight",
                    "main",
                    block,
                    "adaln",
                    "bf16",
                    "eliminate",
                ),
                H3TeacherProjectionRole(
                    f"{prefix}.attn.qkv_proj.weight",
                    "main",
                    block,
                    "attention_qkv",
                    "comfy_nvfp4",
                    "compile",
                ),
                H3TeacherProjectionRole(
                    f"{prefix}.attn.out_proj.weight",
                    "main",
                    block,
                    "attention_output",
                    "comfy_nvfp4",
                    "compile",
                ),
                H3TeacherProjectionRole(
                    f"{prefix}.mlp.fc1.weight",
                    "main",
                    block,
                    "swiglu_input",
                    "comfy_nvfp4",
                    "compile",
                ),
                H3TeacherProjectionRole(
                    f"{prefix}.mlp.fc2.weight",
                    "main",
                    block,
                    "swiglu_output",
                    "comfy_nvfp4",
                    "compile",
                ),
            )
        )
    for block in range(MODELS_LAB_H3_REFINER_BLOCKS):
        prefix = f"token_refiner.blocks.{block}"
        roles.extend(
            H3TeacherProjectionRole(
                f"{prefix}.{suffix}.weight",
                "refiner",
                block,
                operation,
                "bf16",
                "compile",
            )
            for suffix, operation in (
                ("attn.qkv_proj", "attention_qkv"),
                ("attn.out_proj", "attention_output"),
                ("mlp.fc1", "swiglu_input"),
                ("mlp.fc2", "swiglu_output"),
            )
        )
    roles.extend(
        (
            H3TeacherProjectionRole(
                "final_layer.adaln_proj.linear.weight",
                "output",
                -1,
                "adaln",
                "bf16",
                "eliminate",
            ),
            H3TeacherProjectionRole(
                "final_layer.video_out.weight",
                "output",
                -1,
                "video",
                "fp32",
                "compile",
            ),
            H3TeacherProjectionRole(
                "final_layer.audio_out.weight",
                "output",
                -1,
                "audio",
                "fp32",
                "compile",
            ),
        )
    )
    provenance = H3TeacherCheckpointProvenance(
        "ModelsLab/MiniMax-H3-ref2va-NVFP4",
        "diffusion_models/minimax_h3_ref2va_nvfp4.safetensors",
        38_583_401_944,
        "0b314b5e93268b9ffc7380334bd432388d1cce7d",
        "234fefa2712ef2bd803726ea61a60714c127a4f320e81b303f4ae5cbdb6f3a57",
    )
    return H3ModelsLabCheckpointProgram(
        provenance,
        tuple(roles),
        MODELS_LAB_H3_NVFP4_MARKER,
        16,
        "high",
    )


def unpack_comfy_nvfp4_block_scales(
    blocked: torch.Tensor,
    output_width: int,
    scale_columns: int,
) -> torch.Tensor:
    """Invert the cuBLAS ``to_blocked`` scale swizzle used by comfy-kitchen."""

    row_tiles = (output_width + 127) // 128
    column_tiles = (scale_columns + 3) // 4
    storage = blocked.contiguous().view(
        1,
        row_tiles,
        column_tiles,
        32,
        4,
        4,
    )
    storage = storage.view(torch.uint8).transpose(3, 4)
    storage = storage.reshape(1, row_tiles, column_tiles, 128, 4)
    storage = storage.permute(0, 1, 3, 2, 4)
    storage = storage.reshape(1, row_tiles * 128, column_tiles * 4)
    return storage[:, :output_width, :scale_columns].contiguous().view(
        blocked.dtype
    )[0]


def decode_comfy_nvfp4_payload(
    payload: H3ComfyNVFP4Payload,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Decode the ModelsLab/Comfy payload without inventing a BF16 source."""

    packed = payload.packed_e2m1
    output_width = packed.shape[0]
    input_width = packed.shape[1] * 2
    scale_columns = input_width // 16
    codes = torch.stack((packed >> 4, packed & 0x0F), dim=-1).reshape(
        output_width,
        input_width,
    )
    levels = torch.tensor(
        (
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ),
        device=packed.device,
        dtype=torch.float32,
    )
    block_scale = unpack_comfy_nvfp4_block_scales(
        payload.blocked_e4m3_scale,
        output_width,
        scale_columns,
    ).float()
    total_scale = block_scale.repeat_interleave(16, dim=1)
    total_scale = total_scale * payload.global_scale.float()
    return (levels[codes.long()] * total_scale).to(output_dtype)


def load_models_lab_h3_teacher_projections(
    checkpoint_path: str,
    program: H3ModelsLabCheckpointProgram,
    device: str | torch.device,
    output_dtype: torch.dtype,
) -> H3DeployedTeacherProjectionMap:
    """Load and exactly decode the pinned teacher's complete matrix-role ledger."""

    from safetensors import safe_open

    projections = []
    with safe_open(checkpoint_path, framework="pt", device=str(device)) as checkpoint:
        for role in program.roles:
            if role.source_format == "comfy_nvfp4":
                prefix = role.checkpoint_key.removesuffix(".weight")
                payload = H3ComfyNVFP4Payload(
                    checkpoint.get_tensor(role.checkpoint_key),
                    checkpoint.get_tensor(f"{prefix}.weight_scale"),
                    checkpoint.get_tensor(f"{prefix}.weight_scale_2"),
                    checkpoint.get_tensor(f"{prefix}.comfy_quant"),
                )
                weight = decode_comfy_nvfp4_payload(payload, output_dtype)
                projections.append(H3DeployedTeacherProjection(role, weight, payload))
            else:
                weight = checkpoint.get_tensor(role.checkpoint_key).to(output_dtype)
                projections.append(H3DeployedTeacherProjection(role, weight, None))
    return H3DeployedTeacherProjectionMap(program, tuple(projections))


__all__ = [
    "H3ComfyNVFP4Payload",
    "H3DeployedTeacherProjection",
    "H3DeployedTeacherProjectionMap",
    "H3ModelsLabCheckpointProgram",
    "H3TeacherCheckpointProvenance",
    "H3TeacherProjectionRole",
    "construct_models_lab_h3_checkpoint_program",
    "decode_comfy_nvfp4_payload",
    "load_models_lab_h3_teacher_projections",
    "unpack_comfy_nvfp4_block_scales",
]
