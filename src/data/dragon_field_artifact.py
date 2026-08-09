"""Identity-checked immutable Dragon field tables for analytic execution."""

from dataclasses import dataclass
import hashlib
import json
from math import prod
from pathlib import Path

import torch


DRAGON_FIELD_ARTIFACT_FORMAT = "attn-demo-dragon-field-v1"
DRAGON_FIELD_DESCRIPTOR_WIDTH = 16
ROOT = Path(__file__).resolve().parents[2]


def dragon_field_artifact_key(
    *,
    mesh_pool_size: int,
    mesh_seed: int,
    crinkle_resolution: int,
    dtype: str,
) -> str:
    """Return the stable source-configuration identity key."""

    return (
        f"pool{mesh_pool_size}-seed{mesh_seed}-"
        f"crinkle{crinkle_resolution}-{dtype}"
    )


@dataclass(frozen=True, slots=True)
class DragonFieldArtifact:
    """One device-resident table slab and its source-kind descriptor."""

    float_values: torch.Tensor
    integer_values: torch.Tensor
    descriptor: torch.Tensor
    turns: torch.Tensor
    amplitudes: torch.Tensor
    crinkle: torch.Tensor
    planes: torch.Tensor
    pyramid_layout: torch.Tensor
    winding_count: int


def _read_tensor(
    path: Path,
    *,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    digest: str,
) -> torch.Tensor:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise RuntimeError(f"Dragon field artifact digest disagrees for {path}")
    element_size = torch.empty((), dtype=dtype).element_size()
    expected_bytes = prod(shape) * element_size
    if len(payload) != expected_bytes:
        raise RuntimeError(f"Dragon field artifact byte count disagrees for {path}")
    return torch.from_file(
        str(path), shared=False, size=prod(shape), dtype=dtype
    ).reshape(shape)


def load_dragon_field_artifact(
    manifest_path: str | Path,
    *,
    mesh_pool_size: int,
    mesh_seed: int,
    crinkle_resolution: int,
    dtype: str,
    device: torch.device,
) -> DragonFieldArtifact:
    """Load one explicitly built artifact; never generate missing tables."""

    manifest_path = Path(manifest_path).expanduser()
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest["format"] != DRAGON_FIELD_ARTIFACT_FORMAT:
        raise RuntimeError("Dragon field artifact format is not supported")
    key = dragon_field_artifact_key(
        mesh_pool_size=mesh_pool_size,
        mesh_seed=mesh_seed,
        crinkle_resolution=crinkle_resolution,
        dtype=dtype,
    )
    entry = manifest["artifacts"][key]
    identity = entry["identity"]
    expected_identity = {
        "mesh_pool_size": mesh_pool_size,
        "mesh_seed": mesh_seed,
        "crinkle_resolution": crinkle_resolution,
        "dtype": dtype,
    }
    if identity != expected_identity:
        raise RuntimeError("Dragon field artifact identity disagrees with source")
    if dtype != "float32":
        raise RuntimeError("Dragon field artifact currently requires float32")
    directory = manifest_path.parent
    float_entry = entry["float_values"]
    integer_entry = entry["integer_values"]
    host_float = _read_tensor(
        directory / float_entry["path"],
        dtype=torch.float32,
        shape=tuple(int(value) for value in float_entry["shape"]),
        digest=str(float_entry["sha256"]),
    ).pin_memory()
    host_integer = _read_tensor(
        directory / integer_entry["path"],
        dtype=torch.int64,
        shape=tuple(int(value) for value in integer_entry["shape"]),
        digest=str(integer_entry["sha256"]),
    ).pin_memory()
    float_values = host_float.to(device, non_blocking=True)
    integer_values = host_integer.to(device, non_blocking=True)
    descriptor_values = tuple(int(value) for value in entry["descriptor"])
    descriptor = torch.tensor(
        descriptor_values,
        dtype=torch.int64,
        pin_memory=True,
    ).to(device, non_blocking=True)
    turns_offset = descriptor_values[0]
    turns_count = descriptor_values[1]
    amplitudes_offset = descriptor_values[2]
    crinkle_offset = descriptor_values[3]
    planes_offset = descriptor_values[5]
    plane_count = descriptor_values[6]
    pyramid_offset = descriptor_values[7]
    pyramid_levels = descriptor_values[8]
    winding_count = descriptor_values[9]
    return DragonFieldArtifact(
        float_values=float_values,
        integer_values=integer_values,
        descriptor=descriptor,
        turns=float_values.narrow(0, turns_offset, turns_count),
        amplitudes=float_values.narrow(0, amplitudes_offset, turns_count),
        crinkle=float_values.narrow(
            0, crinkle_offset, crinkle_resolution * crinkle_resolution
        ).view(crinkle_resolution, crinkle_resolution),
        planes=float_values.narrow(
            0, planes_offset, plane_count * 3
        ).view(plane_count, 3),
        pyramid_layout=integer_values.narrow(
            0, pyramid_offset, pyramid_levels * 3
        ).view(pyramid_levels, 3),
        winding_count=winding_count,
    )


__all__ = [
    "DRAGON_FIELD_ARTIFACT_FORMAT",
    "DRAGON_FIELD_DESCRIPTOR_WIDTH",
    "DragonFieldArtifact",
    "dragon_field_artifact_key",
    "load_dragon_field_artifact",
]
