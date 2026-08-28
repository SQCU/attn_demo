"""Explicitly build immutable Dragon field and crinkle-bound tables."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

from src.data.sources import dragonviews
import torch
import torch.nn.functional as functional

from native.dragon_field_artifact_spec import (
    DRAGON_FIELD_ARTIFACT_FORMAT,
    DRAGON_FIELD_DESCRIPTOR_WIDTH,
    dragon_field_artifact_key,
)
from src.terminal_host import terminal_host_array, terminal_host_tensor


def _append(values: list[torch.Tensor], tensor: torch.Tensor) -> int:
    offset = sum(value.numel() for value in values)
    values.append(
        terminal_host_tensor(tensor, dtype=torch.float32).reshape(-1)
    )
    return offset


def _write(path: Path, tensor: torch.Tensor) -> dict[str, object]:
    payload = terminal_host_array(tensor.contiguous()).tobytes()
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_bytes(payload)
    pending.replace(path)
    return {
        "path": path.name,
        "shape": list(tensor.shape),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mesh-pool-size", type=int, required=True)
    parser.add_argument("--mesh-seed", type=int, required=True)
    parser.add_argument("--crinkle-resolution", type=int, required=True)
    arguments = parser.parse_args()
    manifest_path = arguments.manifest.expanduser().resolve()
    sheets = dragonviews.sheet_pool(
        arguments.mesh_pool_size,
        arguments.mesh_seed,
        torch.device("cpu"),
        crinkle_res=arguments.crinkle_resolution,
        dtype=torch.float32,
        crinkle_cache_path=None,
    )
    values: list[torch.Tensor] = []
    turns_offset = _append(values, sheets.turns)
    amplitudes_offset = _append(values, sheets.amplitudes)
    planes_offset = _append(values, sheets.planes)
    crinkle = terminal_host_tensor(
        sheets[0].crinkle_grid, dtype=torch.float32
    )
    crinkle_offset = _append(values, crinkle)
    pyramid_rows = [(crinkle_offset, crinkle_offset, crinkle.shape[0])]
    lower = crinkle
    upper = crinkle
    while lower.shape[0] > 1 or lower.shape[1] > 1:
        lower = -functional.max_pool2d(
            -lower[None, None], 2, stride=2, ceil_mode=True
        )[0, 0]
        upper = functional.max_pool2d(
            upper[None, None], 2, stride=2, ceil_mode=True
        )[0, 0]
        lower_offset = _append(values, lower)
        upper_offset = _append(values, upper)
        pyramid_rows.append((lower_offset, upper_offset, lower.shape[0]))
    float_values = torch.cat(tuple(values))
    integer_values = torch.tensor(pyramid_rows, dtype=torch.int64).reshape(-1)
    descriptor = [0] * DRAGON_FIELD_DESCRIPTOR_WIDTH
    descriptor[0] = turns_offset
    descriptor[1] = sheets.turns.numel()
    descriptor[2] = amplitudes_offset
    descriptor[3] = crinkle_offset
    descriptor[4] = arguments.crinkle_resolution
    descriptor[5] = planes_offset
    descriptor[6] = sheets.planes.shape[0]
    descriptor[7] = 0
    descriptor[8] = len(pyramid_rows)
    descriptor[9] = sheets.windings
    key = dragon_field_artifact_key(
        mesh_pool_size=arguments.mesh_pool_size,
        mesh_seed=arguments.mesh_seed,
        crinkle_resolution=arguments.crinkle_resolution,
        dtype="float32",
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    stem = f"dragon-field-{key}"
    float_entry = _write(
        manifest_path.parent / f"{stem}-f32.bin", float_values
    )
    integer_entry = _write(
        manifest_path.parent / f"{stem}-i64.bin", integer_values
    )
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {
            "format": DRAGON_FIELD_ARTIFACT_FORMAT,
            "artifacts": {},
        }
    manifest["artifacts"][key] = {
        "identity": {
            "mesh_pool_size": arguments.mesh_pool_size,
            "mesh_seed": arguments.mesh_seed,
            "crinkle_resolution": arguments.crinkle_resolution,
            "dtype": "float32",
        },
        "float_values": float_entry,
        "integer_values": integer_entry,
        "descriptor": descriptor,
    }
    pending = manifest_path.with_suffix(manifest_path.suffix + ".pending")
    pending.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    pending.replace(manifest_path)
    print(manifest_path)


if __name__ == "__main__":
    main()
