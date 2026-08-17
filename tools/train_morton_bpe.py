"""Fit centroid tokenizers and literal BPE merges on Morton coefficients."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.terminal_host import terminal_host_tensor  # noqa: E402

from codec.morton_bpe import (  # noqa: E402
    BPEMergeTable,
    coefficient_block_patches,
    ids_to_document_sequences,
    initialize_centroids_from_patches,
    learn_bpe_merges,
    lloyd_iteration,
    nearest_centroid_ids,
)
from src.data import (  # noqa: E402
    open_source,
    prepare_batch,
    prepare_morton_prefix_autoencoding,
)


CHECKPOINT_FORMAT = "morton_coefficient_bpe_v1"
DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _configuration(path: Path) -> dict:
    return json.loads(path.read_text())


def _digest(configuration: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            configuration,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def _checkpoint_path(configuration: dict, kind: str, step: int) -> Path:
    values = configuration["checkpoint"]
    directory = _resolve(values["directory"])
    name = (
        str(values["step_filename_pattern"]).format(step=step)
        if kind == "periodic"
        else str(values[f"{kind}_filename"])
    )
    return directory / name


def _empty_merges(vocabulary_size: int) -> BPEMergeTable:
    return BPEMergeTable(vocabulary_size, (), (), ())


def _save(
    path: Path,
    *,
    configuration: dict,
    states: dict[int, dict],
    training_state: dict,
    role: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.pending-{os.getpid()}")
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "checkpoint_role": role,
            "configuration": configuration,
            "configuration_sha256": _digest(configuration),
            "training_state": dict(training_state),
            "granularities": {
                str(granularity): {
                    "centroids": terminal_host_tensor(state["centroids"]),
                    "merges": state["merges"],
                    "lloyd_iterations": int(state["lloyd_iterations"]),
                    "latest_distortion": float(
                        state["latest_distortion"]
                    ),
                    "live_centroids": int(state["live_centroids"]),
                    "base_token_count": int(state["base_token_count"]),
                    "fused_token_count": int(state["fused_token_count"]),
                }
                for granularity, state in states.items()
            },
        },
        temporary,
    )
    os.replace(temporary, path)


def _corpus(
    configuration: dict,
    *,
    device: torch.device,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], float]:
    started = time.perf_counter()
    data = configuration["data"]
    source = open_source(
        str(data["source"]),
        config=data["config"],
        device=device,
    )
    training = configuration["training"]
    corpus_images = int(training["corpus_images"])
    physical_batch = int(training["source_batch_size"])
    first_key = int(training["sample_key_start"])
    granularities = tuple(
        int(value) for value in configuration["codec"]["blocks_per_patch"]
    )
    patch_parts = {granularity: [] for granularity in granularities}
    patch_counts = {granularity: [] for granularity in granularities}
    task = configuration["task"]
    for first in range(0, corpus_images, physical_batch):
        count = min(physical_batch, corpus_images - first)
        keys = tuple(first_key + first + lane for lane in range(count))
        _, target = prepare_morton_prefix_autoencoding(
            prepare_batch(source, keys),
            maximum_blocks=int(task["encoder_context_maximum_blocks"]),
            context_fraction=float(task["encoder_context_fraction"]),
        )
        for granularity in granularities:
            patches = coefficient_block_patches(target, granularity)
            patch_parts[granularity].append(patches.values)
            offsets = patches.document_offsets.tolist()
            patch_counts[granularity].extend(
                offsets[index + 1] - offsets[index]
                for index in range(len(offsets) - 1)
            )
    values = {
        granularity: torch.cat(tuple(parts)).contiguous()
        for granularity, parts in patch_parts.items()
    }
    offsets = {}
    for granularity, counts in patch_counts.items():
        cumulative = [0]
        for count in counts:
            cumulative.append(cumulative[-1] + count)
        offsets[granularity] = torch.tensor(
            cumulative,
            dtype=torch.int64,
            device=device,
        )
    return values, offsets, time.perf_counter() - started


def _initial_states(
    configuration: dict,
    values: dict[int, torch.Tensor],
) -> dict[int, dict]:
    codec = configuration["codec"]
    vocabulary_size = int(codec["base_vocabulary_size"])
    seed = int(codec["centroid_initialization_seed"])
    return {
        granularity: {
            "centroids": initialize_centroids_from_patches(
                patches,
                vocabulary_size,
                seed + granularity,
            ),
            "merges": _empty_merges(vocabulary_size),
            "lloyd_iterations": 0,
            "latest_distortion": float("nan"),
            "live_centroids": vocabulary_size,
            "base_token_count": patches.shape[0],
            "fused_token_count": patches.shape[0],
        }
        for granularity, patches in values.items()
    }


def _loaded_states(
    checkpoint: dict,
    *,
    device: torch.device,
) -> dict[int, dict]:
    return {
        int(granularity): {
            **state,
            "centroids": state["centroids"].to(device=device),
        }
        for granularity, state in checkpoint["granularities"].items()
    }


def train(
    configuration_path: Path,
    *,
    prepare_initial_checkpoint: bool,
    resume_path: Path | None,
) -> Path:
    configuration = _configuration(configuration_path)
    runtime = configuration["runtime"]
    device = torch.device(str(runtime["device"]))
    torch.cuda.set_device(device)
    random.seed(int(runtime["python_seed"]))
    np.random.seed(int(runtime["numpy_seed"]))
    torch.manual_seed(int(runtime["torch_seed"]))
    torch.cuda.manual_seed(int(runtime["cuda_seed"]))
    torch.backends.cuda.matmul.allow_tf32 = bool(runtime["allow_tf32"])
    torch.set_float32_matmul_precision(
        str(runtime["float32_matmul_precision"])
    )

    checkpoint = (
        torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_path is not None
        else None
    )
    if checkpoint is not None:
        if checkpoint["format"] != CHECKPOINT_FORMAT:
            raise RuntimeError(f"unsupported checkpoint {resume_path}")
        if checkpoint["configuration_sha256"] != _digest(configuration):
            raise RuntimeError("checkpoint configuration differs")

    values, offsets, corpus_seconds = _corpus(
        configuration,
        device=device,
    )
    states = (
        _loaded_states(checkpoint, device=device)
        if checkpoint is not None
        else _initial_states(configuration, values)
    )
    training_state = (
        dict(checkpoint["training_state"])
        if checkpoint is not None
        else {
            "steps": 0,
            "images_seen": int(configuration["training"]["corpus_images"]),
            "patches_seen": 0,
            "training_seconds": 0.0,
            "corpus_generation_seconds": corpus_seconds,
        }
    )
    initial = _checkpoint_path(configuration, "initial", 0)
    if prepare_initial_checkpoint:
        _save(
            initial,
            configuration=configuration,
            states=states,
            training_state=training_state,
            role="data_supported_initial",
        )
        return initial

    initial_report = (
        _resolve(configuration["evaluation"]["output_directory"])
        / "initial"
        / "eval.json"
    )
    initial_report.read_bytes()
    telemetry_path = _resolve(configuration["telemetry"]["path"])
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    telemetry = telemetry_path.open(
        "a" if checkpoint is not None else "w",
        encoding="utf-8",
    )
    run_started = time.perf_counter()
    carried_seconds = float(training_state["training_seconds"])
    checkpoint_interval = float(
        configuration["checkpoint"]["save_every_training_seconds"]
    )
    next_checkpoint = (
        int(carried_seconds // checkpoint_interval) + 1
    ) * checkpoint_interval
    codec = configuration["codec"]
    assignment_dtype = DTYPES[str(codec["assignment_matmul_dtype"])]
    batch_size = int(codec["assignment_batch_size"])
    seconds_per_granularity = float(
        codec["lloyd_seconds_per_granularity"]
    )
    maximum_iterations = int(codec["maximum_lloyd_iterations"])

    for granularity in sorted(states):
        state = states[granularity]
        granularity_started = time.perf_counter()
        while (
            time.perf_counter() - granularity_started
            < seconds_per_granularity
            and int(state["lloyd_iterations"]) < maximum_iterations
        ):
            iteration_started = time.perf_counter()
            centroids, distortion, live = lloyd_iteration(
                values[granularity],
                state["centroids"],
                batch_size=batch_size,
                matmul_dtype=assignment_dtype,
            )
            state["centroids"] = centroids
            state["lloyd_iterations"] = int(
                state["lloyd_iterations"]
            ) + 1
            state["latest_distortion"] = float(distortion.item())
            state["live_centroids"] = live
            training_state["steps"] = int(training_state["steps"]) + 1
            training_state["patches_seen"] = int(
                training_state["patches_seen"]
            ) + values[granularity].shape[0]
            training_state["training_seconds"] = (
                carried_seconds + time.perf_counter() - run_started
            )
            telemetry.write(
                json.dumps(
                    {
                        "phase": "lloyd",
                        "granularity": granularity,
                        "step": int(training_state["steps"]),
                        "granularity_iteration": int(
                            state["lloyd_iterations"]
                        ),
                        "seconds": float(
                            training_state["training_seconds"]
                        ),
                        "iteration_seconds": (
                            time.perf_counter() - iteration_started
                        ),
                        "mean_coordinate_distortion": float(
                            state["latest_distortion"]
                        ),
                        "live_centroids": live,
                        "patches": values[granularity].shape[0],
                        "patch_coordinates": values[granularity].numel(),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            telemetry.flush()
            if float(training_state["training_seconds"]) >= next_checkpoint:
                _save(
                    _checkpoint_path(
                        configuration,
                        "periodic",
                        int(training_state["steps"]),
                    ),
                    configuration=configuration,
                    states=states,
                    training_state=training_state,
                    role="periodic_evaluation",
                )
                next_checkpoint += checkpoint_interval

    total_deadline = run_started + float(
        configuration["training"]["maximum_training_seconds"]
    )
    bpe_seconds_per_granularity = float(
        codec["bpe_seconds_per_granularity"]
    )
    for granularity in sorted(states):
        state = states[granularity]
        ids, distortion = nearest_centroid_ids(
            values[granularity],
            state["centroids"],
            batch_size=batch_size,
            matmul_dtype=assignment_dtype,
        )
        sequences = ids_to_document_sequences(ids, offsets[granularity])
        merge_started = time.perf_counter()
        merges, fused = learn_bpe_merges(
            sequences,
            base_vocabulary_size=int(codec["base_vocabulary_size"]),
            maximum_merges=int(codec["maximum_bpe_merges"]),
            stop_time=min(
                total_deadline,
                merge_started + bpe_seconds_per_granularity,
            ),
        )
        state["merges"] = merges
        state["latest_distortion"] = float(distortion.item())
        state["base_token_count"] = sum(map(len, sequences))
        state["fused_token_count"] = sum(map(len, fused))
        training_state["steps"] = int(training_state["steps"]) + len(
            merges.left
        )
        training_state["training_seconds"] = (
            carried_seconds + time.perf_counter() - run_started
        )
        telemetry.write(
            json.dumps(
                {
                    "phase": "bpe",
                    "granularity": granularity,
                    "seconds": float(training_state["training_seconds"]),
                    "phase_seconds": time.perf_counter() - merge_started,
                    "merge_count": len(merges.left),
                    "base_tokens": int(state["base_token_count"]),
                    "fused_tokens": int(state["fused_token_count"]),
                    "token_reduction_fraction": 1.0
                    - state["fused_token_count"]
                    / state["base_token_count"],
                    "bits_per_fused_token": merges.bits_per_token,
                },
                sort_keys=True,
            )
            + "\n"
        )
        telemetry.flush()
        if float(training_state["training_seconds"]) >= next_checkpoint:
            _save(
                _checkpoint_path(
                    configuration,
                    "periodic",
                    int(training_state["steps"]),
                ),
                configuration=configuration,
                states=states,
                training_state=training_state,
                role="periodic_evaluation",
            )
            next_checkpoint = (
                int(
                    float(training_state["training_seconds"])
                    // checkpoint_interval
                )
                + 1
            ) * checkpoint_interval

    telemetry.close()
    final = _checkpoint_path(
        configuration,
        "final",
        int(training_state["steps"]),
    )
    _save(
        final,
        configuration=configuration,
        states=states,
        training_state=training_state,
        role="final",
    )
    return final


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prepare-initial-checkpoint", action="store_true")
    parser.add_argument("--resume", type=Path)
    arguments = parser.parse_args()
    print(
        train(
            arguments.config.expanduser().resolve(),
            prepare_initial_checkpoint=arguments.prepare_initial_checkpoint,
            resume_path=(
                None
                if arguments.resume is None
                else arguments.resume.expanduser().resolve()
            ),
        )
    )


if __name__ == "__main__":
    main()
