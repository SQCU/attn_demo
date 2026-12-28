"""Run or profile the configured task-basis training policy and evaluation."""

from __future__ import annotations

import argparse
import cProfile
from contextlib import ExitStack
import io
from pathlib import Path
import pstats
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import LoadedConfiguration, load_configuration
from codec.task_basis_checkpoint_state import task_basis_checkpoint_policy
from src.artifact_publication import write_json_atomic
from tools.eval_sit_task_basis_training_series import evaluate_training_series
from tools.train_sit_task_basis import train as train_autoencoder
from tools.train_sit_task_basis_autoembedding import (
    train as train_autoembedding,
)


def _dispatch_training(loaded_configuration: LoadedConfiguration) -> Path:
    match task_basis_checkpoint_policy(loaded_configuration.values):
        case "complete_autoencoder":
            return train_autoencoder(loaded_configuration)
        case "production_autoembedding":
            return train_autoembedding(loaded_configuration)


def run_task_basis_training(
    loaded_configuration: LoadedConfiguration,
) -> Path:
    """Execute the declared algorithm and evaluate its retained checkpoints."""

    _dispatch_training(loaded_configuration)
    return evaluate_training_series(
        ROOT / str(loaded_configuration.values["checkpoint"]["directory"]),
        loaded_configuration,
        "cuda:0",
    )


def profile_task_basis_training(
    configuration_path: Path,
    output_directory: Path,
    *,
    gpu_trace: bool,
    trace_warmup_updates: int,
    trace_active_updates: int,
) -> Path:
    """Observe the normal trainer with cProfile and optional device tracing."""

    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook

    loaded = load_configuration(configuration_path)
    output_directory.mkdir(parents=True, exist_ok=True)
    profile = cProfile.Profile()
    started = time.perf_counter()

    def retain_device_trace(device_profile) -> None:
        device_profile.export_chrome_trace(str(output_directory / "device_trace.json"))
        (output_directory / "device_summary.txt").write_text(
            device_profile.key_averages().table(
                sort_by="self_device_time_total",
                row_limit=100,
            )
        )

    with ExitStack() as observers:
        observers.enter_context(profile)
        if gpu_trace:
            device_profile = observers.enter_context(
                torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    schedule=torch.profiler.schedule(
                        wait=0,
                        warmup=trace_warmup_updates,
                        active=trace_active_updates,
                        repeat=1,
                    ),
                    on_trace_ready=retain_device_trace,
                )
            )
            handle = register_optimizer_step_post_hook(
                lambda *_: device_profile.step()
            )
            observers.callback(handle.remove)
        checkpoint = _dispatch_training(loaded)
    elapsed = time.perf_counter() - started
    profile.dump_stats(output_directory / "training.prof")
    report = io.StringIO()
    stats = pstats.Stats(profile, stream=report)
    stats.sort_stats("cumulative").print_stats(100)
    stats.sort_stats("tottime").print_stats(100)
    (output_directory / "training.txt").write_text(report.getvalue())
    profile_path = output_directory / "profile.json"
    write_json_atomic(
        profile_path,
        {
            "configuration": str(configuration_path),
            "final_checkpoint": str(checkpoint),
            "elapsed_seconds_including_initialization_and_publication": elapsed,
            "telemetry": loaded.values["telemetry"]["path"],
            "scope": "normal trainer; actual FP32 accumulation and optimizer updates; CPU call profiling",
            "gpu_trace": gpu_trace,
            "trace_warmup_updates": trace_warmup_updates,
            "trace_active_updates": trace_active_updates,
            "device_trace_retained": (output_directory / "device_trace.json").is_file(),
        },
        indent=2,
    )
    return profile_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        metavar="OUTPUT",
        help="Profile the normal trainer into OUTPUT instead of running evaluation.",
    )
    parser.add_argument(
        "--gpu-trace",
        action="store_true",
        help="Observe actual optimizer intervals without adding training updates.",
    )
    parser.add_argument(
        "--trace-warmup-updates",
        type=int,
        default=1,
        help="Warm up the observer for this many actual updates before recording.",
    )
    parser.add_argument(
        "--trace-active-updates",
        type=int,
        default=1,
        help="Record this many actual updates after observer warmup.",
    )
    arguments = parser.parse_args()
    if arguments.profile is not None:
        print(
            profile_task_basis_training(
                arguments.configuration,
                arguments.profile,
                gpu_trace=arguments.gpu_trace,
                trace_warmup_updates=arguments.trace_warmup_updates,
                trace_active_updates=arguments.trace_active_updates,
            )
        )
    else:
        print(run_task_basis_training(load_configuration(arguments.configuration)))


match __name__:
    case "__main__":
        main()
    case _:
        pass
