"""Profile the actual configured training policy, including optimizer updates.

The normal trainer owns sampling, FP32 gradient accumulation, scheduling,
checkpointing and telemetry. This command only observes that execution.
"""
from __future__ import annotations

import argparse
import cProfile
import io
from pathlib import Path
import pstats
import sys
import time
from contextlib import ExitStack

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import load_configuration
from codec.task_basis_checkpoint_state import task_basis_checkpoint_policy
from src.artifact_publication import write_json_atomic
from tools.train_sit_task_basis import train as train_autoencoder
from tools.train_sit_task_basis_autoembedding import train as train_autoembedding


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--gpu-trace', action='store_true',
                        help='Observe actual optimizer intervals without adding training updates.')
    parser.add_argument('--trace-warmup-updates', type=int, default=1,
                        help='Warm up the observer for this many actual updates before recording.')
    parser.add_argument('--trace-active-updates', type=int, default=1,
                        help='Record this many actual updates after observer warmup.')
    args = parser.parse_args()
    loaded = load_configuration(args.configuration)
    args.output.mkdir(parents=True, exist_ok=True)
    profile = cProfile.Profile()
    started = time.perf_counter()
    def retain_device_trace(device_profile):
        device_profile.export_chrome_trace(str(args.output / 'device_trace.json'))
        (args.output / 'device_summary.txt').write_text(
            device_profile.key_averages().table(sort_by='self_device_time_total', row_limit=100)
        )

    with ExitStack() as observers:
        observers.enter_context(profile)
        if args.gpu_trace:
            device_profile = observers.enter_context(torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                schedule=torch.profiler.schedule(
                    wait=0, warmup=args.trace_warmup_updates,
                    active=args.trace_active_updates, repeat=1,
                ),
                on_trace_ready=retain_device_trace,
            ))
            handle = register_optimizer_step_post_hook(
                lambda *_: device_profile.step()
            )
            observers.callback(handle.remove)
        match task_basis_checkpoint_policy(loaded.values):
            case 'complete_autoencoder':
                checkpoint = train_autoencoder(loaded)
            case 'production_autoembedding':
                checkpoint = train_autoembedding(loaded)
    elapsed = time.perf_counter() - started
    profile.dump_stats(args.output / 'training.prof')
    report = io.StringIO()
    stats = pstats.Stats(profile, stream=report)
    stats.sort_stats('cumulative').print_stats(100)
    stats.sort_stats('tottime').print_stats(100)
    (args.output / 'training.txt').write_text(report.getvalue())
    write_json_atomic(args.output / 'profile.json', {
        'configuration': str(args.configuration),
        'final_checkpoint': str(checkpoint),
        'elapsed_seconds_including_initialization_and_publication': elapsed,
        'telemetry': loaded.values['telemetry']['path'],
        'scope': 'normal trainer; actual FP32 accumulation and optimizer updates; CPU call profiling',
        'gpu_trace': args.gpu_trace,
        'trace_warmup_updates': args.trace_warmup_updates,
        'trace_active_updates': args.trace_active_updates,
        'device_trace_retained': (args.output / 'device_trace.json').is_file(),
    }, indent=2)


if __name__ == '__main__':
    main()
