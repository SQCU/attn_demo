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
    args = parser.parse_args()
    loaded = load_configuration(args.configuration)
    args.output.mkdir(parents=True, exist_ok=True)
    profile = cProfile.Profile()
    started = time.perf_counter()
    with profile:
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
    }, indent=2)


if __name__ == '__main__':
    main()
