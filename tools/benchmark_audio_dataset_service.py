"""Measure real sampled audio delivery through the deployed data service."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.audio_media import (
    compile_uniform_audio_clip_schedule,
    load_audio_media_population,
    pack_audio_clips,
)
from src.data.dataset_service import dataset_client_metrics, dataset_service_metrics


REPORT_FORMAT = "audio_dataset_service_relation_v1"


def _distribution(values: torch.Tensor) -> dict[str, object]:
    return {
        "values": values.tolist(),
        "mean": float(values.mean()),
        "variance": float(values.var(unbiased=False)),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "p50": float(torch.quantile(values, 0.50)),
        "p95": float(torch.quantile(values, 0.95)),
        "p99": float(torch.quantile(values, 0.99)),
    }


def _numeric_delta(before, after) -> dict[str, float]:
    return {
        name: float(value) - float(before.get(name, 0))
        for name, value in after.items()
        if isinstance(value, (float, int))
    }


def _svg(points: list[tuple[int, float, float]]) -> str:
    width = 960
    height = 540
    margin = 72
    maximum = max(value + math.sqrt(variance) for _, value, variance in points)
    xs = [
        margin + index * (width - 2 * margin) / max(len(points) - 1, 1)
        for index in range(len(points))
    ]
    ys = [
        height - margin - value / maximum * (height - 2 * margin)
        for _, value, _ in points
    ]
    path = " ".join(
        ("M" if index == 0 else "L") + f" {x:.2f} {y:.2f}"
        for index, (x, y) in enumerate(zip(xs, ys))
    )
    labels = "".join(
        f'<text x="{x:.2f}" y="{height - 28}" text-anchor="middle" fill="white">'
        f"{count} clients</text>"
        for x, (count, _, _) in zip(xs, points)
    )
    circles = "".join(
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="#4fb3ff"/>'
        for x, y in zip(xs, ys)
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="#111827"/>'
        '<text x="72" y="42" fill="white" font-size="24">Audio dataset service goodput</text>'
        f'<path d="{path}" fill="none" stroke="#4fb3ff" stroke-width="4"/>{circles}{labels}'
        '<text transform="translate(22 360) rotate(-90)" fill="white">bytes / second</text></svg>'
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-configuration", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--sample-key-start", type=int, default=6000000)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    values = json.loads(arguments.data_configuration.read_text())["config"]
    population = load_audio_media_population(values["dataset"])
    device = torch.device(arguments.device)
    relations = []
    next_sample = arguments.sample_key_start
    for concurrency in arguments.concurrency:
        keys = tuple(
            range(next_sample, next_sample + concurrency * arguments.rounds)
        )
        next_sample += len(keys)

        def receive(sample_key: int) -> tuple[float, float, float]:
            schedule = compile_uniform_audio_clip_schedule(
                torch.tensor((sample_key,), dtype=torch.int64),
                population,
                durations_seconds=tuple(
                    int(value) for value in values["durations_seconds"]
                ),
                sampling_seed=int(values["sampling_seed"]),
            )
            byte_count = float(
                int(schedule.duration_samples[0])
                * population.channel_count
                * torch.float32.itemsize
            )
            started = time.perf_counter()
            clips = pack_audio_clips(population, schedule, device=device)
            energy = clips.values.to(torch.float32).square().sum()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            return byte_count, elapsed, float(energy)

        client_before = dataset_client_metrics(population.dataset)
        services_before = dataset_service_metrics(population.dataset)
        wall_started = time.perf_counter()
        cpu_started = time.process_time()
        with ThreadPoolExecutor(max_workers=concurrency) as workers:
            received = tuple(workers.map(receive, keys))
        wall = time.perf_counter() - wall_started
        cpu = time.process_time() - cpu_started
        client_after = dataset_client_metrics(population.dataset)
        services_after = dataset_service_metrics(population.dataset)
        byte_counts = torch.tensor(
            [item[0] for item in received], dtype=torch.float64
        )
        seconds = torch.tensor([item[1] for item in received], dtype=torch.float64)
        goodput = byte_counts / seconds
        relations.append(
            {
                "concurrent_clients": concurrency,
                "sample_keys": list(keys),
                "bytes": _distribution(byte_counts),
                "client_seconds": _distribution(seconds),
                "client_goodput_bytes_per_second": _distribution(goodput),
                "aggregate_goodput_bytes_per_second": float(
                    byte_counts.sum() / wall
                ),
                "wall_seconds": wall,
                "client_process_cpu_seconds": cpu,
                "client_cpu_core_fraction": cpu / wall,
                "client_transport": _numeric_delta(
                    client_before,
                    client_after,
                ),
                "service_transport": [
                    _numeric_delta(before, after)
                    for before, after in zip(
                        services_before,
                        services_after,
                    )
                ],
                "device_energy": _distribution(
                    torch.tensor(
                        [item[2] for item in received], dtype=torch.float64
                    )
                ),
            }
        )
    output = arguments.output_directory
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "format": REPORT_FORMAT,
        "dataset": population.dataset.descriptor.identity,
        "digest": population.dataset.descriptor.digest,
        "reachable_replica_count": len(population.dataset.replicas),
        "desired_replica_count": population.dataset.desired_replica_count,
        "replicas": [list(endpoint) for endpoint in population.dataset.replicas],
        "final_service_metrics": dataset_service_metrics(population.dataset),
        "relations": relations,
    }
    report_path = output / "dataset_service.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    points = [
        (
            relation["concurrent_clients"],
            relation["aggregate_goodput_bytes_per_second"],
            relation["client_goodput_bytes_per_second"]["variance"],
        )
        for relation in relations
    ]
    (output / "dataset_service_goodput.svg").write_text(_svg(points))
    print(report_path)


if __name__ == "__main__":
    main()
