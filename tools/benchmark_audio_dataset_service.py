"""Measure real sampled audio delivery through the deployed data service."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path
import sys
import time
from typing import NamedTuple

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.audio_media import (
    compile_uniform_audio_clip_schedule,
    load_audio_media_population,
    pack_audio_clips,
)
from src.data.dataset_service import dataset_client_metrics, dataset_service_metrics
from src.artifact_publication import write_json_atomic
from codec.metric_figure_rendering import (
    MetricFigureLayout,
    MetricSeries,
    write_metric_grid,
)
from tools.audio_rate_authority_configuration import (
    load_audio_rate_authority_configurations,
)


REPORT_FORMAT = "audio_dataset_service_relation_v1"


class AudioDeliveryMeasurement(NamedTuple):
    byte_count: float
    elapsed_seconds: float
    energy: float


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
    delta = {}
    for name in before.keys() & after.keys():
        match before[name], after[name]:
            case (float() | int()) as prior, (float() | int()) as current:
                delta[name] = float(current) - float(prior)
            case _:
                pass
    return delta


def _receive_audio_clip(
    population,
    durations_seconds: tuple[int, ...],
    sampling_seed: int,
    device: torch.device,
    source_identity: int,
) -> AudioDeliveryMeasurement:
    schedule = compile_uniform_audio_clip_schedule(
        torch.tensor((source_identity,), dtype=torch.int64),
        population,
        durations_seconds=durations_seconds,
        sampling_seed=sampling_seed,
    )
    byte_count = float(
        int(schedule.duration_samples[0])
        * population.channel_count
        * torch.float32.itemsize
    )
    started = time.perf_counter()
    clips = pack_audio_clips(population, schedule, device=device)
    energy = clips.samples.values.to(torch.float32).square().sum()
    match device.type:
        case "cuda":
            torch.cuda.synchronize(device)
        case _:
            pass
    return AudioDeliveryMeasurement(
        byte_count,
        time.perf_counter() - started,
        float(energy),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--source-member", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--concurrency", type=int, nargs="+", required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--first-source-identity", type=int, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    authority = load_audio_rate_authority_configurations(
        arguments.configuration,
        arguments.source_member,
    )
    match authority:
        case _, source:
            pass
    match source:
        case {
            "rate_authority": {
                "duration_classes_seconds": list() as durations_seconds,
                "sampling_seed": int() as sampling_seed,
            },
        }:
            pass
        case values:
            raise TypeError(f"unsupported benchmark configuration {values!r}")
    population = load_audio_media_population(*authority)
    device = torch.device(arguments.device)
    durations = tuple(int(value) for value in durations_seconds)
    relations = []
    next_source_identity = arguments.first_source_identity
    for concurrency in arguments.concurrency:
        keys = tuple(
            range(
                next_source_identity,
                next_source_identity + concurrency * arguments.rounds,
            )
        )
        next_source_identity += len(keys)

        client_before = dataset_client_metrics(population.dataset)
        services_before = dataset_service_metrics(population.dataset)
        wall_started = time.perf_counter()
        cpu_started = time.process_time()
        with ThreadPoolExecutor(max_workers=concurrency) as workers:
            received = tuple(
                workers.map(
                    _receive_audio_clip,
                    repeat(population),
                    repeat(durations),
                    repeat(sampling_seed),
                    repeat(device),
                    keys,
                )
            )
        wall = time.perf_counter() - wall_started
        cpu = time.process_time() - cpu_started
        client_after = dataset_client_metrics(population.dataset)
        services_after = dataset_service_metrics(population.dataset)
        byte_counts = torch.tensor(
            [item.byte_count for item in received], dtype=torch.float64
        )
        seconds = torch.tensor(
            [item.elapsed_seconds for item in received],
            dtype=torch.float64,
        )
        goodput = byte_counts / seconds
        relations.append(
            {
                "concurrent_clients": concurrency,
                "source_identities": list(keys),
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
                        strict=True,
                    )
                ],
                "device_energy": _distribution(
                    torch.tensor(
                        [item.energy for item in received], dtype=torch.float64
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
    write_json_atomic(report_path, report, indent=2)
    x_values = tuple(
        float(relation["concurrent_clients"]) for relation in relations
    )
    center_values = tuple(
        float(relation["aggregate_goodput_bytes_per_second"])
        for relation in relations
    )
    deviations = tuple(
        float(relation["client_goodput_bytes_per_second"]["variance"])
        ** 0.5
        for relation in relations
    )
    write_metric_grid(
        output / "dataset_service_goodput.png",
        (
            MetricSeries(
                "Audio dataset service goodput",
                "concurrent clients",
                x_values,
                center_values,
                tuple(
                    center - deviation
                    for center, deviation in zip(
                        center_values,
                        deviations,
                        strict=True,
                    )
                ),
                tuple(
                    center + deviation
                    for center, deviation in zip(
                        center_values,
                        deviations,
                        strict=True,
                    )
                ),
            ),
        ),
        MetricFigureLayout(1, 1, 960, 540),
        heading="Real-loader dataset-service transport",
    )
    print(report_path)


match __name__:
    case "__main__":
        main()
    case _:
        pass
