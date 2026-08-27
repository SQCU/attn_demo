"""Measure real sampled audio delivery through the deployed data service."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
import json
import math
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
from codec.sit_configuration_io import load_configuration
from src.data.task_basis_source_case import (
    task_basis_source_member_by_name,
    task_basis_source_members_from_mapping,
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
    for name, value in after.items():
        match value:
            case float() | int():
                delta[name] = float(value) - float(before.get(name, 0))
            case _:
                pass
    return delta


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
        _svg_path_point(index, x, y)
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


def _svg_path_point(index: int, x: float, y: float) -> str:
    match index:
        case 0:
            operation = "M"
        case _:
            operation = "L"
    return f"{operation} {x:.2f} {y:.2f}"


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
    energy = clips.values.to(torch.float32).square().sum()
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
    parser.add_argument("--source-member", default="audio_chirplet")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--first-source-identity", type=int, default=6000000)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    configuration = load_configuration(arguments.configuration)
    member = task_basis_source_member_by_name(
        task_basis_source_members_from_mapping(configuration),
        arguments.source_member,
    )
    match (member.dataset_configuration, member.source_configuration):
        case (
            {
                "case": "audio_chirplet_rate_authority_datasets_v1",
                "media": dict() as media_dataset,
                "donor": dict(),
            },
            {
                "case": "audio_chirplet_codec_rate_authority_v1",
                "rate_authority": {
                    "duration_classes_seconds": list() as durations_seconds,
                    "sampling_seed": int() as sampling_seed,
                },
            } as source,
        ):
            pass
        case values:
            raise TypeError(f"unsupported benchmark configuration {values!r}")
    population = load_audio_media_population(media_dataset, source)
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


match __name__:
    case "__main__":
        main()
    case _:
        pass
