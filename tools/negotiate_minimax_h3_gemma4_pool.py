#!/usr/bin/env python3
"""Negotiate and measure the fixed Gemma pool without running a campaign.

This program owns connection/model discovery and bounded output-bandwidth
calibration.  Its immutable receipt is the only endpoint authority consumed by
the separate query submit/poll program.  Every calibration response or failure
is durably retained in a sibling Parquet artifact on the development machine.
"""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, NamedTuple, Sequence
import urllib.error
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

from direct_style import admit_open_file_capacity


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEPLOYMENT = ROOT / "configs/deployment/minimax_h3_gemma4_pool.json"
CALIBRATION_STAGES = (
    (1, 8),
    (4, 12),
    (8, 24),
    (16, 48),
    (32, 64),
    (64, 128),
    (128, 256),
)
CALIBRATION_PROMPT = (
    "Write a continuous sequence of concrete visual-description words. "
    "Use ordinary lowercase English words separated by one space, without "
    "numbering, headings, punctuation, repetition, or explanation. Continue "
    "until the response limit."
)
CALIBRATION_MAX_TOKENS = 192
REQUEST_TIMEOUT_SECONDS = 180.0


class ApiPaths(NamedTuple):
    continuous: str
    batch: str
    health: str
    models: str


class Runtime(NamedTuple):
    served_model_name: str
    media_root: str
    api_paths: ApiPaths
    ssh_arguments: tuple[str, ...]


class Endpoint(NamedTuple):
    name: str
    host: str
    gpu: int
    port: int


class CalibrationStage(NamedTuple):
    concurrency: int
    request_count: int


class HttpObservation(NamedTuple):
    status: int
    latency_seconds: float
    body: str
    error: str


class CalibrationResult(NamedTuple):
    endpoint_name: str
    concurrency: int
    request_ordinal: int
    request_id: str
    request_prompt: str
    request_seed: int
    request_max_tokens: int
    started_monotonic: float
    completed_monotonic: float
    started_at: str
    completed_at: str
    ttft_seconds: float
    latency_seconds: float
    completion_tokens: int
    completion_token_count_source: str
    decode_tokens_per_second: float
    http_status: int
    status: str
    response_text: str
    raw_response: str
    error: str


class StageMeasurement(NamedTuple):
    concurrency: int
    request_count: int
    success_count: int
    ttft_seconds: float
    output_tokens_per_second: float
    responses_per_second: float
    makespan_seconds: float


class EndpointMeasurement(NamedTuple):
    endpoint: Endpoint
    health: HttpObservation
    models: HttpObservation
    advertised_model_ids: tuple[str, ...]
    model_metadata_sha256: str
    stages: tuple[StageMeasurement, ...]
    rows: tuple[CalibrationResult, ...]
    admitted_max_in_flight: int


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _runtime(document: Mapping[str, Any]) -> Runtime:
    configured = document["runtime"]
    paths = configured["api_paths"]
    return Runtime(
        served_model_name=str(configured["served_model_name"]),
        media_root=str(configured["media_root"]),
        api_paths=ApiPaths(
            continuous=str(paths["continuous"]),
            batch=str(paths["batch"]),
            health=str(paths["health"]),
            models=str(paths["models"]),
        ),
        ssh_arguments=tuple(str(value) for value in configured["ssh_arguments"]),
    )


def _endpoints(document: Mapping[str, Any]) -> tuple[Endpoint, ...]:
    return tuple(
        Endpoint(
            name=str(value["name"]),
            host=str(value["host"]),
            gpu=int(value["gpu"]),
            port=int(value["port"]),
        )
        for value in document["replicas"]
    )


def _url(endpoint: Endpoint, path: str) -> str:
    return f"http://{endpoint.host}:{endpoint.port}{path}"


def _observe(url: str) -> HttpObservation:
    started = time.monotonic()
    try:
        with urllib.request.urlopen(url, timeout=8.0) as response:
            body = response.read().decode("utf-8", errors="replace")
            status = int(response.status)
        return HttpObservation(status, time.monotonic() - started, body, "")
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        return HttpObservation(
            int(error.code),
            time.monotonic() - started,
            body,
            f"http_{error.code}: {error.reason}",
        )
    except Exception as error:  # noqa: BLE001 - failure is receipt data
        return HttpObservation(
            0,
            time.monotonic() - started,
            "",
            f"{type(error).__name__}: {error}",
        )


def _model_ids(document: str) -> tuple[str, ...]:
    try:
        payload = json.loads(document)
        return tuple(str(value["id"]) for value in payload["data"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return ()


def _calibration_payload(runtime: Runtime, request_id: str) -> bytes:
    document = {
        "model": runtime.served_model_name,
        "messages": (
            {"role": "user", "content": CALIBRATION_PROMPT},
        ),
        "temperature": 0.0,
        "max_tokens": CALIBRATION_MAX_TOKENS,
        "seed": _request_seed(request_id),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    return json.dumps(document, separators=(",", ":")).encode("utf-8")


def _request_seed(request_id: str) -> int:
    return int(
        hashlib.blake2b(request_id.encode("utf-8"), digest_size=4).hexdigest(),
        16,
    )


def _stream_result(
    runtime: Runtime,
    endpoint: Endpoint,
    stage: CalibrationStage,
    request_ordinal: int,
) -> CalibrationResult:
    request_id = f"{endpoint.name}-c{stage.concurrency}-r{request_ordinal:04d}"
    started_at = datetime.now(timezone.utc)
    started = time.monotonic()
    first_token = 0.0
    completion_tokens = 0
    content: list[str] = []
    raw_lines: list[str] = []
    http_status = 0
    error_text = ""
    request = urllib.request.Request(
        _url(endpoint, runtime.api_paths.continuous),
        data=_calibration_payload(runtime, request_id),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(
            request, timeout=REQUEST_TIMEOUT_SECONDS
        ) as response:
            http_status = int(response.status)
            for encoded in response:
                line = encoded.decode("utf-8", errors="replace").strip()
                raw_lines.append(line)
                payload_text = line[5:].strip() if line.startswith("data:") else ""
                if payload_text and payload_text != "[DONE]":
                    payload = json.loads(payload_text)
                    choices = payload.get("choices", ())
                    delta = choices[0].get("delta", {}) if choices else {}
                    token_text = str(delta.get("content") or "")
                    if token_text and first_token == 0.0:
                        first_token = time.monotonic()
                    content.append(token_text)
                    usage = payload.get("usage") or {}
                    completion_tokens = max(
                        completion_tokens,
                        int(usage.get("completion_tokens") or 0),
                    )
    except urllib.error.HTTPError as error:
        http_status = int(error.code)
        raw_lines.append(error.read().decode("utf-8", errors="replace"))
        error_text = f"http_{error.code}: {error.reason}"
    except Exception as error:  # noqa: BLE001 - failure is receipt data
        error_text = f"{type(error).__name__}: {error}"
    completed = time.monotonic()
    completed_at = datetime.now(timezone.utc)
    response_text = "".join(content)
    observed_tokens = completion_tokens or len(response_text.split())
    token_count_source = "usage" if completion_tokens else "whitespace_fallback"
    ttft = (first_token - started) if first_token else 0.0
    decode_seconds = max(completed - (first_token or started), 1.0e-12)
    decode_rate = max(observed_tokens - int(bool(first_token)), 0) / decode_seconds
    return CalibrationResult(
        endpoint_name=endpoint.name,
        concurrency=stage.concurrency,
        request_ordinal=request_ordinal,
        request_id=request_id,
        request_prompt=CALIBRATION_PROMPT,
        request_seed=_request_seed(request_id),
        request_max_tokens=CALIBRATION_MAX_TOKENS,
        started_monotonic=started,
        completed_monotonic=completed,
        started_at=started_at.isoformat(),
        completed_at=completed_at.isoformat(),
        ttft_seconds=ttft,
        latency_seconds=completed - started,
        completion_tokens=observed_tokens,
        completion_token_count_source=token_count_source,
        decode_tokens_per_second=decode_rate,
        http_status=http_status,
        status="success" if not error_text else "transport_error",
        response_text=response_text,
        raw_response="\n".join(raw_lines),
        error=error_text,
    )


def _measure_stage(
    runtime: Runtime,
    endpoint: Endpoint,
    stage: CalibrationStage,
) -> tuple[StageMeasurement, tuple[CalibrationResult, ...]]:
    operation = partial(_stream_result, runtime, endpoint, stage)
    with ThreadPoolExecutor(max_workers=stage.concurrency) as executor:
        rows = tuple(executor.map(operation, range(stage.request_count)))
    successes = tuple(row for row in rows if row.status == "success")
    began = min(row.started_monotonic for row in rows)
    ended = max(row.completed_monotonic for row in rows)
    makespan = max(ended - began, 1.0e-12)
    ordered_ttft = tuple(sorted(row.ttft_seconds for row in successes))
    median_ttft = (
        ordered_ttft[len(ordered_ttft) // 2] if ordered_ttft else 0.0
    )
    measurement = StageMeasurement(
        concurrency=stage.concurrency,
        request_count=stage.request_count,
        success_count=len(successes),
        ttft_seconds=median_ttft,
        output_tokens_per_second=(
            sum(row.completion_tokens for row in successes) / makespan
        ),
        responses_per_second=len(successes) / makespan,
        makespan_seconds=makespan,
    )
    return measurement, rows


def _measure_endpoint(runtime: Runtime, endpoint: Endpoint) -> EndpointMeasurement:
    health = _observe(_url(endpoint, runtime.api_paths.health))
    models = _observe(_url(endpoint, runtime.api_paths.models))
    advertised = _model_ids(models.body)
    stages = tuple(CalibrationStage(*values) for values in CALIBRATION_STAGES)
    products = tuple(_measure_stage(runtime, endpoint, stage) for stage in stages)
    measurements = tuple(product[0] for product in products)
    rows = tuple(row for product in products for row in product[1])
    admitted = max(
        (
            value
            for value in measurements
            if value.success_count == value.request_count
        ),
        key=lambda value: (
            value.output_tokens_per_second,
            -value.concurrency,
        ),
        default=StageMeasurement(0, 0, 0, 0.0, 0.0, 0.0, 0.0),
    ).concurrency
    metadata_hash = hashlib.sha256(models.body.encode("utf-8")).hexdigest()
    return EndpointMeasurement(
        endpoint,
        health,
        models,
        advertised,
        metadata_hash,
        measurements,
        rows,
        admitted,
    )


def _atomic_bytes(destination: Path, content: bytes) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    with temporary.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, destination)
    finally:
        temporary.unlink()
    directory = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _parquet_path(output: Path) -> Path:
    return output.with_suffix(".parquet")


def _write_parquet(
    destination: Path,
    rows: Sequence[CalibrationResult],
    metadata: Mapping[str, str],
) -> None:
    table = pa.Table.from_pylist(tuple(dict(row._asdict()) for row in rows))
    table = table.replace_schema_metadata(
        {
            str(key).encode("utf-8"): str(value).encode("utf-8")
            for key, value in metadata.items()
        }
    )
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, temporary, compression="zstd")
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    try:
        os.link(temporary, destination)
    finally:
        temporary.unlink()
    directory = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _stage_document(value: StageMeasurement) -> dict[str, Any]:
    return dict(value._asdict())


def _replica_document(
    runtime: Runtime,
    measurement: EndpointMeasurement,
) -> dict[str, Any]:
    endpoint = measurement.endpoint
    return {
        "name": endpoint.name,
        "host": endpoint.host,
        "gpu": endpoint.gpu,
        "port": endpoint.port,
        "continuous_url": _url(endpoint, runtime.api_paths.continuous),
        "batch_url": _url(endpoint, runtime.api_paths.batch),
        "remote_anchor_root": runtime.media_root,
        "served_model_name": runtime.served_model_name,
        "admitted_max_in_flight": measurement.admitted_max_in_flight,
        "ssh_arguments": runtime.ssh_arguments,
        "health_http_status": measurement.health.status,
        "health_latency_seconds": measurement.health.latency_seconds,
        "models_http_status": measurement.models.status,
        "advertised_model_ids": measurement.advertised_model_ids,
        "model_metadata_sha256": measurement.model_metadata_sha256,
        "continuous_capable": measurement.health.status == 200
        and runtime.served_model_name in measurement.advertised_model_ids,
        "measurements": tuple(
            _stage_document(value) for value in measurement.stages
        ),
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, default=DEFAULT_DEPLOYMENT)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    open_file_capacity = admit_open_file_capacity(4096)
    deployment_path = arguments.deployment.expanduser().resolve()
    output = arguments.output.expanduser().resolve()
    deployment_bytes = deployment_path.read_bytes()
    deployment = json.loads(deployment_bytes)
    runtime = _runtime(deployment)
    endpoints = _endpoints(deployment)
    started = datetime.now(timezone.utc)
    with ThreadPoolExecutor(max_workers=len(endpoints)) as executor:
        measurements = tuple(executor.map(partial(_measure_endpoint, runtime), endpoints))
    negotiated = datetime.now(timezone.utc)
    calibration_spec = {
        "stages": CALIBRATION_STAGES,
        "prompt": CALIBRATION_PROMPT,
        "max_tokens": CALIBRATION_MAX_TOKENS,
        "timeout_seconds": REQUEST_TIMEOUT_SECONDS,
    }
    spec_json = json.dumps(calibration_spec, sort_keys=True, separators=(",", ":"))
    receipt_seed = "\0".join(
        (
            hashlib.sha256(deployment_bytes).hexdigest(),
            hashlib.sha256(spec_json.encode("utf-8")).hexdigest(),
            negotiated.isoformat(),
        )
    )
    receipt_id = "h3pool-" + hashlib.blake2b(
        receipt_seed.encode("utf-8"), digest_size=12
    ).hexdigest()
    receipt = {
        "format": "minimax_h3_gemma4_pool_receipt/v1",
        "receipt_id": receipt_id,
        "deployment_path": str(deployment_path),
        "deployment_configuration_sha256": hashlib.sha256(
            deployment_bytes
        ).hexdigest(),
        "negotiator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "calibration_started_at": started.isoformat(),
        "negotiated_at": negotiated.isoformat(),
        "client_open_file_capacity": open_file_capacity,
        "calibration_spec": calibration_spec,
        "calibration_spec_sha256": hashlib.sha256(
            spec_json.encode("utf-8")
        ).hexdigest(),
        "replicas": tuple(
            _replica_document(runtime, measurement)
            for measurement in measurements
        ),
    }
    all_rows = tuple(
        row for measurement in measurements for row in measurement.rows
    )
    parquet_path = _parquet_path(output)
    _write_parquet(
        parquet_path,
        all_rows,
        {
            "format": "minimax_h3_gemma4_pool_calibration/v1",
            "receipt_id": receipt_id,
            "deployment_configuration_sha256": receipt[
                "deployment_configuration_sha256"
            ],
        },
    )
    receipt["calibration_parquet"] = str(parquet_path)
    receipt["calibration_parquet_sha256"] = hashlib.sha256(
        parquet_path.read_bytes()
    ).hexdigest()
    _atomic_bytes(
        output,
        (json.dumps(receipt, indent=2) + "\n").encode("utf-8"),
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
