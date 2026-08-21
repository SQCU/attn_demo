#!/usr/bin/env python3
"""Profile aggregate Gemma output bandwidth on retained H3 image requests.

The coordinator selects one immutable, arm-independent cohort from the staged
H3 request Parquet parts, publishes that selection before transport, then
sweeps bounded per-endpoint concurrency.  Every completed response and every
Prometheus scrape is published independently so a detached run remains useful
after coordinator interruption.  Final JSON summaries count only target-
distribution completion tokens; draft tokens are reported separately.
"""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import heapq
import json
import os
from pathlib import Path
import re
from threading import Event
import time
from typing import Any, Mapping, NamedTuple, Sequence
import urllib.error
import urllib.request

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE = (
    ROOT
    / "configs/deployment/minimax_h3_gemma4_ws12_output_profile.json"
)
DEFAULT_DEPLOYMENT = (
    ROOT
    / "configs/deployment/minimax_h3_gemma4_ws12_tp2_target_only.json"
)
REQUEST_COLUMNS = (
    "query_id",
    "span_id",
    "presentation_id",
    "directive_id",
    "semantic_relation",
    "length_pair_ordinal",
    "descriptive_sentence_count",
    "requesting_sentence_count",
    "output_format",
    "sampling_seed",
    "system_prompt",
    "user_prompt",
    "prompt_sha256",
    "anchor_paths",
    "anchor_sha256",
)
PROMETHEUS_LINE = re.compile(
    r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{([^}]*)\})?\s+([^\s]+)"
)
PROMETHEUS_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"])*)"')


class Endpoint(NamedTuple):
    name: str
    host: str
    gpus: tuple[int, ...]
    continuous_url: str
    health_url: str
    models_url: str
    metrics_url: str


class Stage(NamedTuple):
    name: str
    concurrency_per_endpoint: int
    requests_per_endpoint: int


class Work(NamedTuple):
    stage: str
    phase: str
    ordinal: int
    endpoint: Endpoint
    row: Mapping[str, Any]


class HttpObservation(NamedTuple):
    status: int
    body: str
    error: str


class MetricSample(NamedTuple):
    captured_monotonic: float
    captured_at: str
    endpoint: str
    metric: str
    labels_json: str
    value: float


class StreamResult(NamedTuple):
    stage: str
    phase: str
    ordinal: int
    endpoint: str
    query_id: str
    span_id: str
    prompt_sha256: str
    sampling_seed: int
    presentation_id: str
    directive_id: str
    output_format: str
    anchor_paths: tuple[str, ...]
    started_monotonic: float
    completed_monotonic: float
    started_at: str
    completed_at: str
    http_status: int
    outcome: str
    error: str
    ttft_seconds: float | None
    e2e_seconds: float
    tpot_seconds: float | None
    completion_tokens: int | None
    prompt_tokens: int | None
    total_tokens: int | None
    stream_event_count: int
    stream_event_itl_seconds: tuple[float, ...]
    finish_reason: str
    response_content: str
    response_reasoning: str
    usage_json: str
    raw_response: str


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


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


def _atomic_json(destination: Path, value: Any) -> None:
    _atomic_bytes(
        destination,
        (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode(
            "utf-8"
        ),
    )


def _endpoints(deployment: Mapping[str, Any]) -> tuple[Endpoint, ...]:
    runtime = deployment["runtime"]
    paths = runtime["api_paths"]
    endpoints: list[Endpoint] = []
    for replica in deployment["replicas"]:
        host = str(replica["host"])
        port = int(replica["port"])
        base = f"http://{host}:{port}"
        configured_gpus = replica.get("gpus", (replica.get("gpu"),))
        endpoints.append(
            Endpoint(
                str(replica["name"]),
                host,
                tuple(int(gpu) for gpu in configured_gpus),
                base + str(paths["continuous"]),
                base + str(paths["health"]),
                base + str(paths["models"]),
                base + str(paths["metrics"]),
            )
        )
    return tuple(endpoints)


def _stages(profile: Mapping[str, Any]) -> tuple[Stage, ...]:
    return tuple(
        Stage(
            str(value["name"]),
            int(value["concurrency_per_endpoint"]),
            int(value["requests_per_endpoint"]),
        )
        for value in profile["stages"]
    )


def _selection_rank(seed: int, query_id: str) -> int:
    operand = f"{seed}\0{query_id}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(operand, digest_size=16).digest(), "big")


def _select_rows(
    profile: Mapping[str, Any],
    stages: Sequence[Stage],
    endpoint_count: int,
) -> tuple[Mapping[str, Any], ...]:
    warmup = int(profile["warmup_requests_per_endpoint"])
    needed = endpoint_count * sum(
        warmup + stage.requests_per_endpoint for stage in stages
    )
    campaign_root = Path(str(profile["campaign_root"]))
    paths = tuple(
        sorted(campaign_root.glob(str(profile["request_parts_glob"])))
    )
    seed = int(profile["selection_seed"])
    retained: list[tuple[int, str, Mapping[str, Any]]] = []
    for path in paths:
        rows = pq.read_table(path, columns=list(REQUEST_COLUMNS)).to_pylist()
        for row in rows:
            query_id = str(row["query_id"])
            rank = _selection_rank(seed, query_id)
            item = (-rank, query_id, row)
            if len(retained) < needed:
                heapq.heappush(retained, item)
            elif rank < -retained[0][0]:
                heapq.heapreplace(retained, item)
    return tuple(
        row
        for _negative_rank, _query_id, row in sorted(
            retained,
            key=lambda value: (-value[0], value[1]),
        )
    )


def _works(
    rows: Sequence[Mapping[str, Any]],
    stages: Sequence[Stage],
    endpoints: Sequence[Endpoint],
    warmup_per_endpoint: int,
) -> tuple[Work, ...]:
    cursor = 0
    work: list[Work] = []
    for stage in stages:
        for phase, per_endpoint in (
            ("warmup", warmup_per_endpoint),
            ("measure", stage.requests_per_endpoint),
        ):
            width = len(endpoints) * per_endpoint
            selected = rows[cursor : cursor + width]
            work.extend(
                Work(
                    stage.name,
                    phase,
                    ordinal,
                    endpoints[ordinal % len(endpoints)],
                    row,
                )
                for ordinal, row in enumerate(selected)
            )
            cursor += width
    return tuple(work)


def _work_document(value: Work) -> dict[str, Any]:
    return {
        "stage": value.stage,
        "phase": value.phase,
        "ordinal": value.ordinal,
        "endpoint": value.endpoint.name,
        **dict(value.row),
    }


def _observe(url: str, timeout: float = 8.0) -> HttpObservation:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return HttpObservation(
                int(response.status),
                response.read().decode("utf-8", errors="replace"),
                "",
            )
    except urllib.error.HTTPError as error:
        return HttpObservation(
            int(error.code),
            error.read().decode("utf-8", errors="replace"),
            f"http_{error.code}: {error.reason}",
        )
    except Exception as error:  # noqa: BLE001 - transport failure is evidence
        return HttpObservation(0, "", f"{type(error).__name__}: {error}")


def _metric_selected(
    name: str,
    names: frozenset[str],
    prefixes: tuple[str, ...],
) -> bool:
    return (
        name in names
        or any(name.startswith(metric + "_") for metric in names)
        or any(name.startswith(prefix) for prefix in prefixes)
    )


def _labels_json(value: str) -> str:
    labels = {
        match.group(1): json.loads(f'"{match.group(2)}"')
        for match in PROMETHEUS_LABEL.finditer(value)
    }
    return _canonical_json(labels)


def _parse_metrics(
    body: str,
    endpoint: str,
    captured_monotonic: float,
    captured_at: str,
    names: frozenset[str],
    prefixes: tuple[str, ...],
) -> tuple[MetricSample, ...]:
    samples: list[MetricSample] = []
    for line in body.splitlines():
        match = PROMETHEUS_LINE.match(line)
        if match is None or not _metric_selected(match.group(1), names, prefixes):
            continue
        try:
            number = float(match.group(3))
        except ValueError:
            continue
        samples.append(
            MetricSample(
                captured_monotonic,
                captured_at,
                endpoint,
                match.group(1),
                _labels_json(match.group(2) or ""),
                number,
            )
        )
    return tuple(samples)


def _telemetry_loop(
    stop: Event,
    endpoints: Sequence[Endpoint],
    profile: Mapping[str, Any],
    stage: str,
    output: Path,
    samples: list[MetricSample],
) -> None:
    names = frozenset(str(value) for value in profile["metric_names"])
    prefixes = tuple(str(value) for value in profile["metric_prefixes"])
    period = float(profile["telemetry_period_seconds"])
    ordinal = 0
    while True:
        captured_monotonic = time.monotonic()
        captured_at = datetime.now(timezone.utc).isoformat()
        for endpoint in endpoints:
            observed = _observe(endpoint.metrics_url)
            document = {
                "format": "minimax_h3_gemma4_prometheus_capture/v1",
                "stage": stage,
                "ordinal": ordinal,
                "captured_monotonic": captured_monotonic,
                "captured_at": captured_at,
                "endpoint": endpoint.name,
                "url": endpoint.metrics_url,
                "http_status": observed.status,
                "error": observed.error,
                "body": observed.body,
            }
            _atomic_json(
                output
                / "telemetry"
                / stage
                / f"part-{ordinal:08d}-{endpoint.name}.json",
                document,
            )
            samples.extend(
                _parse_metrics(
                    observed.body,
                    endpoint.name,
                    captured_monotonic,
                    captured_at,
                    names,
                    prefixes,
                )
            )
        ordinal += 1
        if stop.wait(period):
            break
    captured_monotonic = time.monotonic()
    captured_at = datetime.now(timezone.utc).isoformat()
    for endpoint in endpoints:
        observed = _observe(endpoint.metrics_url)
        _atomic_json(
            output
            / "telemetry"
            / stage
            / f"part-{ordinal:08d}-{endpoint.name}.json",
            {
                "format": "minimax_h3_gemma4_prometheus_capture/v1",
                "stage": stage,
                "ordinal": ordinal,
                "captured_monotonic": captured_monotonic,
                "captured_at": captured_at,
                "endpoint": endpoint.name,
                "url": endpoint.metrics_url,
                "http_status": observed.status,
                "error": observed.error,
                "body": observed.body,
            },
        )
        samples.extend(
            _parse_metrics(
                observed.body,
                endpoint.name,
                captured_monotonic,
                captured_at,
                names,
                prefixes,
            )
        )


def _message_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence):
        return "".join(
            str(item.get("text") or "")
            for item in value
            if isinstance(item, Mapping)
        )
    return str(value)


def _optional_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _payload(
    work: Work,
    model: str,
    profile: Mapping[str, Any],
) -> bytes:
    root = Path(str(profile["remote_anchor_root"]))
    content = [
        {
            "type": "image_url",
            "image_url": {"url": "file://" + str(root / str(path))},
        }
        for path in work.row["anchor_paths"]
    ]
    content.append({"type": "text", "text": str(work.row["user_prompt"])})
    document = {
        "model": model,
        "messages": (
            {"role": "system", "content": str(work.row["system_prompt"])},
            {"role": "user", "content": content},
        ),
        **dict(profile["request_policy"]),
        "seed": int(work.row["sampling_seed"]),
    }
    return _canonical_json(document).encode("utf-8")


def _stream_request(
    work: Work,
    model: str,
    profile: Mapping[str, Any],
) -> StreamResult:
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    event_times: list[float] = []
    content: list[str] = []
    reasoning: list[str] = []
    raw_lines: list[str] = []
    usage: Mapping[str, Any] = {}
    finish_reason = ""
    http_status = 0
    error_text = ""
    request = urllib.request.Request(
        work.endpoint.continuous_url,
        data=_payload(work, model, profile),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(
            request,
            timeout=float(profile["request_timeout_seconds"]),
        ) as response:
            http_status = int(response.status)
            for encoded in response:
                line = encoded.decode("utf-8", errors="replace").strip()
                raw_lines.append(line)
                payload_text = line[5:].strip() if line.startswith("data:") else ""
                if not payload_text or payload_text == "[DONE]":
                    continue
                event = json.loads(payload_text)
                usage_value = event.get("usage")
                if isinstance(usage_value, Mapping):
                    usage = usage_value
                choices = event.get("choices") or ()
                choice = choices[0] if choices else {}
                if not isinstance(choice, Mapping):
                    choice = {}
                delta = choice.get("delta") or {}
                if not isinstance(delta, Mapping):
                    delta = {}
                content_text = _message_text(delta.get("content"))
                reasoning_text = _message_text(
                    delta.get("reasoning_content") or delta.get("reasoning")
                )
                if content_text or reasoning_text:
                    event_times.append(time.monotonic())
                content.append(content_text)
                reasoning.append(reasoning_text)
                if choice.get("finish_reason") is not None:
                    finish_reason = str(choice["finish_reason"])
    except urllib.error.HTTPError as error:
        http_status = int(error.code)
        raw_lines.append(error.read().decode("utf-8", errors="replace"))
        error_text = f"http_{error.code}: {error.reason}"
    except Exception as error:  # noqa: BLE001 - transport failure is evidence
        error_text = f"{type(error).__name__}: {error}"
    completed = time.monotonic()
    completed_at = datetime.now(timezone.utc).isoformat()
    completion_tokens = _optional_int(usage.get("completion_tokens"))
    prompt_tokens = _optional_int(usage.get("prompt_tokens"))
    total_tokens = _optional_int(usage.get("total_tokens"))
    ttft = event_times[0] - started if event_times else None
    tpot = (
        (completed - event_times[0]) / (completion_tokens - 1)
        if event_times and completion_tokens is not None and completion_tokens > 1
        else None
    )
    outcome = (
        "transport_error"
        if error_text
        else "success"
        if completion_tokens is not None
        else "missing_usage"
    )
    return StreamResult(
        work.stage,
        work.phase,
        work.ordinal,
        work.endpoint.name,
        str(work.row["query_id"]),
        str(work.row["span_id"]),
        str(work.row["prompt_sha256"]),
        int(work.row["sampling_seed"]),
        str(work.row["presentation_id"]),
        str(work.row["directive_id"]),
        str(work.row["output_format"]),
        tuple(str(value) for value in work.row["anchor_paths"]),
        started,
        completed,
        started_at,
        completed_at,
        http_status,
        outcome,
        error_text,
        ttft,
        completed - started,
        tpot,
        completion_tokens,
        prompt_tokens,
        total_tokens,
        len(event_times),
        tuple(
            current - previous
            for previous, current in zip(event_times, event_times[1:])
        ),
        finish_reason,
        "".join(content),
        "".join(reasoning),
        _canonical_json(dict(usage)),
        "\n".join(raw_lines),
    )


def _result_document(value: StreamResult) -> dict[str, Any]:
    return dict(value._asdict())


def _publish_request(
    work: Work,
    model: str,
    profile: Mapping[str, Any],
    output: Path,
) -> StreamResult:
    result = _stream_request(work, model, profile)
    destination = (
        output
        / "responses"
        / work.stage
        / work.phase
        / f"part-{work.ordinal:06d}-{result.query_id}.json"
    )
    _atomic_json(destination, _result_document(result))
    return result


def _run_endpoint(
    work: Sequence[Work],
    concurrency: int,
    model: str,
    profile: Mapping[str, Any],
    output: Path,
) -> tuple[StreamResult, ...]:
    operation = lambda value: _publish_request(  # noqa: E731
        value, model, profile, output
    )
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        return tuple(executor.map(operation, work))


def _run_work(
    work: Sequence[Work],
    concurrency_per_endpoint: int,
    endpoints: Sequence[Endpoint],
    model: str,
    profile: Mapping[str, Any],
    output: Path,
) -> tuple[StreamResult, ...]:
    partitions = tuple(
        tuple(item for item in work if item.endpoint.name == endpoint.name)
        for endpoint in endpoints
    )
    operation = lambda values: _run_endpoint(  # noqa: E731
        values,
        concurrency_per_endpoint,
        model,
        profile,
        output,
    )
    with ThreadPoolExecutor(max_workers=len(endpoints)) as executor:
        products = tuple(executor.map(operation, partitions))
    return tuple(result for product in products for result in product)


def _quantile(values: Sequence[float], fraction: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean": sum(values) / len(values) if values else None,
        "p50": _quantile(values, 0.50),
        "p95": _quantile(values, 0.95),
        "p99": _quantile(values, 0.99),
        "maximum": max(values) if values else None,
    }


def _metric_values(
    samples: Sequence[MetricSample], metric: str
) -> tuple[float, ...]:
    return tuple(value.value for value in samples if value.metric == metric)


def _counter_delta(samples: Sequence[MetricSample], metric: str) -> float:
    grouped: dict[tuple[str, str], list[MetricSample]] = {}
    names = {metric, metric + "_total"}
    for sample in samples:
        if sample.metric in names:
            grouped.setdefault(
                (sample.endpoint, sample.labels_json), []
            ).append(sample)
    return sum(
        max(0.0, values[-1].value - values[0].value)
        for values in grouped.values()
        if len(values) >= 2
    )


def _stage_summary(
    stage: Stage,
    results: Sequence[StreamResult],
    samples: Sequence[MetricSample],
) -> dict[str, Any]:
    measured = tuple(value for value in results if value.phase == "measure")
    successful = tuple(value for value in measured if value.outcome == "success")
    began = min((value.started_monotonic for value in measured), default=0.0)
    ended = max((value.completed_monotonic for value in measured), default=began)
    makespan = max(ended - began, 0.0)
    output_tokens = sum(value.completion_tokens or 0 for value in successful)
    decode_seconds = sum(
        max(value.e2e_seconds - (value.ttft_seconds or 0.0), 0.0)
        for value in successful
        if value.ttft_seconds is not None
    )
    decoded_after_first = sum(
        max((value.completion_tokens or 0) - 1, 0) for value in successful
    )
    drafts = _counter_delta(samples, "vllm:spec_decode_num_drafts")
    draft_tokens = _counter_delta(
        samples, "vllm:spec_decode_num_draft_tokens"
    )
    accepted_tokens = _counter_delta(
        samples, "vllm:spec_decode_num_accepted_tokens"
    )
    return {
        "format": "minimax_h3_gemma4_output_profile_stage/v1",
        "stage": stage.name,
        "concurrency_per_endpoint": stage.concurrency_per_endpoint,
        "aggregate_client_concurrency": stage.concurrency_per_endpoint
        * len({value.endpoint for value in measured}),
        "request_count": len(measured),
        "success_count": len(successful),
        "outcome_counts": {
            outcome: sum(value.outcome == outcome for value in measured)
            for outcome in sorted({value.outcome for value in measured})
        },
        "makespan_seconds": makespan,
        "completion_tokens": output_tokens,
        "aggregate_completion_tokens_per_second": (
            output_tokens / makespan if makespan > 0.0 else None
        ),
        "aggregate_seconds_per_completion_token": (
            makespan / output_tokens if output_tokens > 0 else None
        ),
        "token_weighted_tpot_seconds": (
            decode_seconds / decoded_after_first
            if decoded_after_first > 0
            else None
        ),
        "ttft_seconds": _distribution(
            tuple(
                value.ttft_seconds
                for value in successful
                if value.ttft_seconds is not None
            )
        ),
        "tpot_seconds": _distribution(
            tuple(
                value.tpot_seconds
                for value in successful
                if value.tpot_seconds is not None
            )
        ),
        "stream_event_itl_seconds": _distribution(
            tuple(
                gap
                for value in successful
                for gap in value.stream_event_itl_seconds
            )
        ),
        "e2e_seconds": _distribution(
            tuple(value.e2e_seconds for value in successful)
        ),
        "server": {
            "running": _distribution(
                _metric_values(samples, "vllm:num_requests_running")
            ),
            "waiting": _distribution(
                _metric_values(samples, "vllm:num_requests_waiting")
            ),
            "waiting_by_reason": _distribution(
                _metric_values(samples, "vllm:num_requests_waiting_by_reason")
            ),
            "kv_cache_usage_fraction": _distribution(
                _metric_values(samples, "vllm:kv_cache_usage_perc")
            ),
            "preemptions": _counter_delta(
                samples, "vllm:num_preemptions"
            ),
            "prompt_tokens": _counter_delta(
                samples, "vllm:prompt_tokens"
            ),
            "generation_tokens": _counter_delta(
                samples, "vllm:generation_tokens"
            ),
            "speculative_drafts": drafts,
            "speculative_draft_tokens": draft_tokens,
            "speculative_accepted_tokens": accepted_tokens,
            "speculative_acceptance_rate": (
                accepted_tokens / draft_tokens if draft_tokens > 0.0 else None
            ),
            "speculative_mean_accepted_length": (
                1.0 + accepted_tokens / drafts if drafts > 0.0 else None
            ),
        },
    }


def _observe_endpoints(
    endpoints: Sequence[Endpoint], output: Path
) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for endpoint in endpoints:
        health = _observe(endpoint.health_url)
        models = _observe(endpoint.models_url)
        row = {
            "endpoint": endpoint.name,
            "host": endpoint.host,
            "gpus": endpoint.gpus,
            "health": dict(health._asdict()),
            "models": dict(models._asdict()),
            "models_sha256": _sha256_bytes(models.body.encode("utf-8")),
        }
        _atomic_json(output / "observations" / f"{endpoint.name}.json", row)
        rows.append(row)
    return tuple(rows)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--deployment", type=Path, default=DEFAULT_DEPLOYMENT)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    profile_path = arguments.configuration.expanduser().resolve()
    deployment_path = arguments.deployment.expanduser().resolve()
    output = arguments.output.expanduser().resolve()
    profile_bytes = profile_path.read_bytes()
    deployment_bytes = deployment_path.read_bytes()
    profile = json.loads(profile_bytes)
    deployment = json.loads(deployment_bytes)
    endpoints = _endpoints(deployment)
    stages = _stages(profile)
    rows = _select_rows(profile, stages, len(endpoints))
    work = _works(
        rows,
        stages,
        endpoints,
        int(profile["warmup_requests_per_endpoint"]),
    )
    selection = tuple(_work_document(value) for value in work)
    selection_json = _canonical_json(selection)
    model = str(deployment["runtime"]["served_model_name"])
    receipt = {
        "format": "minimax_h3_gemma4_output_profile_receipt/v1",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "coordinator_host": os.uname().nodename,
        "profile_configuration": str(profile_path),
        "profile_configuration_sha256": _sha256_bytes(profile_bytes),
        "deployment_configuration": str(deployment_path),
        "deployment_configuration_sha256": _sha256_bytes(deployment_bytes),
        "profile_class": deployment.get("profile_class"),
        "profiler_sha256": _sha256_bytes(Path(__file__).read_bytes()),
        "selection_sha256": _sha256_bytes(selection_json.encode("utf-8")),
        "selection_count": len(selection),
        "served_model_name": model,
        "endpoints": tuple(endpoint._asdict() for endpoint in endpoints),
    }
    _atomic_json(output / "run-receipt.json", receipt)
    _atomic_json(output / "selection.json", selection)
    observations = _observe_endpoints(endpoints, output)
    summaries: list[dict[str, Any]] = []
    all_results: list[StreamResult] = []
    for stage in stages:
        selected = tuple(value for value in work if value.stage == stage.name)
        warmup = tuple(value for value in selected if value.phase == "warmup")
        measured = tuple(value for value in selected if value.phase == "measure")
        warmup_results = _run_work(
            warmup,
            max(1, int(profile["warmup_requests_per_endpoint"])),
            endpoints,
            model,
            profile,
            output,
        )
        stop = Event()
        samples: list[MetricSample] = []
        with ThreadPoolExecutor(max_workers=1) as telemetry_executor:
            telemetry = telemetry_executor.submit(
                _telemetry_loop,
                stop,
                endpoints,
                profile,
                stage.name,
                output,
                samples,
            )
            measured_results = _run_work(
                measured,
                stage.concurrency_per_endpoint,
                endpoints,
                model,
                profile,
                output,
            )
            stop.set()
            telemetry.result()
        stage_results = (*warmup_results, *measured_results)
        all_results.extend(stage_results)
        summary = _stage_summary(stage, stage_results, samples)
        _atomic_json(output / "summaries" / f"{stage.name}.json", summary)
        summaries.append(summary)
    final = {
        **receipt,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "endpoint_observations": observations,
        "stages": summaries,
        "response_count": len(all_results),
    }
    _atomic_json(output / "profile-summary.json", final)
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
