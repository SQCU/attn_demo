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
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
from threading import Condition, Event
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
    "collection_id",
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
    aggregate_concurrency: int
    factorial_blocks: int


class SpanInfo(NamedTuple):
    span_id: str
    collection_id: str
    row_count: int
    joint_counts: tuple[tuple[tuple[str, str], int], ...]
    rank: int


class Work(NamedTuple):
    stage: str
    phase: str
    block: int
    ordinal: int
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


class EndpointRouter:
    def __init__(
        self,
        endpoints: Sequence[Endpoint],
        capacity: int,
        seed: int,
        output: Path,
    ) -> None:
        self.condition = Condition()
        self.endpoints = tuple(endpoints)
        self.capacity = capacity
        self.seed = seed
        self.output = output
        self.outstanding = {value.name: 0 for value in endpoints}

    def acquire(self, work: Work) -> Endpoint:
        with self.condition:
            self.condition.wait_for(
                lambda: any(
                    self.outstanding[value.name] < self.capacity
                    for value in self.endpoints
                )
            )
            candidates = tuple(
                value
                for value in self.endpoints
                if self.outstanding[value.name] < self.capacity
            )
            minimum = min(self.outstanding[value.name] for value in candidates)
            tied = tuple(
                value for value in candidates if self.outstanding[value.name] == minimum
            )
            chosen = min(
                tied,
                key=lambda value: _selection_rank(
                    self.seed,
                    f"{work.stage}\0{work.phase}\0{work.ordinal}\0{value.name}",
                ),
            )
            before = dict(self.outstanding)
            self.outstanding[chosen.name] += 1
        _atomic_json(
            self.output
            / "routes"
            / work.stage
            / work.phase
            / f"part-{work.ordinal:06d}-{work.row['query_id']}.json",
            {
                "format": "minimax_h3_gemma4_route/v1",
                "stage": work.stage,
                "phase": work.phase,
                "ordinal": work.ordinal,
                "query_id": str(work.row["query_id"]),
                "candidates": tuple(value.name for value in candidates),
                "outstanding_before": before,
                "chosen_endpoint": chosen.name,
            },
        )
        return chosen

    def release(self, endpoint: Endpoint) -> None:
        with self.condition:
            self.outstanding[endpoint.name] -= 1
            self.condition.notify()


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
            int(value["aggregate_concurrency"]),
            int(value["factorial_blocks"]),
        )
        for value in profile["stages"]
    )


def _selection_rank(seed: int, identity: str) -> int:
    operand = f"{seed}\0{identity}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(operand, digest_size=16).digest(), "big")


def _campaign_paths(profile: Mapping[str, Any]) -> tuple[Path, ...]:
    campaign_root = Path(str(profile["campaign_root"]))
    return tuple(sorted(campaign_root.glob(str(profile["request_parts_glob"]))))


def _span_inventory(profile: Mapping[str, Any]) -> tuple[SpanInfo, ...]:
    row_counts: dict[str, int] = {}
    collections: dict[str, str] = {}
    joints: dict[str, dict[tuple[str, str], int]] = {}
    joint_columns = tuple(str(value) for value in profile["joint_balance_columns"])
    for path in _campaign_paths(profile):
        columns = ("span_id", "collection_id", *joint_columns)
        rows = pq.read_table(path, columns=list(columns)).to_pylist()
        for row in rows:
            span = str(row["span_id"])
            cell = (str(row[joint_columns[0]]), str(row[joint_columns[1]]))
            row_counts[span] = row_counts.get(span, 0) + 1
            collections[span] = str(row["collection_id"])
            span_joints = joints.setdefault(span, {})
            span_joints[cell] = span_joints.get(cell, 0) + 1
    seed = int(profile["selection_seed"])
    expected = int(profile["requests_per_span"])
    inventory = tuple(
        SpanInfo(
            span,
            collections[span],
            row_counts[span],
            tuple(sorted(joints[span].items())),
            _selection_rank(seed, span),
        )
        for span in sorted(joints)
        if row_counts[span] == expected
    )
    if not inventory:
        raise RuntimeError("campaign has no complete request spans")
    return inventory


def _select_work(
    profile: Mapping[str, Any],
    stages: Sequence[Stage],
) -> tuple[Work, ...]:
    inventory = _span_inventory(profile)
    by_id = {value.span_id: value for value in inventory}
    collections = tuple(sorted({value.collection_id for value in inventory}))
    joint_cells = tuple(
        sorted({cell for value in inventory for cell, _count in value.joint_counts})
    )
    unused = {value.span_id for value in inventory}
    block_size = int(profile["measurement_block_spans"])
    blocks: list[tuple[str, ...]] = []
    for block_ordinal in range(int(profile["measurement_block_count"])):
        quotas = {value: block_size // len(collections) for value in collections}
        for offset in range(block_size % len(collections)):
            quotas[collections[(block_ordinal + offset) % len(collections)]] += 1
        chosen: list[str] = []
        chosen_by_collection = {value: 0 for value in collections}
        joint: dict[tuple[str, str], int] = {}
        while len(chosen) < block_size:
            target = (len(chosen) + 1) * int(profile["requests_per_span"]) / 25.0
            candidates = tuple(
                by_id[span]
                for span in unused
                if chosen_by_collection[by_id[span].collection_id]
                < quotas[by_id[span].collection_id]
            )
            def score(value: SpanInfo) -> tuple[float, int, str]:
                additions = dict(value.joint_counts)
                loss = sum(
                    (joint.get(cell, 0) + additions.get(cell, 0) - target) ** 2
                    for cell in joint_cells
                )
                return loss, value.rank, value.span_id
            selected = min(candidates, key=score)
            chosen.append(selected.span_id)
            unused.remove(selected.span_id)
            chosen_by_collection[selected.collection_id] += 1
            for cell, count in selected.joint_counts:
                joint[cell] = joint.get(cell, 0) + count
        blocks.append(tuple(chosen))
    warmup_spans: dict[str, tuple[str, ...]] = {}
    maximum = int(profile["maximum_warmup_spans_per_stage"])
    seed = int(profile["selection_seed"])
    for stage in stages:
        ordered = sorted(
            (by_id[span] for span in unused),
            key=lambda value: (
                _selection_rank(seed, f"{stage.name}\0{value.span_id}"),
                value.span_id,
            ),
        )
        warmup_spans[stage.name] = tuple(value.span_id for value in ordered[:maximum])
        unused.difference_update(warmup_spans[stage.name])
    blocks_by_stage: dict[str, tuple[tuple[str, ...], ...]] = {}
    cursor = 0
    for stage in stages:
        blocks_by_stage[stage.name] = tuple(blocks[cursor : cursor + stage.factorial_blocks])
        cursor += stage.factorial_blocks
    selected_spans = set().union(
        *(set(value) for value in blocks),
        *(set(value) for value in warmup_spans.values()),
    )
    rows_by_span: dict[str, list[Mapping[str, Any]]] = {
        span: [] for span in selected_spans
    }
    for path in _campaign_paths(profile):
        for row in pq.read_table(path, columns=list(REQUEST_COLUMNS)).to_pylist():
            span = str(row["span_id"])
            if span in rows_by_span:
                rows_by_span[span].append(row)
    work: list[Work] = []
    for stage in stages:
        ordinal = 0
        for span in warmup_spans[stage.name]:
            for row in sorted(rows_by_span[span], key=lambda value: str(value["query_id"])):
                work.append(Work(stage.name, "warmup", -1, ordinal, row))
                ordinal += 1
        ordinal = 0
        for block, spans in enumerate(blocks_by_stage[stage.name]):
            for span in spans:
                for row in sorted(rows_by_span[span], key=lambda value: str(value["query_id"])):
                    work.append(Work(stage.name, "measure", block, ordinal, row))
                    ordinal += 1
    return tuple(work)


def _work_document(value: Work) -> dict[str, Any]:
    return {
        "stage": value.stage,
        "phase": value.phase,
        "block": value.block,
        "ordinal": value.ordinal,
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
    endpoint: Endpoint,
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
        endpoint.continuous_url,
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
        endpoint.name,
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
    endpoint: Endpoint,
    model: str,
    profile: Mapping[str, Any],
    output: Path,
) -> StreamResult:
    result = _stream_request(work, endpoint, model, profile)
    destination = (
        output
        / "responses"
        / work.stage
        / work.phase
        / f"part-{work.ordinal:06d}-{result.query_id}.json"
    )
    _atomic_json(destination, _result_document(result))
    return result


def _run_work(
    work: Sequence[Work],
    aggregate_concurrency: int,
    endpoints: Sequence[Endpoint],
    model: str,
    profile: Mapping[str, Any],
    output: Path,
) -> tuple[StreamResult, ...]:
    router = EndpointRouter(
        endpoints,
        math.ceil(aggregate_concurrency / len(endpoints)),
        int(profile["routing_seed"]),
        output,
    )
    def operation(value: Work) -> StreamResult:
        endpoint = router.acquire(value)
        try:
            return _publish_request(value, endpoint, model, profile, output)
        finally:
            router.release(endpoint)
    with ThreadPoolExecutor(
        max_workers=aggregate_concurrency
    ) as executor:
        return tuple(executor.map(operation, work))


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
    deltas: list[float] = []
    for values in grouped.values():
        ordered = sorted(values, key=lambda value: value.captured_monotonic)
        if len(ordered) < 2:
            continue
        if any(current.value < previous.value for previous, current in zip(ordered, ordered[1:])):
            raise RuntimeError(f"counter reset during stage: {metric}")
        deltas.append(ordered[-1].value - ordered[0].value)
    return sum(deltas)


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
        "aggregate_client_concurrency": stage.aggregate_concurrency,
        "endpoint_count": len({value.endpoint for value in measured}),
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


def _expected_server_argv(
    deployment: Mapping[str, Any], replica: Mapping[str, Any]
) -> tuple[str, ...]:
    runtime = deployment["runtime"]
    arguments = tuple(
        str(item)
        for argument in runtime["server_arguments"]
        for item in argument
    )
    return (
        str(runtime["executable"]),
        "serve",
        str(runtime["model_path"]),
        "--served-model-name",
        str(runtime["served_model_name"]),
        "--port",
        str(replica["port"]),
        *arguments,
    )


def _remote_process(
    deployment: Mapping[str, Any], replica: Mapping[str, Any]
) -> dict[str, Any]:
    runtime = deployment["runtime"]
    pid_path = f"{runtime['service_root']}/{replica['name']}.pid"
    environment_names = (
        "CUDA_VISIBLE_DEVICES",
        "VLLM_CACHE_ROOT",
        *(str(name) for name, _value in runtime["environment"]),
    )
    script = (
        "import json,os,pathlib;"
        f"p=pathlib.Path({pid_path!r});"
        f"names={environment_names!r};"
        "pid=int(p.read_text().splitlines()[0]);"
        "root=pathlib.Path('/proc')/str(pid);"
        "argv=[x.decode(errors='replace') for x in root.joinpath('cmdline').read_bytes().split(b'\\0') if x];"
        "all_env=dict(x.decode(errors='replace').split('=',1) for x in root.joinpath('environ').read_bytes().split(b'\\0') if b'=' in x);"
        "env={name:all_env.get(name) for name in names};"
        "print(json.dumps({'pid':pid,'argv':argv,'environment':env,'exe':os.readlink(root/'exe'),'start_ticks':root.joinpath('stat').read_text().split()[21]}))"
    )
    command = (
        "ssh",
        *(str(value) for value in runtime["ssh_arguments"]),
        str(replica["host"]),
        shlex.join(("python3", "-c", script)),
    )
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        return {"error": completed.stderr.strip(), "ssh_argv": command}
    document = json.loads(completed.stdout)
    return {**document, "ssh_argv": command}


def _observe_endpoints(
    deployment: Mapping[str, Any],
    endpoints: Sequence[Endpoint],
    output: Path,
) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    replicas = {str(value["name"]): value for value in deployment["replicas"]}
    served_model = str(deployment["runtime"]["served_model_name"])
    for endpoint in endpoints:
        replica = replicas[endpoint.name]
        health = _observe(endpoint.health_url)
        models = _observe(endpoint.models_url)
        process = _remote_process(deployment, replica)
        expected_argv = _expected_server_argv(deployment, replica)
        actual_argv = tuple(str(value) for value in process.get("argv", ()))
        model_ids: tuple[str, ...] = ()
        try:
            model_ids = tuple(str(value["id"]) for value in json.loads(models.body)["data"])
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
        expected_environment = {
            "CUDA_VISIBLE_DEVICES": ",".join(str(value) for value in endpoint.gpus),
            "VLLM_CACHE_ROOT": f"{deployment['runtime']['service_root']}/cache/{endpoint.name}",
            **{
                str(name): str(value)
                for name, value in deployment["runtime"]["environment"]
            },
        }
        actual_environment = process.get("environment", {})
        admitted = (
            health.status == 200
            and models.status == 200
            and served_model in model_ids
            and tuple(actual_argv[-len(expected_argv) :]) == expected_argv
            and all(actual_environment.get(name) == value for name, value in expected_environment.items())
        )
        row = {
            "endpoint": endpoint.name,
            "host": endpoint.host,
            "gpus": endpoint.gpus,
            "health": dict(health._asdict()),
            "models": dict(models._asdict()),
            "models_sha256": _sha256_bytes(models.body.encode("utf-8")),
            "model_ids": model_ids,
            "expected_server_argv": expected_argv,
            "live_process": process,
            "expected_environment": expected_environment,
            "admitted": admitted,
        }
        _atomic_json(output / "observations" / f"{endpoint.name}.json", row)
        rows.append(row)
    if not all(value["admitted"] for value in rows):
        _atomic_json(output / "preflight-abort.json", {"endpoints": rows})
        raise RuntimeError("endpoint preflight did not match deployment authority")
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
    work = _select_work(profile, stages)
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
    observations = _observe_endpoints(deployment, endpoints, output)
    summaries: list[dict[str, Any]] = []
    all_results: list[StreamResult] = []
    for stage in stages:
        selected = tuple(value for value in work if value.stage == stage.name)
        warmup_count = stage.aggregate_concurrency
        warmup = tuple(value for value in selected if value.phase == "warmup")[:warmup_count]
        measured = tuple(value for value in selected if value.phase == "measure")
        warmup_results = _run_work(
            warmup,
            stage.aggregate_concurrency,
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
                stage.aggregate_concurrency,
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
