#!/usr/bin/env python3
"""Run the immutable Minimax H3 anime query pool against the Gemma replicas.

The Mac remains the authority for requests and results.  A replica sees only
the finite start/middle/end anchor tree, while every completed transport batch
is published locally as a no-clobber Parquet part.  Scheduling is by immutable
``(span, presentation)`` groups so the forty requests derived from one span
remain on one replica and reuse its multimodal prefix cache.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterable, Mapping, NamedTuple, Sequence
import urllib.error
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.minimax_h3_query_campaign import compile_continuation_requests


class Replica(NamedTuple):
    name: str
    host: str
    url: str
    remote_anchor_root: str
    model: str
    lanes: int
    deployment_sha256: str
    receipt_id: str


class RequestGroup(NamedTuple):
    ordinal: int
    span_id: str
    presentation_id: str
    replica: Replica
    rows: tuple[dict[str, Any], ...]


class TransportResult(NamedTuple):
    raw_response: str
    parsed_text: str
    error: str
    http_status: int
    retryable: bool


class RetryAttempt(NamedTuple):
    ordinal: int
    delay_seconds: float


class LaneProgram(NamedTuple):
    replica: Replica
    groups: tuple[RequestGroup, ...]


class RunContext(NamedTuple):
    campaign: Mapping[str, Any]
    artifact_root: Path
    replicas: tuple[Replica, ...]


def _configuration_path(value: str | Path, base: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _replicas(campaign: Mapping[str, Any]) -> tuple[Replica, ...]:
    receipt_path = _configuration_path(str(campaign["labeler"]["pool_receipt"]))
    receipt = _read_json(receipt_path)
    return tuple(
        Replica(
            name=str(row["name"]),
            host=str(row["host"]),
            url=str(row["continuous_url"]),
            remote_anchor_root=str(row["remote_anchor_root"]),
            model=str(row["served_model_name"]),
            lanes=int(row["admitted_max_in_flight"]),
            deployment_sha256=str(receipt["deployment_configuration_sha256"]),
            receipt_id=str(receipt["receipt_id"]),
        )
        for row in receipt["replicas"]
    )


def _artifact_root(campaign: Mapping[str, Any]) -> Path:
    return _configuration_path(str(campaign["artifact_root"]))


def _atomic_parquet(
    destination: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    metadata: Mapping[str, str],
) -> bool:
    """Publish one immutable part; return False when it already exists."""

    if destination.exists():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist([dict(row) for row in rows])
    encoded = {
        str(key).encode("utf-8"): str(value).encode("utf-8")
        for key, value in metadata.items()
    }
    table = table.replace_schema_metadata(encoded)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    pq.write_table(table, temporary, compression="zstd")
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    try:
        os.link(temporary, destination)
    except FileExistsError:
        temporary.unlink()
        return False
    temporary.unlink()
    directory = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return True


def _parquet_rows(directory: Path) -> Iterable[dict[str, Any]]:
    for path in sorted(directory.glob("part-*.parquet")):
        yield from pq.read_table(path).to_pylist()


def _completed_query_ids(directory: Path) -> frozenset[str]:
    identifiers: set[str] = set()
    for path in sorted(directory.glob("part-*.parquet")):
        rows = pq.read_table(path, columns=("query_id", "status")).to_pylist()
        identifiers.update(
            str(row["query_id"]) for row in rows if row["status"] == "success"
        )
    return frozenset(identifiers)


def _replica_index(span_id: str, replica_count: int) -> int:
    digest = hashlib.blake2b(span_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % replica_count


def _group_requests(
    rows: Sequence[dict[str, Any]], replicas: Sequence[Replica]
) -> tuple[RequestGroup, ...]:
    ordered = sorted(
        rows,
        key=lambda row: (
            str(row["span_id"]),
            str(row["presentation_id"]),
            str(row["directive_id"]),
            int(row["sentence_count"]),
            str(row["query_id"]),
        ),
    )
    grouped: list[RequestGroup] = []
    current_key: tuple[str, str] | None = None
    current_rows: list[dict[str, Any]] = []
    for row in ordered:
        key = (str(row["span_id"]), str(row["presentation_id"]))
        if current_key is not None and key != current_key:
            replica = replicas[_replica_index(current_key[0], len(replicas))]
            grouped.append(
                RequestGroup(
                    ordinal=len(grouped),
                    span_id=current_key[0],
                    presentation_id=current_key[1],
                    replica=replica,
                    rows=tuple(current_rows),
                )
            )
            current_rows = []
        current_key = key
        current_rows.append(row)
    if current_key is not None:
        replica = replicas[_replica_index(current_key[0], len(replicas))]
        grouped.append(
            RequestGroup(
                ordinal=len(grouped),
                span_id=current_key[0],
                presentation_id=current_key[1],
                replica=replica,
                rows=tuple(current_rows),
            )
        )
    return tuple(grouped)


def _remote_file_url(replica: Replica, anchor_path: str) -> str:
    relative = Path(anchor_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"anchor path must be artifact-relative: {anchor_path}")
    return "file://" + str(Path(replica.remote_anchor_root) / relative)


def _payload(
    row: Mapping[str, Any], replica: Replica, labeler: Mapping[str, Any]
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {
            "type": "image_url",
            "image_url": {"url": _remote_file_url(replica, str(anchor_path))},
        }
        for anchor_path in row["anchor_paths"]
    ]
    content.extend(
        (
            {"type": "text", "text": str(row["prefix_prompt"])},
            {"type": "text", "text": str(row["suffix_prompt"])},
        )
    )
    return {
        "model": replica.model,
        "messages": (
            {"role": "system", "content": str(row["system_prompt"])},
            {"role": "user", "content": content},
        ),
        "temperature": float(labeler["temperature"]),
        "top_p": float(labeler["top_p"]),
        "max_tokens": int(labeler["max_tokens"]),
        "seed": int(row["sampling_seed"]),
    }


def _response_text(response: Mapping[str, Any]) -> str:
    content = response["choices"][0]["message"]["content"]
    if isinstance(content, str):
        return content.strip()
    return "".join(
        str(item["text"])
        for item in content
        if isinstance(item, Mapping) and "text" in item
    ).strip()


_SENTENCE_END = re.compile(r"(?:[.!?]+)(?:[\"')\]]*)?(?=\s|$)")


def _sentence_measure(text: str, expected: int) -> tuple[int, str]:
    observed = len(_SENTENCE_END.findall(text))
    if not text:
        return observed, "empty"
    return observed, "matched" if observed == expected else "count_mismatch"


def _send_once(
    row: Mapping[str, Any], replica: Replica, labeler: Mapping[str, Any]
) -> TransportResult:
    try:
        payload = _payload(row, replica, labeler)
        request = urllib.request.Request(
            replica.url,
            data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(
            request, timeout=float(labeler["timeout_seconds"])
        ) as response:
            raw = response.read().decode("utf-8", errors="replace")
            status = int(response.status)
        parsed = json.loads(raw)
        return TransportResult(raw, _response_text(parsed), "", status, False)
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        status = int(error.code)
        return TransportResult(
            raw,
            "",
            f"http_{status}: {error.reason}",
            status,
            status == 429 or status >= 500,
        )
    except Exception as error:  # noqa: BLE001 - failure is durable row data
        return TransportResult(
            "", "", f"{type(error).__name__}: {error}", 0, True
        )


def _retry_schedule(labeler: Mapping[str, Any]) -> tuple[RetryAttempt, ...]:
    return tuple(
        RetryAttempt(
            ordinal=ordinal,
            delay_seconds=(
                0.0
                if ordinal == 0
                else float(labeler["retry_backoff_seconds"]) * ordinal
            ),
        )
        for ordinal in range(int(labeler["max_attempts"]))
    )


def _execute_transport(
    row: Mapping[str, Any],
    replica: Replica,
    labeler: Mapping[str, Any],
    schedule: Sequence[RetryAttempt],
    position: int = 0,
) -> tuple[TransportResult, int]:
    """Execute the fixed attempt program; only this I/O atom short-circuits."""

    attempt = schedule[position]
    if attempt.delay_seconds:
        time.sleep(attempt.delay_seconds)
    result = _send_once(row, replica, labeler)
    terminal = not result.retryable or position + 1 == len(schedule)
    if terminal:
        return result, attempt.ordinal + 1
    return _execute_transport(
        row, replica, labeler, schedule, position=position + 1
    )


def _run_request(
    row: Mapping[str, Any], replica: Replica, labeler: Mapping[str, Any]
) -> dict[str, Any]:
    started = datetime.now(timezone.utc)
    transport, attempts = _execute_transport(
        row, replica, labeler, _retry_schedule(labeler)
    )
    completed = datetime.now(timezone.utc)
    observed, parse_status = _sentence_measure(
        transport.parsed_text, int(row["sentence_count"])
    )
    prompt_hash = hashlib.sha256(
        "\0".join(
            (
                str(row["system_prompt"]),
                str(row["prefix_prompt"]),
                str(row["suffix_prompt"]),
            )
        ).encode("utf-8")
    ).hexdigest()
    parameters = {
        "temperature": float(labeler["temperature"]),
        "top_p": float(labeler["top_p"]),
        "max_tokens": int(labeler["max_tokens"]),
    }
    return {
        "query_id": str(row["query_id"]),
        "span_id": str(row["span_id"]),
        "presentation_id": str(row["presentation_id"]),
        "directive_id": str(row["directive_id"]),
        "expected_sentence_count": int(row["sentence_count"]),
        "observed_sentence_count": observed,
        "parse_status": parse_status,
        "sampling_seed": int(row["sampling_seed"]),
        "replica": replica.name,
        "endpoint": replica.url,
        "model": replica.model,
        "deployment_configuration_sha256": replica.deployment_sha256,
        "pool_receipt_id": replica.receipt_id,
        "attempts": attempts,
        "http_status": transport.http_status,
        "status": "success" if not transport.error else "transport_error",
        "started_at": started.isoformat(),
        "completed_at": completed.isoformat(),
        "latency_seconds": (completed - started).total_seconds(),
        "request_parameters_json": json.dumps(parameters, sort_keys=True),
        "prompt_sha256": prompt_hash,
        "anchor_sha256_json": json.dumps(row["anchor_sha256"]),
        "raw_response": transport.raw_response,
        "parsed_text": transport.parsed_text,
        "error": transport.error,
        "provenance_json": json.dumps(
            dict(row), sort_keys=True, separators=(",", ":")
        ),
    }


def _run_group(
    group: RequestGroup, labeler: Mapping[str, Any]
) -> tuple[dict[str, Any], ...]:
    return tuple(
        _run_request(row, group.replica, labeler) for row in group.rows
    )


def _lane_programs(
    groups: Sequence[RequestGroup], replicas: Sequence[Replica]
) -> tuple[LaneProgram, ...]:
    buckets: dict[tuple[str, int], list[RequestGroup]] = {
        (replica.name, lane): []
        for replica in replicas
        for lane in range(replica.lanes)
    }
    for group in groups:
        lane_digest = hashlib.blake2b(
            f"{group.span_id}\0{group.presentation_id}".encode("utf-8"),
            digest_size=8,
        ).digest()
        lane = int.from_bytes(lane_digest, "big") % group.replica.lanes
        buckets[(group.replica.name, lane)].append(group)
    replica_by_name = {replica.name: replica for replica in replicas}
    return tuple(
        LaneProgram(replica_by_name[name], tuple(lane_groups))
        for (name, _lane), lane_groups in sorted(buckets.items())
        if lane_groups
    )


def _run_lane(
    program: LaneProgram, labeler: Mapping[str, Any]
) -> tuple[dict[str, Any], ...]:
    return tuple(
        row
        for group in program.groups
        for row in _run_group(group, labeler)
    )


def _publish_result_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    phase: str,
    request_part: str,
    result_directory: Path,
    part_rows: int,
) -> None:
    ordered = sorted(rows, key=lambda row: str(row["query_id"]))
    for ordinal, start in enumerate(range(0, len(ordered), part_rows)):
        part = ordered[start : start + part_rows]
        digest = hashlib.blake2b(
            "\n".join(
                f"{row['query_id']}\0{row['completed_at']}\0{row['error']}"
                for row in part
            ).encode("utf-8"),
            digest_size=10,
        ).hexdigest()
        destination = result_directory / (
            f"part-{request_part}-{ordinal:04d}-{digest}.parquet"
        )
        _atomic_parquet(
            destination,
            part,
            metadata={"format": "minimax_h3_query_results_v1", "phase": phase},
        )


def _bounded_group_stream(
    request_directory: Path,
    complete: frozenset[str],
    replicas: Sequence[Replica],
) -> Iterable[tuple[RequestGroup, ...]]:
    target_groups = sum(replica.lanes for replica in replicas)
    buffered: list[RequestGroup] = []
    for request_path in sorted(request_directory.glob("part-*.parquet")):
        pending = tuple(
            row
            for row in pq.read_table(request_path).to_pylist()
            if str(row["query_id"]) not in complete
        )
        buffered.extend(_group_requests(pending, replicas))
        while len(buffered) >= target_groups:
            yield tuple(buffered[:target_groups])
            del buffered[:target_groups]
    if buffered:
        yield tuple(buffered)


def _run_phase(
    phase: str,
    request_directory: Path,
    result_directory: Path,
    replicas: Sequence[Replica],
    labeler: Mapping[str, Any],
) -> None:
    complete = _completed_query_ids(result_directory)
    max_workers = sum(replica.lanes for replica in replicas)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        execute_lane = partial(_run_lane, labeler=labeler)
        for batch_ordinal, groups in enumerate(
            _bounded_group_stream(request_directory, complete, replicas)
        ):
            programs = _lane_programs(groups, replicas)
            lane_results = tuple(executor.map(execute_lane, programs))
            rows = tuple(row for lane in lane_results for row in lane)
            _publish_result_rows(
                rows,
                phase=phase,
                request_part=f"batch-{batch_ordinal:06d}",
                result_directory=result_directory,
                part_rows=int(labeler["result_part_rows"]),
            )


def _write_continuation_requests(
    artifact_root: Path,
    campaign: Mapping[str, Any],
) -> None:
    successful_results: dict[str, dict[str, Any]] = {}
    for result in _parquet_rows(artifact_root / "results/observations"):
        if result["status"] == "success":
            successful_results[str(result["query_id"])] = result
    shard_rows = int(campaign["labeler"]["request_shard_rows"])
    directory = artifact_root / "requests/continuations"
    observation_directory = artifact_root / "requests/observations"
    for observation_path in sorted(observation_directory.glob("part-*.parquet")):
        observation_requests = tuple(pq.read_table(observation_path).to_pylist())
        compilation = compile_continuation_requests(
            observation_requests=observation_requests,
            observation_results=tuple(successful_results.values()),
            query_axes=campaign["query_design"],
            campaign_seed=int(campaign["sampling"]["seed"]),
        )
        requests = compilation.requests
        unresolved = tuple(
            {
                "observation_query_id": str(query_id),
                "observation_request_part": observation_path.name,
                "status": "unresolved_parent",
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
            for query_id in compilation.unresolved_parent_query_ids
        )
        if unresolved:
            _atomic_parquet(
                artifact_root
                / "receipts/unresolved-observations"
                / f"part-{observation_path.stem.removeprefix('part-')}.parquet",
                unresolved,
                metadata={
                    "format": "minimax_h3_unresolved_observation_parents_v1"
                },
            )
        for ordinal, start in enumerate(range(0, len(requests), shard_rows)):
            rows = tuple(
                dict(row._asdict()) for row in requests[start : start + shard_rows]
            )
            _atomic_parquet(
                directory
                / f"part-{observation_path.stem.removeprefix('part-')}-{ordinal:04d}.parquet",
                rows,
                metadata={
                    "format": "minimax_h3_query_requests_v1",
                    "phase": "continuations",
                },
            )


def _observation_action(context: RunContext) -> None:
    _run_phase(
        "observations",
        context.artifact_root / "requests/observations",
        context.artifact_root / "results/observations",
        context.replicas,
        context.campaign["labeler"],
    )


def _continuation_action(context: RunContext) -> None:
    _write_continuation_requests(context.artifact_root, context.campaign)
    _run_phase(
        "continuations",
        context.artifact_root / "requests/continuations",
        context.artifact_root / "results/continuations",
        context.replicas,
        context.campaign["labeler"],
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument(
        "operation",
        choices=("observations", "continuations", "all"),
    )
    arguments = parser.parse_args()
    campaign = _read_json(arguments.configuration)
    artifact_root = _artifact_root(campaign)
    replicas = _replicas(campaign)
    context = RunContext(campaign, artifact_root, replicas)
    actions = {
        "observations": _observation_action,
        "continuations": _continuation_action,
    }
    schedules = {
        "observations": ("observations",),
        "continuations": ("continuations",),
        "all": ("observations", "continuations"),
    }
    tuple(actions[name](context) for name in schedules[arguments.operation])


if __name__ == "__main__":
    main()
