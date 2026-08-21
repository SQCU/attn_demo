#!/usr/bin/env python3
"""Run the immutable Minimax H3 anime query pool against the Gemma replicas.

The Mac remains the authority for requests and results.  A replica sees only
the finite start/middle/end anchor tree, while every completed transport batch
is published locally as a no-clobber Parquet part.  Scheduling is by immutable
``(span, presentation)`` groups so the forty requests derived from one span
remain on one replica and reuse its multimodal prefix cache.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import partial
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Mapping, NamedTuple, Sequence
import urllib.error
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

from direct_style import admit_open_file_capacity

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


class StructuredResponse(NamedTuple):
    parsed_text: str
    sentences: tuple[str, ...]
    structured_response_json: str
    reasoning_trace_json: str
    parse_status: str
    error: str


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


def _completed_query_ids(directory: Path) -> frozenset[str]:
    identifiers: set[str] = set()
    for path in sorted(directory.glob("part-*.parquet")):
        rows = pq.read_table(path, columns=["query_id", "status"]).to_pylist()
        identifiers.update(
            str(row["query_id"]) for row in rows if row["status"] == "success"
        )
    return frozenset(identifiers)


def _successful_observation_results(directory: Path) -> tuple[dict[str, Any], ...]:
    columns = [
        "query_id",
        "status",
        "structured_response_json",
        "parsed_text",
        "completed_at",
    ]
    return tuple(
        row
        for path in sorted(directory.glob("part-*.parquet"))
        for row in pq.read_table(path, columns=columns).to_pylist()
        if row["status"] == "success"
    )


def _replica_index(span_id: str, replica_count: int) -> int:
    digest = hashlib.blake2b(span_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % replica_count


def _request_order(row: Mapping[str, Any]) -> tuple[str, str, str, int, str]:
    return (
        str(row["span_id"]),
        str(row["presentation_id"]),
        str(row["directive_id"]),
        int(row["sentence_count"]),
        str(row["query_id"]),
    )


def _request_group_key(row: Mapping[str, Any]) -> tuple[str, str]:
    return str(row["span_id"]), str(row["presentation_id"])


def _group_requests(
    rows: Sequence[dict[str, Any]], replicas: Sequence[Replica]
) -> tuple[RequestGroup, ...]:
    grouped_rows = tuple(
        (key, tuple(group))
        for key, group in groupby(
            sorted(rows, key=_request_order), key=_request_group_key
        )
    )
    return tuple(
        RequestGroup(
            ordinal=ordinal,
            span_id=key[0],
            presentation_id=key[1],
            replica=replicas[_replica_index(key[0], len(replicas))],
            rows=group_rows,
        )
        for ordinal, (key, group_rows) in enumerate(grouped_rows)
    )


def _remote_file_url(replica: Replica, anchor_path: str) -> str:
    relative = Path(anchor_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"anchor path must be artifact-relative: {anchor_path}")
    return "file://" + str(Path(replica.remote_anchor_root) / relative)


_RESPONSE_SCHEMA_VERSION = "minimax_h3_query_response/v1"


def _response_schema(row: Mapping[str, Any]) -> dict[str, Any]:
    phase = str(row["phase"])
    sentence_count = int(row["sentence_count"])
    sentence_array = {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "minItems": sentence_count,
        "maxItems": sentence_count,
    }
    common = {
        "schema_version": {
            "type": "string",
            "const": _RESPONSE_SCHEMA_VERSION,
        },
        "phase": {"type": "string", "const": phase},
    }
    if phase == "observation":
        anchor_count = len(row["anchor_paths"])
        anchor_roles = (
            ("start", "end")
            if anchor_count == 2
            else ("start", "middle", "end")
        )
        properties = {
            **common,
            "anchor_observations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "anchor_ordinal": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": anchor_count - 1,
                        },
                        "anchor_role": {
                            "type": "string",
                            "enum": list(anchor_roles),
                        },
                        "visible_facts": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "minItems": 1,
                            "maxItems": 32,
                        },
                    },
                    "required": [
                        "anchor_ordinal",
                        "anchor_role",
                        "visible_facts",
                    ],
                    "additionalProperties": False,
                },
                "minItems": anchor_count,
                "maxItems": anchor_count,
            },
            "temporal_inference": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "minItems": 1,
                "maxItems": 32,
            },
            "sentences": sentence_array,
        }
        required = [
            "schema_version",
            "phase",
            "anchor_observations",
            "temporal_inference",
            "sentences",
        ]
    else:
        properties = {
            **common,
            "retained_facts": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "minItems": 1,
                "maxItems": 32,
            },
            "continuation_outline": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "minItems": 1,
                "maxItems": 32,
            },
            "sentences": sentence_array,
        }
        required = [
            "schema_version",
            "phase",
            "retained_facts",
            "continuation_outline",
            "sentences",
        ]
    return {
        "type": "json_schema",
        "json_schema": {
            "name": f"minimax_h3_{phase}_{sentence_count}_sentences",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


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
        "top_k": int(labeler["top_k"]),
        "min_p": float(labeler["min_p"]),
        "repetition_penalty": float(labeler["repetition_penalty"]),
        "frequency_penalty": float(labeler["frequency_penalty"]),
        "presence_penalty": float(labeler["presence_penalty"]),
        "max_tokens": int(labeler["max_tokens"]),
        "seed": int(row["sampling_seed"]),
        "response_format": _response_schema(row),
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


def _structured_response(
    content: str, row: Mapping[str, Any]
) -> StructuredResponse:
    try:
        document = json.loads(content)
    except json.JSONDecodeError as error:
        return StructuredResponse(
            "", (), "", "", "invalid_json", str(error)
        )
    if not isinstance(document, Mapping):
        return StructuredResponse(
            "", (), json.dumps(document), "", "invalid_object", ""
        )
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"))
    phase = str(row["phase"])
    if document.get("schema_version") != _RESPONSE_SCHEMA_VERSION:
        return StructuredResponse(
            "", (), canonical, "", "schema_version_mismatch", ""
        )
    if document.get("phase") != phase:
        return StructuredResponse("", (), canonical, "", "phase_mismatch", "")
    values = document.get("sentences")
    if not isinstance(values, list):
        return StructuredResponse(
            "", (), canonical, "", "sentences_not_array", ""
        )
    if any(not isinstance(value, str) or not value.strip() for value in values):
        return StructuredResponse(
            "", (), canonical, "", "sentence_item_invalid", ""
        )
    sentences = tuple(value.strip() for value in values)
    if len(sentences) != int(row["sentence_count"]):
        return StructuredResponse(
            " ".join(sentences),
            sentences,
            canonical,
            "",
            "sentence_count_mismatch",
            "",
        )
    reasoning_keys = (
        ("anchor_observations", "temporal_inference")
        if phase == "observation"
        else ("retained_facts", "continuation_outline")
    )
    if any(not isinstance(document.get(key), list) for key in reasoning_keys):
        return StructuredResponse(
            " ".join(sentences),
            sentences,
            canonical,
            "",
            "reasoning_shape_mismatch",
            "",
        )
    reasoning = json.dumps(
        {key: document[key] for key in reasoning_keys},
        sort_keys=True,
        separators=(",", ":"),
    )
    return StructuredResponse(
        " ".join(sentences),
        sentences,
        canonical,
        reasoning,
        "matched",
        "",
    )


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
    structured = _structured_response(
        transport.parsed_text, row
    ) if not transport.error else StructuredResponse(
        "", (), "", "", "transport_error", transport.error
    )
    response_schema = _response_schema(row)
    response_schema_json = json.dumps(
        response_schema, sort_keys=True, separators=(",", ":")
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
        "top_k": int(labeler["top_k"]),
        "min_p": float(labeler["min_p"]),
        "repetition_penalty": float(labeler["repetition_penalty"]),
        "frequency_penalty": float(labeler["frequency_penalty"]),
        "presence_penalty": float(labeler["presence_penalty"]),
        "max_tokens": int(labeler["max_tokens"]),
    }
    status = (
        "transport_error"
        if transport.error
        else "success" if structured.parse_status == "matched" else "schema_error"
    )
    return {
        "query_id": str(row["query_id"]),
        "span_id": str(row["span_id"]),
        "presentation_id": str(row["presentation_id"]),
        "directive_id": str(row["directive_id"]),
        "expected_sentence_count": int(row["sentence_count"]),
        "observed_sentence_count": len(structured.sentences),
        "parse_status": structured.parse_status,
        "sampling_seed": int(row["sampling_seed"]),
        "replica": replica.name,
        "endpoint": replica.url,
        "model": replica.model,
        "deployment_configuration_sha256": replica.deployment_sha256,
        "pool_receipt_id": replica.receipt_id,
        "attempts": attempts,
        "http_status": transport.http_status,
        "status": status,
        "started_at": started.isoformat(),
        "completed_at": completed.isoformat(),
        "latency_seconds": (completed - started).total_seconds(),
        "request_parameters_json": json.dumps(parameters, sort_keys=True),
        "response_schema_json": response_schema_json,
        "response_schema_sha256": hashlib.sha256(
            response_schema_json.encode("utf-8")
        ).hexdigest(),
        "prompt_sha256": prompt_hash,
        "anchor_sha256_json": json.dumps(row["anchor_sha256"]),
        "raw_response": transport.raw_response,
        "response_content": transport.parsed_text,
        "structured_response_json": structured.structured_response_json,
        "reasoning_trace_json": structured.reasoning_trace_json,
        "sentences_json": json.dumps(structured.sentences),
        "parsed_text": structured.parsed_text,
        "error": transport.error or structured.error,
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
    groups: Sequence[RequestGroup],
    replicas: Sequence[Replica],
    lane_affinity: dict[tuple[str, str, str], int],
    lane_work_rows: dict[tuple[str, int], int],
) -> tuple[LaneProgram, ...]:
    """Allocate new prefix groups to the least-loaded lane of their replica.

    Affinity and load storage are owned by ``_run_phase`` and survive bounded
    request batches.  Consequently a group split across Parquet shards still
    executes serially on one lane, while the first ``replica.lanes`` distinct
    groups occupy every lane exactly once instead of colliding under a hash.
    """

    buckets: dict[tuple[str, int], list[RequestGroup]] = {
        (replica.name, lane): []
        for replica in replicas
        for lane in range(replica.lanes)
    }
    for group in groups:
        affinity_key = (
            group.replica.name,
            group.span_id,
            group.presentation_id,
        )
        if affinity_key in lane_affinity:
            lane = lane_affinity[affinity_key]
        else:
            lane = min(
                range(group.replica.lanes),
                key=lambda candidate: (
                    lane_work_rows[(group.replica.name, candidate)],
                    candidate,
                ),
            )
            lane_affinity[affinity_key] = lane
        buckets[(group.replica.name, lane)].append(group)
        lane_key = (group.replica.name, lane)
        lane_work_rows[lane_key] += len(group.rows)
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
    part_rows = int(labeler["result_part_rows"])
    lane_affinity: dict[tuple[str, str, str], int] = {}
    lane_work_rows = {
        (replica.name, lane): 0
        for replica in replicas
        for lane in range(replica.lanes)
    }
    unpublished: list[Mapping[str, Any]] = []
    result_part_ordinal = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        execute_lane = partial(_run_lane, labeler=labeler)
        for groups in (
            _bounded_group_stream(request_directory, complete, replicas)
        ):
            programs = _lane_programs(
                groups,
                replicas,
                lane_affinity,
                lane_work_rows,
            )
            futures = tuple(
                executor.submit(execute_lane, program) for program in programs
            )
            for future in as_completed(futures):
                arrived = future.result()
                cursor = 0
                while cursor < len(arrived):
                    capacity = part_rows - len(unpublished)
                    boundary = min(cursor + capacity, len(arrived))
                    unpublished.extend(arrived[cursor:boundary])
                    cursor = boundary
                    if len(unpublished) == part_rows:
                        _publish_result_rows(
                            unpublished,
                            phase=phase,
                            request_part=f"stream-{result_part_ordinal:08d}",
                            result_directory=result_directory,
                            part_rows=part_rows,
                        )
                        unpublished.clear()
                        result_part_ordinal += 1
    if unpublished:
        _publish_result_rows(
            unpublished,
            phase=phase,
            request_part=f"stream-{result_part_ordinal:08d}",
            result_directory=result_directory,
            part_rows=part_rows,
        )


def _write_continuation_requests(
    artifact_root: Path,
    campaign: Mapping[str, Any],
) -> None:
    successful_results = _successful_observation_results(
        artifact_root / "results/observations"
    )
    shard_rows = int(campaign["labeler"]["request_shard_rows"])
    directory = artifact_root / "requests/continuations"
    observation_directory = artifact_root / "requests/observations"
    for observation_path in sorted(observation_directory.glob("part-*.parquet")):
        observation_requests = tuple(pq.read_table(observation_path).to_pylist())
        compilation = compile_continuation_requests(
            observation_requests=observation_requests,
            observation_results=successful_results,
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
        if not unresolved:
            for ordinal, start in enumerate(range(0, len(requests), shard_rows)):
                rows = tuple(
                    dict(row._asdict())
                    for row in requests[start : start + shard_rows]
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
    admit_open_file_capacity(4096)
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
