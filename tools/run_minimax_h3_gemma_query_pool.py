#!/usr/bin/env python3
"""Sample the immutable Minimax H3 two-block query pool from Gemma replicas.

The Mac owns every experimental coordinate.  Gemma sees ordered reference
images and one prose request, reasons for as long as needed, then emits only a
descriptive sentence list and a requesting sentence list in the prompt-selected
literal format.  Raw API envelopes, reasoning, final text, and locally parsed
blocks are continuously published as no-clobber Parquet parts.
"""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from itertools import groupby
import json
from math import lcm
import os
from pathlib import Path
from queue import Queue
import socket
import sys
import time
from typing import Any, Iterable, Mapping, NamedTuple, Sequence
import urllib.error
import urllib.request

import pyarrow.parquet as pq

from direct_style import admit_open_file_capacity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.minimax_h3_query_results import (  # noqa: E402
    ParsedBlocks,
    parse_blocks,
    result_table,
)


class Replica(NamedTuple):
    name: str
    host: str
    url: str
    remote_anchor_root: str
    model: str
    lanes: int
    admitted_lanes: int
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
    response_content: str
    response_reasoning: str
    response_reasoning_content: str
    finish_reason: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    reasoning_tokens: int | None
    usage_json: str
    error: str
    error_kind: str
    http_status: int
    retryable: bool


class RetryAttempt(NamedTuple):
    ordinal: int
    delay_seconds: float


class CompletionKey(NamedTuple):
    query_id: str
    prompt_sha256: str
    request_policy_sha256: str
    deployment_sha256: str
    receipt_id: str


class Arrival(NamedTuple):
    kind: str
    row: Mapping[str, Any] | None
    message: str


class RunContext(NamedTuple):
    campaign: Mapping[str, Any]
    artifact_root: Path
    replicas: tuple[Replica, ...]
    maximum_new_queries: int | None


def _configuration_path(value: str | Path, base: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _replicas(
    campaign: Mapping[str, Any], max_in_flight_per_replica: int
) -> tuple[Replica, ...]:
    receipt_path = _configuration_path(str(campaign["labeler"]["pool_receipt"]))
    receipt = _read_json(receipt_path)
    return tuple(
        Replica(
            name=str(row["name"]),
            host=str(row["host"]),
            url=str(row["continuous_url"]),
            remote_anchor_root=str(row["remote_anchor_root"]),
            model=str(row["served_model_name"]),
            lanes=min(
                max_in_flight_per_replica,
                int(row["admitted_max_in_flight"]),
            ),
            admitted_lanes=int(row["admitted_max_in_flight"]),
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
    table = result_table(rows)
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


def _completed_query_keys(directory: Path) -> frozenset[CompletionKey]:
    required = (
        "query_id",
        "prompt_sha256",
        "request_policy_sha256",
        "deployment_configuration_sha256",
        "pool_receipt_id",
        "durable_outcome",
    )
    identities: set[CompletionKey] = set()
    for path in sorted(directory.glob("part-*.parquet")):
        names = frozenset(pq.read_schema(path).names)
        if set(required).issubset(names):
            rows = pq.read_table(path, columns=list(required)).to_pylist()
            identities.update(
                CompletionKey(
                    str(row["query_id"]),
                    str(row["prompt_sha256"]),
                    str(row["request_policy_sha256"]),
                    str(row["deployment_configuration_sha256"]),
                    str(row["pool_receipt_id"]),
                )
                for row in rows
                if bool(row["durable_outcome"])
            )
    return frozenset(identities)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _request_policy(
    row: Mapping[str, Any], labeler: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "temperature": float(labeler["temperature"]),
        "top_p": float(labeler["top_p"]),
        "top_k": int(labeler["top_k"]),
        "min_p": float(labeler["min_p"]),
        "repetition_penalty": float(labeler["repetition_penalty"]),
        "frequency_penalty": float(labeler["frequency_penalty"]),
        "presence_penalty": float(labeler["presence_penalty"]),
        "max_completion_tokens": int(labeler["max_completion_tokens"]),
        "seed": int(row["sampling_seed"]),
        "chat_template_kwargs": {
            "enable_thinking": True,
            "preserve_thinking": False,
        },
        "include_reasoning": True,
    }


def _completion_key(
    row: Mapping[str, Any], replica: Replica, labeler: Mapping[str, Any]
) -> CompletionKey:
    policy_sha256 = _text_sha256(_canonical_json(_request_policy(row, labeler)))
    return CompletionKey(
        str(row["query_id"]),
        str(row["prompt_sha256"]),
        policy_sha256,
        replica.deployment_sha256,
        replica.receipt_id,
    )


def _replica_index(span_id: str, replica_count: int) -> int:
    digest = hashlib.blake2b(span_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % replica_count


def _request_order(
    row: Mapping[str, Any],
) -> tuple[str, str, str, int, str]:
    return (
        str(row["span_id"]),
        str(row["presentation_id"]),
        str(row["directive_id"]),
        int(row["length_pair_ordinal"]),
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


def _payload(
    row: Mapping[str, Any], replica: Replica, policy: Mapping[str, Any]
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {
            "type": "image_url",
            "image_url": {"url": _remote_file_url(replica, str(anchor_path))},
        }
        for anchor_path in row["anchor_paths"]
    ]
    content.append({"type": "text", "text": str(row["user_prompt"])})
    return {
        "model": replica.model,
        "messages": (
            {"role": "system", "content": str(row["system_prompt"])},
            {"role": "user", "content": content},
        ),
        **dict(policy),
    }


def _message_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence):
        return "".join(
            str(item["text"])
            for item in value
            if isinstance(item, Mapping) and "text" in item
        )
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _optional_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _send_once(
    row: Mapping[str, Any],
    replica: Replica,
    labeler: Mapping[str, Any],
    policy: Mapping[str, Any],
) -> TransportResult:
    raw = ""
    try:
        payload = _payload(row, replica, policy)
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
        try:
            parsed = json.loads(raw)
            if not isinstance(parsed, Mapping):
                raise ValueError("the response envelope is not a mapping")
            choices = parsed.get("choices")
            if not isinstance(choices, Sequence) or isinstance(choices, str):
                raise ValueError("the response choices member is not a sequence")
            if not choices or not isinstance(choices[0], Mapping):
                raise ValueError("the response has no mapping-valued first choice")
            choice = choices[0]
            message = choice.get("message")
            if not isinstance(message, Mapping):
                raise ValueError("the first choice has no mapping-valued message")
            usage_value = parsed.get("usage")
            if usage_value is not None and not isinstance(usage_value, Mapping):
                raise ValueError("the response usage member is not a mapping")
            usage = usage_value or {}
        except Exception as error:  # noqa: BLE001 - protocol outcome is durable
            return TransportResult(
                raw,
                "",
                "",
                "",
                "",
                None,
                None,
                None,
                None,
                "",
                f"{type(error).__name__}: {error}",
                "protocol_error",
                status,
                False,
            )
        completion_details = usage.get("completion_tokens_details") or {}
        if not isinstance(completion_details, Mapping):
            completion_details = {}
        return TransportResult(
            raw,
            _message_text(message.get("content")),
            _message_text(message.get("reasoning")),
            _message_text(message.get("reasoning_content")),
            _message_text(choice.get("finish_reason")),
            _optional_int(usage.get("prompt_tokens")),
            _optional_int(usage.get("completion_tokens")),
            _optional_int(usage.get("total_tokens")),
            _optional_int(completion_details.get("reasoning_tokens")),
            _canonical_json(usage),
            "",
            "",
            status,
            False,
        )
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        status = int(error.code)
        return TransportResult(
            raw,
            "",
            "",
            "",
            "",
            None,
            None,
            None,
            None,
            "",
            f"http_{status}: {error.reason}",
            "http_retryable" if status == 429 or status >= 500 else "http_terminal",
            status,
            status == 429 or status >= 500,
        )
    except (urllib.error.URLError, TimeoutError, ConnectionError, socket.timeout) as error:
        return TransportResult(
            raw,
            "",
            "",
            "",
            "",
            None,
            None,
            None,
            None,
            "",
            f"{type(error).__name__}: {error}",
            "connection_or_timeout",
            0,
            True,
        )
    except Exception as error:  # noqa: BLE001 - client outcome is durable
        return TransportResult(
            raw,
            "",
            "",
            "",
            "",
            None,
            None,
            None,
            None,
            "",
            f"{type(error).__name__}: {error}",
            "client_error",
            0,
            False,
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
    policy: Mapping[str, Any],
    schedule: Sequence[RetryAttempt],
    position: int = 0,
) -> tuple[TransportResult, int]:
    """Execute the fixed attempt program; only this I/O atom short-circuits."""

    attempt = schedule[position]
    if attempt.delay_seconds:
        time.sleep(attempt.delay_seconds)
    result = _send_once(row, replica, labeler, policy)
    terminal = not result.retryable or position + 1 == len(schedule)
    if terminal:
        return result, attempt.ordinal + 1
    return _execute_transport(
        row, replica, labeler, policy, schedule, position=position + 1
    )


def _run_request(
    row: Mapping[str, Any], replica: Replica, labeler: Mapping[str, Any]
) -> dict[str, Any]:
    started = datetime.now(timezone.utc)
    policy = _request_policy(row, labeler)
    policy_json = _canonical_json(policy)
    policy_sha256 = _text_sha256(policy_json)
    transport, attempts = _execute_transport(
        row,
        replica,
        labeler,
        policy,
        _retry_schedule(labeler),
    )
    completed = datetime.now(timezone.utc)
    parsed = (
        parse_blocks(transport.response_content, str(row["output_format"]))
        if not transport.error
        else ParsedBlocks(
            "",
            "",
            (),
            (),
            "",
            "unavailable",
            "transport_error",
            (),
            None,
            transport.error,
        )
    )
    descriptive_count = len(parsed.descriptive_sentences)
    requesting_count = len(parsed.requesting_sentences)
    descriptive_expected = int(row["descriptive_sentence_count"])
    requesting_expected = int(row["requesting_sentence_count"])
    reasoning_text = (
        transport.response_reasoning
        if transport.response_reasoning.strip()
        else transport.response_reasoning_content
    )
    truncated = transport.finish_reason.casefold() in {
        "length",
        "max_tokens",
        "max_completion_tokens",
    }
    count_match = (
        descriptive_count == descriptive_expected
        and requesting_count == requesting_expected
    )
    outcome = (
        "transport_retry_exhausted"
        if transport.error and transport.retryable
        else "protocol_error"
        if transport.error_kind == "protocol_error"
        else "transport_terminal_error"
        if transport.error
        else "truncated"
        if truncated
        else "parse_error"
        if parsed.parse_status != "parsed"
        else "count_mismatch"
        if not count_match
        else "success"
    )
    provenance_json = _canonical_json(dict(row))
    return {
        "query_id": str(row["query_id"]),
        "span_id": str(row["span_id"]),
        "collection_id": str(row["collection_id"]),
        "media_id": str(row["media_id"]),
        "source_path": str(row["source_path"]),
        "start_seconds": float(row["start_seconds"]),
        "middle_seconds": float(row["middle_seconds"]),
        "end_seconds": float(row["end_seconds"]),
        "anchor_paths": tuple(str(value) for value in row["anchor_paths"]),
        "anchor_sha256": tuple(str(value) for value in row["anchor_sha256"]),
        "presentation_id": str(row["presentation_id"]),
        "directive_id": str(row["directive_id"]),
        "semantic_relation": str(row["semantic_relation"]),
        "length_pair_ordinal": int(row["length_pair_ordinal"]),
        "expected_descriptive_sentence_count": descriptive_expected,
        "expected_requesting_sentence_count": requesting_expected,
        "observed_descriptive_sentence_count": descriptive_count,
        "observed_requesting_sentence_count": requesting_count,
        "descriptive_sentence_count_match": (
            descriptive_count == descriptive_expected
        ),
        "requesting_sentence_count_match": requesting_count == requesting_expected,
        "sentence_counts_match": count_match,
        "output_format": str(row["output_format"]),
        "parse_status": parsed.parse_status,
        "block_order": parsed.block_order,
        "block_order_conformant": parsed.block_order_conformant,
        "sampling_seed": int(row["sampling_seed"]),
        "replica": replica.name,
        "endpoint": replica.url,
        "model": replica.model,
        "receipt_admitted_max_in_flight": replica.admitted_lanes,
        "run_max_in_flight": replica.lanes,
        "deployment_configuration_sha256": replica.deployment_sha256,
        "pool_receipt_id": replica.receipt_id,
        "attempts": attempts,
        "http_status": transport.http_status,
        "transport_error_kind": transport.error_kind,
        "transport_retryable": transport.retryable,
        "transport_retry_exhausted": bool(
            transport.error and transport.retryable
        ),
        "finish_reason": transport.finish_reason,
        "truncated": truncated,
        "truncation_reason": transport.finish_reason if truncated else "",
        "prompt_tokens": transport.prompt_tokens,
        "completion_tokens": transport.completion_tokens,
        "total_tokens": transport.total_tokens,
        "reasoning_tokens": transport.reasoning_tokens,
        "outcome": outcome,
        "durable_outcome": True,
        "started_at": started,
        "completed_at": completed,
        "latency_seconds": (completed - started).total_seconds(),
        "request_policy_json": policy_json,
        "request_policy_sha256": policy_sha256,
        "prompt_sha256": str(row["prompt_sha256"]),
        "provenance_sha256": _text_sha256(provenance_json),
        "raw_response": transport.raw_response,
        "usage_json": transport.usage_json,
        "response_final": transport.response_content,
        "response_reasoning": transport.response_reasoning,
        "response_reasoning_content": transport.response_reasoning_content,
        "reasoning_text": reasoning_text,
        "response_envelope": parsed.response_envelope,
        "wrapper_status": parsed.wrapper_status,
        "descriptive_sentences": parsed.descriptive_sentences,
        "requesting_sentences": parsed.requesting_sentences,
        "descriptive": parsed.descriptive,
        "requesting": parsed.requesting,
        "error": transport.error or parsed.error,
        "provenance_json": provenance_json,
    }


def _replica_for_row(
    row: Mapping[str, Any], replicas: Sequence[Replica]
) -> Replica:
    return replicas[_replica_index(str(row["span_id"]), len(replicas))]


def _request_rows(request_directory: Path) -> Iterable[dict[str, Any]]:
    for request_path in sorted(request_directory.glob("part-*.parquet")):
        yield from sorted(pq.read_table(request_path).to_pylist(), key=_request_order)


def _pending_requests(
    request_directory: Path,
    completed: frozenset[CompletionKey],
    replicas: Sequence[Replica],
    labeler: Mapping[str, Any],
) -> Iterable[tuple[dict[str, Any], Replica, CompletionKey]]:
    for row in _request_rows(request_directory):
        replica = _replica_for_row(row, replicas)
        identity = _completion_key(row, replica, labeler)
        if identity not in completed:
            yield row, replica, identity


def _stratum_order(
    replicas: Sequence[Replica], output_formats: Sequence[str]
) -> tuple[tuple[str, str], ...]:
    diagonal = tuple(
        (
            replicas[index % len(replicas)].name,
            output_formats[index % len(output_formats)],
        )
        for index in range(lcm(len(replicas), len(output_formats)))
    )
    cartesian = tuple(
        (replica.name, output_format)
        for replica in replicas
        for output_format in output_formats
    )
    return tuple(dict.fromkeys((*diagonal, *cartesian)))


def _probe_quotas(
    available: Mapping[tuple[str, str], int],
    strata: Sequence[tuple[str, str]],
    maximum_new_queries: int,
) -> Mapping[tuple[str, str], int]:
    remaining = Counter(available)
    quotas: Counter[tuple[str, str]] = Counter()
    admitted = 0
    progress = True
    while admitted < maximum_new_queries and progress:
        before = admitted
        for stratum in strata:
            take = int(remaining[stratum] > 0 and admitted < maximum_new_queries)
            quotas[stratum] += take
            remaining[stratum] -= take
            admitted += take
        progress = admitted > before
    return dict(quotas)


def _probe_selection(
    request_directory: Path,
    completed: frozenset[CompletionKey],
    replicas: Sequence[Replica],
    labeler: Mapping[str, Any],
    output_formats: Sequence[str],
    maximum_new_queries: int,
) -> frozenset[CompletionKey]:
    strata = _stratum_order(replicas, output_formats)
    available: Counter[tuple[str, str]] = Counter(
        (replica.name, str(row["output_format"]))
        for row, replica, _identity in _pending_requests(
            request_directory,
            completed,
            replicas,
            labeler,
        )
    )
    quotas = _probe_quotas(available, strata, maximum_new_queries)
    selected: set[CompletionKey] = set()
    observed: Counter[tuple[str, str]] = Counter()
    for row, replica, identity in _pending_requests(
        request_directory,
        completed,
        replicas,
        labeler,
    ):
        stratum = replica.name, str(row["output_format"])
        admit = observed[stratum] < quotas.get(stratum, 0)
        if admit:
            selected.add(identity)
            observed[stratum] += 1
    return frozenset(selected)


def _pending_groups(
    request_directory: Path,
    completed: frozenset[CompletionKey],
    replicas: Sequence[Replica],
    labeler: Mapping[str, Any],
    selected: frozenset[CompletionKey] | None,
) -> Iterable[RequestGroup]:
    for request_path in sorted(request_directory.glob("part-*.parquet")):
        rows = sorted(pq.read_table(request_path).to_pylist(), key=_request_order)
        pending = tuple(
            row
            for row in rows
            for replica in (_replica_for_row(row, replicas),)
            for identity in (_completion_key(row, replica, labeler),)
            if identity not in completed
            and (selected is None or identity in selected)
        )
        yield from _group_requests(pending, replicas)


def _lane_for_group(
    group: RequestGroup,
    lane_affinity: dict[tuple[str, str, str], int],
    lane_work_rows: dict[tuple[str, int], int],
) -> int:
    affinity_key = (
        group.replica.name,
        group.span_id,
        group.presentation_id,
    )
    assigned = lane_affinity.get(affinity_key)
    lane = (
        assigned
        if assigned is not None
        else min(
            range(group.replica.lanes),
            key=lambda candidate: (
                lane_work_rows[(group.replica.name, candidate)],
                candidate,
            ),
        )
    )
    lane_affinity[affinity_key] = lane
    lane_work_rows[(group.replica.name, lane)] += len(group.rows)
    return lane


def _dispatch_groups(
    groups: Iterable[RequestGroup],
    lane_queues: Mapping[tuple[str, int], Queue[RequestGroup | None]],
    arrivals: Queue[Arrival],
) -> None:
    lane_affinity: dict[tuple[str, str, str], int] = {}
    lane_work_rows = {key: 0 for key in lane_queues}
    try:
        for group in groups:
            lane = _lane_for_group(group, lane_affinity, lane_work_rows)
            lane_queues[(group.replica.name, lane)].put(group)
    except Exception as error:  # noqa: BLE001 - forwarded to the owner thread
        arrivals.put(
            Arrival(
                "dispatcher_error",
                None,
                f"{type(error).__name__}: {error}",
            )
        )
    finally:
        for lane_queue in lane_queues.values():
            lane_queue.put(None)


def _run_lane(
    replica: Replica,
    lane_queue: Queue[RequestGroup | None],
    labeler: Mapping[str, Any],
    arrivals: Queue[Arrival],
) -> None:
    try:
        for group in iter(lane_queue.get, None):
            for row in group.rows:
                arrivals.put(
                    Arrival("result", _run_request(row, replica, labeler), "")
                )
    except Exception as error:  # noqa: BLE001 - forwarded to the owner thread
        arrivals.put(
            Arrival(
                "lane_error",
                None,
                f"{replica.name}: {type(error).__name__}: {error}",
            )
        )
    finally:
        arrivals.put(Arrival("lane_complete", None, replica.name))


def _publish_result_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    request_part: str,
    result_directory: Path,
    part_rows: int,
) -> None:
    ordered = sorted(rows, key=lambda row: str(row["query_id"]))
    for ordinal, start in enumerate(range(0, len(ordered), part_rows)):
        part = ordered[start : start + part_rows]
        digest = hashlib.blake2b(
            "\n".join(
                f"{row['query_id']}\0{row['completed_at']}\0{row['outcome']}"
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
            metadata={
                "format": "minimax_h3_query_results_v2",
                "phase": "queries",
            },
        )


def _run_queries(
    request_directory: Path,
    result_directory: Path,
    replicas: Sequence[Replica],
    labeler: Mapping[str, Any],
    output_formats: Sequence[str],
    maximum_new_queries: int | None,
) -> None:
    complete = _completed_query_keys(result_directory)
    selected = (
        None
        if maximum_new_queries is None
        else _probe_selection(
            request_directory,
            complete,
            replicas,
            labeler,
            output_formats,
            maximum_new_queries,
        )
    )
    groups = _pending_groups(
        request_directory,
        complete,
        replicas,
        labeler,
        selected,
    )
    max_workers = sum(replica.lanes for replica in replicas)
    part_rows = int(labeler["result_part_rows"])
    lane_queues: dict[tuple[str, int], Queue[RequestGroup | None]] = {
        (replica.name, lane): Queue(maxsize=2)
        for replica in replicas
        for lane in range(replica.lanes)
    }
    arrivals: Queue[Arrival] = Queue(maxsize=max(part_rows * 2, max_workers))
    unpublished: list[Mapping[str, Any]] = []
    result_part_ordinal = 0
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers + 1) as executor:
        lane_futures = tuple(
            executor.submit(
                _run_lane,
                replica,
                lane_queues[(replica.name, lane)],
                labeler,
                arrivals,
            )
            for replica in replicas
            for lane in range(replica.lanes)
        )
        dispatcher = executor.submit(
            _dispatch_groups,
            groups,
            lane_queues,
            arrivals,
        )
        completed_lanes = 0
        while completed_lanes < max_workers:
            arrival = arrivals.get()
            is_result = arrival.kind == "result" and arrival.row is not None
            if is_result:
                unpublished.append(arrival.row)
                if len(unpublished) == part_rows:
                    _publish_result_rows(
                        unpublished,
                        request_part=f"stream-{result_part_ordinal:08d}",
                        result_directory=result_directory,
                        part_rows=part_rows,
                    )
                    unpublished.clear()
                    result_part_ordinal += 1
            elif arrival.kind == "lane_complete":
                completed_lanes += 1
            else:
                failures.append(arrival.message)
        dispatcher.result()
        tuple(future.result() for future in lane_futures)
    if unpublished:
        _publish_result_rows(
            unpublished,
            request_part=f"stream-{result_part_ordinal:08d}",
            result_directory=result_directory,
            part_rows=part_rows,
        )
    if failures:
        raise RuntimeError("; ".join(failures))


def _query_action(context: RunContext) -> None:
    _run_queries(
        context.artifact_root / "requests/queries",
        context.artifact_root / "results/queries",
        context.replicas,
        context.campaign["labeler"],
        tuple(
            str(value)
            for value in context.campaign["query_design"]["output_formats"]
        ),
        context.maximum_new_queries,
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument(
        "--max-in-flight-per-replica",
        type=int,
        default=1,
        help="run-time lanes per replica, capped by the frozen pool receipt",
    )
    parser.add_argument(
        "--maximum-new-queries",
        type=int,
        help=(
            "sample at most this many unfinished rows with deterministic "
            "replica/format stratification"
        ),
    )
    parser.add_argument(
        "operation",
        choices=("queries",),
    )
    arguments = parser.parse_args()
    if arguments.max_in_flight_per_replica < 1:
        parser.error("--max-in-flight-per-replica must be positive")
    if arguments.maximum_new_queries is not None and arguments.maximum_new_queries < 0:
        parser.error("--maximum-new-queries must be nonnegative")
    admit_open_file_capacity(4096)
    campaign = _read_json(arguments.configuration)
    artifact_root = _artifact_root(campaign)
    replicas = _replicas(campaign, arguments.max_in_flight_per_replica)
    context = RunContext(
        campaign,
        artifact_root,
        replicas,
        arguments.maximum_new_queries,
    )
    _query_action(context)


if __name__ == "__main__":
    main()
