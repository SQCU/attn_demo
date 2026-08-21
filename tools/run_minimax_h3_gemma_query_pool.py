#!/usr/bin/env python3
"""Sample the immutable Minimax H3 two-block query pool from Gemma replicas.

The Mac owns every experimental coordinate.  Gemma sees ordered reference
images and one prose request, reasons for as long as needed, then emits only a
descriptive sentence list and a requesting sentence list in the prompt-selected
literal format.  Raw API envelopes, reasoning, final text, and locally parsed
blocks are continuously published as no-clobber Parquet parts.  A deterministic
selection receipt is durably published before any API transport begins.
"""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from math import lcm
import os
from pathlib import Path
from queue import Empty, Full, Queue
import socket
import sys
from threading import Event, Thread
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


class TransportAttempt(NamedTuple):
    ordinal: int
    delay_seconds: float
    started_at: str
    completed_at: str
    latency_seconds: float
    http_status: int
    error_kind: str
    error: str
    retryable: bool
    raw_response: str


class CompletionKey(NamedTuple):
    query_id: str
    prompt_sha256: str
    request_policy_sha256: str
    provenance_sha256: str
    deployment_sha256: str
    receipt_id: str


class Arrival(NamedTuple):
    kind: str
    row: Mapping[str, Any] | None
    message: str


class RunContext(NamedTuple):
    campaign: Mapping[str, Any]
    artifact_root: Path
    request_paths: tuple[Path, ...]
    campaign_manifest_sha256: str
    replicas: tuple[Replica, ...]
    maximum_new_queries: int | None
    selection_only: bool


class SelectionReceipt(NamedTuple):
    path: Path
    selection_sha256: str
    request_count: int


class CampaignAdmission(NamedTuple):
    request_paths: tuple[Path, ...]
    manifest_sha256: str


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


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while content := stream.read(8 << 20):
            digest.update(content)
    return digest.hexdigest()


def _parquet_metadata(path: Path) -> dict[str, str]:
    metadata = pq.ParquetFile(path).schema_arrow.metadata or {}
    return {
        key.decode("utf-8"): value.decode("utf-8")
        for key, value in metadata.items()
    }


def _manifest_inventory_paths(
    artifact_root: Path,
    entries: object,
    *,
    relative_directory: Path,
    expected_format: str,
    expected_phase: str,
    expected_rows: int,
    row_cap: int,
) -> tuple[Path, ...]:
    if not isinstance(entries, list):
        raise RuntimeError(
            f"campaign manifest inventory is not a list: {relative_directory}"
        )
    expected_part_count = (expected_rows + row_cap - 1) // row_cap
    if len(entries) != expected_part_count:
        raise RuntimeError(
            f"campaign manifest part count mismatch for {relative_directory}: "
            f"expected {expected_part_count}, found {len(entries)}"
        )
    paths: list[Path] = []
    observed_rows = 0
    for ordinal, entry in enumerate(entries):
        if not isinstance(entry, Mapping) or set(entry) != {
            "path",
            "sha256",
            "bytes",
            "rows",
            "metadata",
            "logical_rows_sha256",
        }:
            raise RuntimeError(
                f"campaign manifest part entry has the wrong shape: "
                f"{relative_directory} part {ordinal}"
            )
        expected_relative = (
            relative_directory / f"part-{ordinal:06d}.parquet"
        )
        relative = Path(str(entry["path"]))
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.as_posix() != expected_relative.as_posix()
        ):
            raise RuntimeError(
                f"campaign manifest part path mismatch: expected "
                f"{expected_relative.as_posix()}, found {relative.as_posix()}"
            )
        path = artifact_root / relative
        if not path.is_file():
            raise RuntimeError(f"campaign manifest part is absent: {path}")
        expected_bytes = int(entry["bytes"])
        expected_part_rows = int(entry["rows"])
        if path.stat().st_size != expected_bytes:
            raise RuntimeError(f"campaign manifest byte count mismatch: {path}")
        expected_sha256 = str(entry["sha256"])
        if len(expected_sha256) != 64 or _file_sha256(path) != expected_sha256:
            raise RuntimeError(f"campaign manifest file digest mismatch: {path}")
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != expected_part_rows:
            raise RuntimeError(f"campaign manifest row count mismatch: {path}")
        if expected_part_rows < 1 or expected_part_rows > row_cap:
            raise RuntimeError(f"campaign manifest row cap mismatch: {path}")
        if ordinal + 1 < len(entries) and expected_part_rows != row_cap:
            raise RuntimeError(f"campaign manifest has a short interior part: {path}")
        manifest_metadata = entry["metadata"]
        if not isinstance(manifest_metadata, Mapping):
            raise RuntimeError(f"campaign manifest metadata is not a mapping: {path}")
        decoded_manifest_metadata = {
            str(key): str(value) for key, value in manifest_metadata.items()
        }
        if _parquet_metadata(path) != decoded_manifest_metadata:
            raise RuntimeError(f"campaign manifest metadata mismatch: {path}")
        logical_rows_sha256 = str(entry["logical_rows_sha256"])
        if (
            decoded_manifest_metadata.get("format") != expected_format
            or decoded_manifest_metadata.get("phase") != expected_phase
            or decoded_manifest_metadata.get("logical_row_count")
            != str(expected_part_rows)
            or decoded_manifest_metadata.get("logical_rows_sha256")
            != logical_rows_sha256
        ):
            raise RuntimeError(f"campaign manifest logical metadata mismatch: {path}")
        paths.append(path)
        observed_rows += expected_part_rows
    directory = artifact_root / relative_directory
    actual_paths = tuple(
        sorted(path for path in directory.glob("part-*.parquet") if path.is_file())
    )
    if tuple(paths) != actual_paths:
        raise RuntimeError(
            f"campaign manifest has missing or orphan parts in {directory}"
        )
    if observed_rows != expected_rows:
        raise RuntimeError(
            f"campaign manifest population mismatch for {relative_directory}: "
            f"expected {expected_rows}, found {observed_rows}"
        )
    return tuple(paths)


def _admit_campaign_manifest(
    configuration_path: Path,
    campaign: Mapping[str, Any],
    artifact_root: Path,
) -> CampaignAdmission:
    manifest_path = artifact_root / "campaign-manifest.json"
    manifest = _read_json(manifest_path)
    expected_manifest_keys = {
        "format",
        "configuration",
        "configuration_sha256",
        "schedule_identity_sha256",
        "media_count",
        "span_count",
        "query_request_count",
        "part_inventories",
    }
    if set(manifest) != expected_manifest_keys:
        raise RuntimeError("campaign manifest has the wrong top-level shape")
    configuration_sha256 = _file_sha256(configuration_path)
    if (
        manifest["format"] != "minimax_h3_anime_query_campaign_v3"
        or Path(str(manifest["configuration"])).resolve()
        != configuration_path.resolve()
        or str(manifest["configuration_sha256"]) != configuration_sha256
    ):
        raise RuntimeError("campaign manifest does not bind this configuration")
    schedule_identity_sha256 = str(manifest["schedule_identity_sha256"])
    if len(schedule_identity_sha256) != 64:
        raise RuntimeError("campaign manifest has an invalid schedule identity")
    sampling = campaign["sampling"]
    design = campaign["query_design"]
    span_count = int(sampling["span_count"])
    requests_per_span = (
        len(design["presentations"])
        * len(design["directives"])
        * min(
            len(design["block_sentence_counts"]),
            len(design["output_formats"]),
        )
    )
    query_count = span_count * requests_per_span
    if (
        int(manifest["media_count"]) < 1
        or int(manifest["span_count"]) != span_count
        or int(manifest["query_request_count"]) != query_count
    ):
        raise RuntimeError("campaign manifest cardinality does not match config")
    inventories = manifest["part_inventories"]
    if not isinstance(inventories, Mapping) or set(inventories) != {
        "spans",
        "queries",
    }:
        raise RuntimeError("campaign manifest part inventories have the wrong shape")
    row_cap = int(campaign["labeler"]["request_shard_rows"])
    _manifest_inventory_paths(
        artifact_root,
        inventories["spans"],
        relative_directory=Path("spans"),
        expected_format="minimax_h3_reference_spans_v1",
        expected_phase="spans",
        expected_rows=span_count,
        row_cap=row_cap,
    )
    request_paths = _manifest_inventory_paths(
        artifact_root,
        inventories["queries"],
        relative_directory=Path("requests/queries"),
        expected_format="minimax_h3_query_requests_v2",
        expected_phase="queries",
        expected_rows=query_count,
        row_cap=row_cap,
    )
    return CampaignAdmission(request_paths, _file_sha256(manifest_path))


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
    identity_columns = (
        "query_id",
        "prompt_sha256",
        "request_policy_sha256",
        "provenance_sha256",
        "deployment_configuration_sha256",
        "pool_receipt_id",
    )
    outcome_columns = (
        "durable_outcome",
        "resume_complete",
    )
    identities: set[CompletionKey] = set()
    for path in sorted(directory.glob("part-*.parquet")):
        names = frozenset(pq.read_schema(path).names)
        required = (*identity_columns, *outcome_columns)
        if set(required).issubset(names):
            rows = pq.read_table(path, columns=list(required)).to_pylist()
            identities.update(
                CompletionKey(
                    str(row["query_id"]),
                    str(row["prompt_sha256"]),
                    str(row["request_policy_sha256"]),
                    str(row["provenance_sha256"]),
                    str(row["deployment_configuration_sha256"]),
                    str(row["pool_receipt_id"]),
                )
                for row in rows
                if bool(row["durable_outcome"])
                and bool(row["resume_complete"])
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


def _provenance_json(row: Mapping[str, Any]) -> str:
    return _canonical_json(dict(row))


def _provenance_sha256(row: Mapping[str, Any]) -> str:
    return _text_sha256(_provenance_json(row))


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
        _provenance_sha256(row),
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
) -> tuple[TransportResult, tuple[TransportAttempt, ...]]:
    """Execute the fixed attempt program; only this I/O atom short-circuits."""

    attempt = schedule[position]
    if attempt.delay_seconds:
        time.sleep(attempt.delay_seconds)
    started = datetime.now(timezone.utc)
    result = _send_once(row, replica, labeler, policy)
    completed = datetime.now(timezone.utc)
    executed = TransportAttempt(
        ordinal=attempt.ordinal + 1,
        delay_seconds=attempt.delay_seconds,
        started_at=started.isoformat(),
        completed_at=completed.isoformat(),
        latency_seconds=(completed - started).total_seconds(),
        http_status=result.http_status,
        error_kind=result.error_kind,
        error=result.error,
        retryable=result.retryable,
        raw_response=result.raw_response,
    )
    terminal = not result.retryable or position + 1 == len(schedule)
    if terminal:
        return result, (executed,)
    final, later_attempts = _execute_transport(
        row, replica, labeler, policy, schedule, position=position + 1
    )
    return final, (executed, *later_attempts)


def _run_request(
    row: Mapping[str, Any], replica: Replica, labeler: Mapping[str, Any]
) -> dict[str, Any]:
    started = datetime.now(timezone.utc)
    policy = _request_policy(row, labeler)
    policy_json = _canonical_json(policy)
    policy_sha256 = _text_sha256(policy_json)
    transport, attempt_history = _execute_transport(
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
    provenance_json = _provenance_json(row)
    resume_complete = outcome != "transport_retry_exhausted"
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
        "attempts": len(attempt_history),
        "attempt_history_json": _canonical_json(
            [attempt._asdict() for attempt in attempt_history]
        ),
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
        "resume_complete": resume_complete,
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


def _request_rows(request_paths: Sequence[Path]) -> Iterable[dict[str, Any]]:
    for request_path in request_paths:
        yield from sorted(pq.read_table(request_path).to_pylist(), key=_request_order)


def _pending_requests(
    request_paths: Sequence[Path],
    completed: frozenset[CompletionKey],
    replicas: Sequence[Replica],
    labeler: Mapping[str, Any],
) -> Iterable[tuple[dict[str, Any], Replica, CompletionKey]]:
    for row in _request_rows(request_paths):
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
    replicas: Sequence[Replica],
    output_formats: Sequence[str],
    maximum_new_queries: int,
) -> Mapping[tuple[str, str], int]:
    remaining = Counter(available)
    quotas: Counter[tuple[str, str]] = Counter()
    admitted = 0

    format_candidates = tuple(
        tuple(
            (
                replicas[(format_index + offset) % len(replicas)].name,
                output_format,
            )
            for offset in range(len(replicas))
        )
        for format_index, output_format in enumerate(output_formats)
    )
    for candidates in format_candidates:
        chosen = next(
            (stratum for stratum in candidates if remaining[stratum] > 0),
            None,
        )
        take = int(chosen is not None and admitted < maximum_new_queries)
        if chosen is not None:
            quotas[chosen] += take
            remaining[chosen] -= take
            admitted += take

    covered_replicas = frozenset(
        replica_name
        for (replica_name, _output_format), count in quotas.items()
        if count > 0
    )
    for replica_index, replica in enumerate(replicas):
        candidates = tuple(
            (
                replica.name,
                output_formats[(replica_index + offset) % len(output_formats)],
            )
            for offset in range(len(output_formats))
        )
        chosen = next(
            (stratum for stratum in candidates if remaining[stratum] > 0),
            None,
        )
        take = int(
            replica.name not in covered_replicas
            and chosen is not None
            and admitted < maximum_new_queries
        )
        if chosen is not None:
            quotas[chosen] += take
            remaining[chosen] -= take
            admitted += take

    strata = _stratum_order(replicas, output_formats)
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
    request_paths: Sequence[Path],
    completed: frozenset[CompletionKey],
    replicas: Sequence[Replica],
    labeler: Mapping[str, Any],
    output_formats: Sequence[str],
    maximum_new_queries: int,
) -> frozenset[CompletionKey]:
    available: Counter[tuple[str, str]] = Counter(
        (replica.name, str(row["output_format"]))
        for row, replica, _identity in _pending_requests(
            request_paths,
            completed,
            replicas,
            labeler,
        )
    )
    quotas = _probe_quotas(
        available,
        replicas,
        output_formats,
        maximum_new_queries,
    )
    selected: set[CompletionKey] = set()
    observed: Counter[tuple[str, str]] = Counter()
    for row, replica, identity in _pending_requests(
        request_paths,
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


def _selected_requests(
    request_paths: Sequence[Path],
    completed: frozenset[CompletionKey],
    replicas: Sequence[Replica],
    labeler: Mapping[str, Any],
    selected: frozenset[CompletionKey] | None,
) -> Iterable[tuple[dict[str, Any], Replica, CompletionKey]]:
    return (
        (row, replica, identity)
        for row, replica, identity in _pending_requests(
            request_paths,
            completed,
            replicas,
            labeler,
        )
        if selected is None or identity in selected
    )


def _selection_entry(
    row: Mapping[str, Any], replica: Replica, identity: CompletionKey
) -> dict[str, Any]:
    return {
        "query_id": identity.query_id,
        "span_id": str(row["span_id"]),
        "presentation_id": str(row["presentation_id"]),
        "output_format": str(row["output_format"]),
        "replica": replica.name,
        "prompt_sha256": identity.prompt_sha256,
        "request_policy_sha256": identity.request_policy_sha256,
        "provenance_sha256": identity.provenance_sha256,
        "ordered_anchor_sha256": tuple(
            str(value) for value in row["anchor_sha256"]
        ),
        "deployment_configuration_sha256": identity.deployment_sha256,
        "pool_receipt_id": identity.receipt_id,
    }


def _selection_basis(
    replicas: Sequence[Replica],
    maximum_new_queries: int | None,
    campaign_manifest_sha256: str,
) -> dict[str, Any]:
    return {
        "format": "minimax_h3_query_selection_v1",
        "maximum_new_queries": maximum_new_queries,
        "campaign_manifest_sha256": campaign_manifest_sha256,
        "replicas": tuple(
            {
                "name": replica.name,
                "run_max_in_flight": replica.lanes,
                "receipt_admitted_max_in_flight": replica.admitted_lanes,
                "deployment_configuration_sha256": replica.deployment_sha256,
                "pool_receipt_id": replica.receipt_id,
            }
            for replica in replicas
        ),
    }


def _selection_receipt(
    artifact_root: Path,
    request_paths: Sequence[Path],
    completed: frozenset[CompletionKey],
    replicas: Sequence[Replica],
    labeler: Mapping[str, Any],
    selected: frozenset[CompletionKey] | None,
    maximum_new_queries: int | None,
    campaign_manifest_sha256: str,
) -> SelectionReceipt:
    basis = _selection_basis(
        replicas, maximum_new_queries, campaign_manifest_sha256
    )
    digest = hashlib.sha256((_canonical_json(basis) + "\n").encode("utf-8"))
    request_count = 0
    replica_counts: Counter[str] = Counter()
    format_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()
    for row, replica, identity in _selected_requests(
        request_paths,
        completed,
        replicas,
        labeler,
        selected,
    ):
        entry = _selection_entry(row, replica, identity)
        digest.update((_canonical_json(entry) + "\n").encode("utf-8"))
        request_count += 1
        output_format = str(row["output_format"])
        replica_counts[replica.name] += 1
        format_counts[output_format] += 1
        route_counts[f"{replica.name}/{output_format}"] += 1
    selection_sha256 = digest.hexdigest()
    header = {
        **basis,
        "selection_sha256": selection_sha256,
        "request_count": request_count,
        "replica_counts": dict(sorted(replica_counts.items())),
        "format_counts": dict(sorted(format_counts.items())),
        "replica_format_counts": dict(sorted(route_counts.items())),
    }
    directory = artifact_root / "receipts/query-selections"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"selection-{selection_sha256}.json"
    if not destination.exists():
        temporary = destination.with_name(
            f".{destination.name}.{os.getpid()}.{time.time_ns()}.tmp"
        )
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                stream.write(_canonical_json(header)[:-1])
                stream.write(',"requests":[')
                separator = ""
                for row, replica, identity in _selected_requests(
                    request_paths,
                    completed,
                    replicas,
                    labeler,
                    selected,
                ):
                    stream.write(separator)
                    stream.write(
                        _canonical_json(_selection_entry(row, replica, identity))
                    )
                    separator = ","
                stream.write("]}")
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, destination)
            except FileExistsError:
                pass
        finally:
            if temporary.exists():
                temporary.unlink()
        directory_descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    print(
        _canonical_json(
            {
                "selection_receipt": str(destination),
                "selection_sha256": selection_sha256,
                "request_count": request_count,
                "replica_counts": header["replica_counts"],
                "format_counts": header["format_counts"],
                "replica_format_counts": header["replica_format_counts"],
            }
        ),
        flush=True,
    )
    return SelectionReceipt(destination, selection_sha256, request_count)


_NO_REQUEST = object()


def _queue_put(
    queue: Queue[Any], value: Any, cancellation: Event
) -> bool:
    admitted = False
    while not admitted and not cancellation.is_set():
        try:
            queue.put(value, timeout=0.25)
            admitted = True
        except Full:
            admitted = False
    return admitted


def _replica_request_rows(
    replica: Replica,
    request_paths: Sequence[Path],
    completed: frozenset[CompletionKey],
    replicas: Sequence[Replica],
    labeler: Mapping[str, Any],
    selected: frozenset[CompletionKey] | None,
) -> Iterable[dict[str, Any]]:
    return (
        row
        for row, routed_replica, _identity in _selected_requests(
            request_paths,
            completed,
            replicas,
            labeler,
            selected,
        )
        if routed_replica.name == replica.name
    )


def _dispatch_replica(
    replica: Replica,
    rows: Iterable[dict[str, Any]],
    request_queue: Queue[dict[str, Any] | None],
    arrivals: Queue[Arrival],
    cancellation: Event,
) -> None:
    error_message = ""
    try:
        for row in rows:
            if not _queue_put(request_queue, row, cancellation):
                break
    except BaseException as error:  # thread failures belong to the owner
        error_message = f"{replica.name}: {type(error).__name__}: {error}"
    if error_message:
        _queue_put(
            arrivals,
            Arrival("dispatcher_error", None, error_message),
            cancellation,
        )
    if not cancellation.is_set():
        for _worker in range(replica.lanes):
            _queue_put(request_queue, None, cancellation)


def _run_replica_worker(
    replica: Replica,
    request_queue: Queue[dict[str, Any] | None],
    labeler: Mapping[str, Any],
    arrivals: Queue[Arrival],
    cancellation: Event,
) -> None:
    error_message = ""
    finished = False
    try:
        while not finished and not cancellation.is_set():
            try:
                row: dict[str, Any] | None | object = request_queue.get(
                    timeout=0.25
                )
            except Empty:
                row = _NO_REQUEST
            finished = row is None
            if row is not _NO_REQUEST and row is not None:
                result = _run_request(row, replica, labeler)
                finished = not _queue_put(
                    arrivals,
                    Arrival("result", result, ""),
                    cancellation,
                )
    except BaseException as error:  # thread failures belong to the owner
        error_message = f"{replica.name}: {type(error).__name__}: {error}"
    if error_message:
        _queue_put(
            arrivals,
            Arrival("worker_error", None, error_message),
            cancellation,
        )
    _queue_put(
        arrivals,
        Arrival("worker_complete", None, replica.name),
        cancellation,
    )


def _accept_arrival(
    arrival: Arrival,
    unpublished: list[Mapping[str, Any]],
    failures: list[str],
) -> int:
    is_result = arrival.kind == "result" and arrival.row is not None
    if is_result:
        unpublished.append(arrival.row)
    elif arrival.kind != "worker_complete":
        failures.append(arrival.message)
    return int(arrival.kind == "worker_complete")


def _drain_arrivals(
    arrivals: Queue[Arrival],
    unpublished: list[Mapping[str, Any]],
    failures: list[str],
) -> int:
    completed_workers = 0
    draining = True
    while draining:
        try:
            arrival = arrivals.get_nowait()
        except Empty:
            draining = False
        else:
            completed_workers += _accept_arrival(
                arrival,
                unpublished,
                failures,
            )
    return completed_workers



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
                "format": "minimax_h3_query_results_v3",
                "phase": "queries",
            },
        )


def _publish_ready_rows(
    unpublished: list[Mapping[str, Any]],
    *,
    result_directory: Path,
    part_rows: int,
    result_part_ordinal: int,
    flush_remainder: bool,
) -> int:
    publishable = len(unpublished) >= part_rows or (
        flush_remainder and bool(unpublished)
    )
    while publishable:
        width = min(part_rows, len(unpublished))
        part = tuple(unpublished[:width])
        _publish_result_rows(
            part,
            request_part=f"stream-{result_part_ordinal:08d}",
            result_directory=result_directory,
            part_rows=part_rows,
        )
        del unpublished[:width]
        result_part_ordinal += 1
        publishable = len(unpublished) >= part_rows or (
            flush_remainder and bool(unpublished)
        )
    return result_part_ordinal


def _run_queries(
    artifact_root: Path,
    request_paths: Sequence[Path],
    result_directory: Path,
    replicas: Sequence[Replica],
    labeler: Mapping[str, Any],
    output_formats: Sequence[str],
    maximum_new_queries: int | None,
    selection_only: bool,
    campaign_manifest_sha256: str,
) -> None:
    complete = _completed_query_keys(result_directory)
    selected = (
        None
        if maximum_new_queries is None
        else _probe_selection(
            request_paths,
            complete,
            replicas,
            labeler,
            output_formats,
            maximum_new_queries,
        )
    )
    receipt = _selection_receipt(
        artifact_root,
        request_paths,
        complete,
        replicas,
        labeler,
        selected,
        maximum_new_queries,
        campaign_manifest_sha256,
    )
    if selection_only or receipt.request_count == 0:
        return

    worker_count = sum(replica.lanes for replica in replicas)
    part_rows = int(labeler["result_part_rows"])
    request_queues: dict[str, Queue[dict[str, Any] | None]] = {
        replica.name: Queue(maxsize=max(2, replica.lanes * 2))
        for replica in replicas
    }
    arrivals: Queue[Arrival] = Queue(maxsize=max(part_rows * 2, worker_count))
    cancellation = Event()
    unpublished: list[Mapping[str, Any]] = []
    failures: list[str] = []
    result_part_ordinal = 0
    completed_workers = 0
    fatal_error: BaseException | None = None
    worker_threads = tuple(
        Thread(
            target=_run_replica_worker,
            args=(
                replica,
                request_queues[replica.name],
                labeler,
                arrivals,
                cancellation,
            ),
            name=f"h3-query-{replica.name}-{worker}",
            daemon=True,
        )
        for replica in replicas
        for worker in range(replica.lanes)
    )
    dispatcher_threads = tuple(
        Thread(
            target=_dispatch_replica,
            args=(
                replica,
                _replica_request_rows(
                    replica,
                    request_paths,
                    complete,
                    replicas,
                    labeler,
                    selected,
                ),
                request_queues[replica.name],
                arrivals,
                cancellation,
            ),
            name=f"h3-query-dispatch-{replica.name}",
            daemon=True,
        )
        for replica in replicas
    )
    for thread in (*worker_threads, *dispatcher_threads):
        thread.start()
    try:
        while completed_workers < worker_count and not failures:
            try:
                arrival = arrivals.get(timeout=0.25)
            except Empty:
                completed_workers += _drain_arrivals(
                    arrivals,
                    unpublished,
                    failures,
                )
            else:
                completed_workers += _accept_arrival(
                    arrival,
                    unpublished,
                    failures,
                )
            result_part_ordinal = _publish_ready_rows(
                unpublished,
                result_directory=result_directory,
                part_rows=part_rows,
                result_part_ordinal=result_part_ordinal,
                flush_remainder=False,
            )
        if not failures:
            tuple(thread.join() for thread in dispatcher_threads)
            tuple(thread.join() for thread in worker_threads)
    except BaseException as error:  # owner coordinates cancellation and flush
        fatal_error = error
    finally:
        cancellation.set()
        _drain_arrivals(arrivals, unpublished, failures)
        try:
            _publish_ready_rows(
                unpublished,
                result_directory=result_directory,
                part_rows=part_rows,
                result_part_ordinal=result_part_ordinal,
                flush_remainder=True,
            )
        except BaseException as error:  # preserve the first owner failure
            if fatal_error is None:
                fatal_error = error
            else:
                failures.append(
                    f"final publication: {type(error).__name__}: {error}"
                )
    if fatal_error is not None:
        raise fatal_error
    if failures:
        raise RuntimeError("; ".join(failures))



def _query_action(context: RunContext) -> None:
    _run_queries(
        context.artifact_root,
        context.request_paths,
        context.artifact_root / "results/queries",
        context.replicas,
        context.campaign["labeler"],
        tuple(
            str(value)
            for value in context.campaign["query_design"]["output_formats"]
        ),
        context.maximum_new_queries,
        context.selection_only,
        context.campaign_manifest_sha256,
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
        "--selection-only",
        action="store_true",
        help="publish the deterministic selection receipt without API calls",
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
    configuration_path = arguments.configuration.expanduser().resolve()
    campaign = _read_json(configuration_path)
    artifact_root = _artifact_root(campaign)
    admission = _admit_campaign_manifest(
        configuration_path, campaign, artifact_root
    )
    replicas = _replicas(campaign, arguments.max_in_flight_per_replica)
    context = RunContext(
        campaign,
        artifact_root,
        admission.request_paths,
        admission.manifest_sha256,
        replicas,
        arguments.maximum_new_queries,
        arguments.selection_only,
    )
    _query_action(context)


if __name__ == "__main__":
    main()
