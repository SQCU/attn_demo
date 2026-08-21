#!/usr/bin/env python3
"""Sample the immutable Minimax H3 two-block query pool from Gemma replicas.

The Mac owns every experimental coordinate.  Gemma sees ordered reference
images and one prose request, reasons for as long as needed, then emits only a
descriptive sentence list and a requesting sentence list in the prompt-selected
literal format.  Raw API envelopes, reasoning, final text, and locally parsed
blocks are continuously published as no-clobber Parquet parts.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
from queue import Queue
import re
import sys
import time
from typing import Any, Iterable, Mapping, NamedTuple, Sequence
import urllib.error
import urllib.request
import xml.etree.ElementTree as element_tree

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from direct_style import admit_open_file_capacity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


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
    response_content: str
    response_reasoning: str
    response_reasoning_content: str
    finish_reason: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    reasoning_tokens: int | None
    error: str
    http_status: int
    retryable: bool


class ParsedBlocks(NamedTuple):
    descriptive: str
    requesting: str
    descriptive_sentences: tuple[str, ...]
    requesting_sentences: tuple[str, ...]
    response_envelope: str
    wrapper_status: str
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
            str(row["query_id"])
            for row in rows
            if row["status"] in ("success", "parse_error")
        )
    return frozenset(identifiers)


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
    row: Mapping[str, Any], replica: Replica, labeler: Mapping[str, Any]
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


def _sequence_pair(document: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not isinstance(document, Mapping):
        raise ValueError("the envelope is not a mapping")
    if len(document) != 2 or set(document) != {"descriptive", "requesting"}:
        raise ValueError("the envelope does not contain exactly the two blocks")
    descriptive = document["descriptive"]
    requesting = document["requesting"]
    if not isinstance(descriptive, list) or not isinstance(requesting, list):
        raise ValueError("both blocks must be lists")
    if any(
        not isinstance(value, str) or not value.strip()
        for value in (*descriptive, *requesting)
    ):
        raise ValueError("every list item must be a nonempty string")
    return tuple(descriptive), tuple(requesting)


def _yaml_candidates(content: str) -> tuple[str, ...]:
    stripped = content.strip()
    lines = content.splitlines()
    key_line = re.compile(
        r"^\s*(?:descriptive|requesting|['\"]descriptive['\"]|"
        r"['\"]requesting['\"])\s*:"
    )
    suffixes = tuple(
        "\n".join(lines[index:]).strip()
        for index in range(len(lines) - 1, -1, -1)
        if key_line.match(lines[index])
    )
    return tuple(dict.fromkeys((stripped, *suffixes)))


def _yaml_sequence_pair(
    content: str,
) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    last_error: Exception = ValueError("no YAML mapping candidate was found")
    for candidate in _yaml_candidates(content):
        try:
            descriptive, requesting = _sequence_pair(yaml.safe_load(candidate))
            return descriptive, requesting, candidate
        except Exception as error:  # noqa: BLE001 - continue across candidates
            last_error = error
    raise ValueError(str(last_error)) from last_error


def _json_sequence_pair(
    content: str,
) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    stripped = content.strip()
    decoder = json.JSONDecoder()
    candidates: list[str] = [stripped]
    starts = tuple(match.start() for match in re.finditer(r"\{", content))
    for start in reversed(starts):
        try:
            _document, end = decoder.raw_decode(content[start:])
            candidates.append(content[start : start + end])
        except json.JSONDecodeError:
            continue
    last_error: Exception = ValueError("no JSON object candidate was found")
    for candidate in dict.fromkeys(candidates):
        try:
            descriptive, requesting = _sequence_pair(json.loads(candidate))
            return descriptive, requesting, candidate.strip()
        except Exception as error:  # noqa: BLE001 - continue across candidates
            last_error = error
    raise ValueError(str(last_error)) from last_error


def _xml_document_pair(
    candidate: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    root = element_tree.fromstring(candidate)
    if root.tag != "response":
        raise ValueError("the XML root is not response")
    blocks = tuple(root)
    block_names = tuple(block.tag for block in blocks)
    if len(blocks) != 2 or set(block_names) != {"descriptive", "requesting"}:
        raise ValueError("the XML response does not contain exactly the two blocks")
    if root.text and root.text.strip():
        raise ValueError("text outside the XML blocks is not admitted")
    sentences: dict[str, tuple[str, ...]] = {}
    for block in blocks:
        if block.text and block.text.strip():
            raise ValueError("text outside XML sentence elements is not admitted")
        elements = tuple(block)
        if any(sentence.tag != "sentence" for sentence in elements):
            raise ValueError("XML blocks may contain only sentence elements")
        values = tuple(
            "".join(sentence.itertext()).strip() for sentence in elements
        )
        if any(not value for value in values):
            raise ValueError("every XML sentence must contain nonempty text")
        if any(sentence.tail and sentence.tail.strip() for sentence in elements):
            raise ValueError("text between XML sentence elements is not admitted")
        if block.tail and block.tail.strip():
            raise ValueError("text between XML blocks is not admitted")
        sentences[block.tag] = values
    return sentences["descriptive"], sentences["requesting"]


def _xml_sequence_pair(
    content: str,
) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    stripped = content.strip()
    candidates: list[str] = [stripped]
    closing = "</response>"
    for match in reversed(tuple(re.finditer(r"<response(?:\s|>)", content))):
        end = content.find(closing, match.start())
        if end >= 0:
            candidates.append(content[match.start() : end + len(closing)])
    last_error: Exception = ValueError("no XML response candidate was found")
    for candidate in dict.fromkeys(candidates):
        try:
            descriptive, requesting = _xml_document_pair(candidate)
            return descriptive, requesting, candidate.strip()
        except Exception as error:  # noqa: BLE001 - continue across candidates
            last_error = error
    raise ValueError(str(last_error)) from last_error


_MARKDOWN_HEADING = re.compile(
    r"^[ \t]{0,3}##[ \t]+(Descriptive|Requesting)[ \t]*#*[ \t]*$",
    re.IGNORECASE,
)
_MARKDOWN_LIST_ITEM = re.compile(
    r"^[ \t]{0,3}(?:[-*][ \t]+|\d+[.)][ \t]+)(.+)$"
)


def _markdown_document_pair(
    candidate: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    lines = tuple(line for line in candidate.strip().splitlines() if line.strip())
    heading_rows = tuple(
        (index, match.group(1).casefold())
        for index, line in enumerate(lines)
        if (match := _MARKDOWN_HEADING.fullmatch(line)) is not None
    )
    if (
        len(heading_rows) != 2
        or {heading for _index, heading in heading_rows}
        != {"descriptive", "requesting"}
    ):
        raise ValueError("the two Markdown headings are missing or repeated")
    if heading_rows[0][0] != 0:
        raise ValueError("text precedes the first Markdown block")
    sections: dict[str, tuple[str, ...]] = {}
    for ordinal, (begin, heading) in enumerate(heading_rows):
        end = (
            heading_rows[ordinal + 1][0]
            if ordinal + 1 < len(heading_rows)
            else len(lines)
        )
        item_lines = lines[begin + 1 : end]
        matches = tuple(_MARKDOWN_LIST_ITEM.fullmatch(line) for line in item_lines)
        if any(match is None for match in matches):
            raise ValueError("Markdown blocks may contain only list items")
        values = tuple(match.group(1) for match in matches if match is not None)
        if any(not value.strip() for value in values):
            raise ValueError("every Markdown list item must be nonempty")
        sections[heading] = values
    return sections["descriptive"], sections["requesting"]


def _markdown_sequence_pair(
    content: str,
) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    stripped = content.strip()
    candidates: list[str] = [stripped]
    heading_positions = tuple(
        match.start()
        for match in re.finditer(
            r"(?im)^[ \t]{0,3}##[ \t]+(?:Descriptive|Requesting)"
            r"[ \t]*#*[ \t]*$",
            content,
        )
    )
    candidates.extend(
        content[position:].strip() for position in reversed(heading_positions)
    )
    last_error: Exception = ValueError("no Markdown block candidate was found")
    for candidate in dict.fromkeys(candidates):
        try:
            descriptive, requesting = _markdown_document_pair(candidate)
            return descriptive, requesting, candidate
        except Exception as error:  # noqa: BLE001 - continue across candidates
            last_error = error
    raise ValueError(str(last_error)) from last_error


def _tagged_text_sequence_pair(
    content: str,
) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    start = content.rfind("[DESCRIPTIVE]")
    end = content.find("[/REQUESTING]", max(start, 0))
    candidate = (
        content[start : end + len("[/REQUESTING]")].strip()
        if start >= 0 and end >= 0
        else content.strip()
    )
    lines = tuple(candidate.splitlines())
    if not lines or lines[0] != "[DESCRIPTIVE]":
        raise ValueError("the opening descriptive tag is missing")
    try:
        descriptive_end = lines.index("[/DESCRIPTIVE]", 1)
        requesting_start = lines.index("[REQUESTING]", descriptive_end + 1)
        requesting_end = lines.index("[/REQUESTING]", requesting_start + 1)
    except ValueError as error:
        raise ValueError("the tagged-text block boundaries are incomplete") from error
    if requesting_start != descriptive_end + 1 or requesting_end != len(lines) - 1:
        raise ValueError("the tagged-text blocks are not contiguous")
    descriptive_lines = lines[1:descriptive_end]
    requesting_lines = lines[requesting_start + 1 : requesting_end]
    if any(
        not line.startswith("- ") or not line[2:].strip()
        for line in (*descriptive_lines, *requesting_lines)
    ):
        raise ValueError("every tagged-text sentence must be a nonempty '- ' item")
    return (
        tuple(line[2:] for line in descriptive_lines),
        tuple(line[2:] for line in requesting_lines),
        candidate,
    )


def _parse_blocks(content: str, output_format: str) -> ParsedBlocks:
    parsers = {
        "yaml": _yaml_sequence_pair,
        "xml": _xml_sequence_pair,
        "markdown": _markdown_sequence_pair,
        "json": _json_sequence_pair,
        "tagged_text": _tagged_text_sequence_pair,
    }
    parser = parsers.get(output_format)
    if parser is None:
        return ParsedBlocks(
            "", "", (), (), "", "unavailable", "unknown_format", output_format
        )
    try:
        descriptive, requesting, envelope = parser(content)
    except Exception as error:  # noqa: BLE001 - parse failure is result data
        return ParsedBlocks(
            "",
            "",
            (),
            (),
            "",
            "unavailable",
            f"invalid_{output_format}",
            f"{type(error).__name__}: {error}",
        )
    return ParsedBlocks(
        " ".join(descriptive),
        " ".join(requesting),
        descriptive,
        requesting,
        envelope,
        "whole_final" if envelope.strip() == content.strip() else "extracted",
        "parsed",
        "",
    )


def _send_once(
    row: Mapping[str, Any], replica: Replica, labeler: Mapping[str, Any]
) -> TransportResult:
    raw = ""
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
        choice = parsed["choices"][0]
        message = choice["message"]
        usage = parsed.get("usage") or {}
        completion_details = usage.get("completion_tokens_details") or {}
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
            f"http_{status}: {error.reason}",
            status,
            status == 429 or status >= 500,
        )
    except Exception as error:  # noqa: BLE001 - failure is durable row data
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
            f"{type(error).__name__}: {error}",
            0,
            True,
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
    parsed = (
        _parse_blocks(transport.response_content, str(row["output_format"]))
        if not transport.error
        else ParsedBlocks(
            "",
            "",
            (),
            (),
            "",
            "unavailable",
            "transport_error",
            transport.error,
        )
    )
    parameters = {
        "temperature": float(labeler["temperature"]),
        "top_p": float(labeler["top_p"]),
        "top_k": int(labeler["top_k"]),
        "min_p": float(labeler["min_p"]),
        "repetition_penalty": float(labeler["repetition_penalty"]),
        "frequency_penalty": float(labeler["frequency_penalty"]),
        "presence_penalty": float(labeler["presence_penalty"]),
        "max_completion_tokens": int(labeler["max_completion_tokens"]),
        "chat_template_kwargs": {
            "enable_thinking": True,
            "preserve_thinking": False,
        },
        "include_reasoning": True,
    }
    status = (
        "transport_error"
        if transport.error
        else "success" if parsed.parse_status == "parsed" else "parse_error"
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
    return {
        "query_id": str(row["query_id"]),
        "span_id": str(row["span_id"]),
        "collection_id": str(row["collection_id"]),
        "media_id": str(row["media_id"]),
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
        "sentence_counts_match": (
            descriptive_count == descriptive_expected
            and requesting_count == requesting_expected
        ),
        "output_format": str(row["output_format"]),
        "parse_status": parsed.parse_status,
        "sampling_seed": int(row["sampling_seed"]),
        "replica": replica.name,
        "endpoint": replica.url,
        "model": replica.model,
        "deployment_configuration_sha256": replica.deployment_sha256,
        "pool_receipt_id": replica.receipt_id,
        "attempts": attempts,
        "http_status": transport.http_status,
        "finish_reason": transport.finish_reason,
        "prompt_tokens": transport.prompt_tokens,
        "completion_tokens": transport.completion_tokens,
        "total_tokens": transport.total_tokens,
        "reasoning_tokens": transport.reasoning_tokens,
        "status": status,
        "started_at": started.isoformat(),
        "completed_at": completed.isoformat(),
        "latency_seconds": (completed - started).total_seconds(),
        "request_parameters_json": json.dumps(parameters, sort_keys=True),
        "prompt_sha256": str(row["prompt_sha256"]),
        "anchor_sha256_json": json.dumps(row["anchor_sha256"]),
        "raw_response": transport.raw_response,
        "response_final": transport.response_content,
        "response_reasoning": transport.response_reasoning,
        "response_reasoning_content": transport.response_reasoning_content,
        "reasoning_text": reasoning_text,
        "response_envelope": parsed.response_envelope,
        "wrapper_status": parsed.wrapper_status,
        "descriptive_sentences_json": json.dumps(
            parsed.descriptive_sentences, ensure_ascii=False
        ),
        "requesting_sentences_json": json.dumps(
            parsed.requesting_sentences, ensure_ascii=False
        ),
        "descriptive": parsed.descriptive,
        "requesting": parsed.requesting,
        "error": transport.error or parsed.error,
        "provenance_json": json.dumps(
            dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ),
    }


def _lane_programs(
    groups: Sequence[RequestGroup],
    replicas: Sequence[Replica],
    lane_affinity: dict[tuple[str, str, str], int],
    lane_work_rows: dict[tuple[str, int], int],
) -> tuple[LaneProgram, ...]:
    """Allocate new prefix groups to the least-loaded lane of their replica.

    Affinity and load storage are owned by ``_run_queries`` and survive bounded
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
    program: LaneProgram,
    labeler: Mapping[str, Any],
    arrivals: Queue[dict[str, Any] | None],
) -> None:
    try:
        for group in program.groups:
            for row in group.rows:
                arrivals.put(_run_request(row, group.replica, labeler))
    finally:
        arrivals.put(None)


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
            metadata={
                "format": "minimax_h3_query_results_v2",
                "phase": "queries",
            },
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


def _run_queries(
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
        for groups in (
            _bounded_group_stream(request_directory, complete, replicas)
        ):
            programs = _lane_programs(
                groups,
                replicas,
                lane_affinity,
                lane_work_rows,
            )
            arrivals: Queue[dict[str, Any] | None] = Queue(
                maxsize=part_rows
            )
            execute_lane = partial(
                _run_lane,
                labeler=labeler,
                arrivals=arrivals,
            )
            futures = tuple(
                executor.submit(execute_lane, program) for program in programs
            )
            completed_programs = 0
            while completed_programs < len(programs):
                arrived = arrivals.get()
                if arrived is None:
                    completed_programs += 1
                else:
                    unpublished.append(arrived)
                    if len(unpublished) == part_rows:
                        _publish_result_rows(
                            unpublished,
                            request_part=f"stream-{result_part_ordinal:08d}",
                            result_directory=result_directory,
                            part_rows=part_rows,
                        )
                        unpublished.clear()
                        result_part_ordinal += 1
            tuple(future.result() for future in futures)
    if unpublished:
        _publish_result_rows(
            unpublished,
            request_part=f"stream-{result_part_ordinal:08d}",
            result_directory=result_directory,
            part_rows=part_rows,
        )


def _query_action(context: RunContext) -> None:
    _run_queries(
        context.artifact_root / "requests/queries",
        context.artifact_root / "results/queries",
        context.replicas,
        context.campaign["labeler"],
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument(
        "operation",
        choices=("queries",),
    )
    arguments = parser.parse_args()
    admit_open_file_capacity(4096)
    campaign = _read_json(arguments.configuration)
    artifact_root = _artifact_root(campaign)
    replicas = _replicas(campaign)
    context = RunContext(campaign, artifact_root, replicas)
    _query_action(context)


if __name__ == "__main__":
    main()
