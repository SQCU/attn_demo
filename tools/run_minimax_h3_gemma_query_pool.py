#!/usr/bin/env python3
"""Sample the immutable Minimax H3 two-block query pool from Gemma replicas.

The Mac owns every experimental coordinate.  Gemma sees ordered reference
images and one prose request, reasons for as long as needed, then emits only a
descriptive sentence list and a requesting sentence list in the prompt-selected
literal format.  Raw API envelopes, reasoning, final text, and locally parsed
blocks are continuously published as no-clobber Parquet parts.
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
    error: str
    http_status: int
    retryable: bool


class ParsedBlocks(NamedTuple):
    descriptive: str
    requesting: str
    descriptive_sentences: tuple[str, ...]
    requesting_sentences: tuple[str, ...]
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


def _sequence_pair(document: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not isinstance(document, Mapping):
        raise ValueError("the envelope is not a mapping")
    if tuple(document.keys()) != ("descriptive", "requesting"):
        raise ValueError("the envelope does not contain the two ordered keys")
    descriptive = document["descriptive"]
    requesting = document["requesting"]
    if not isinstance(descriptive, list) or not isinstance(requesting, list):
        raise ValueError("both blocks must be lists")
    if any(not isinstance(value, str) for value in (*descriptive, *requesting)):
        raise ValueError("every list item must be a string")
    return tuple(descriptive), tuple(requesting)


def _yaml_sequence_pair(content: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    stripped = content.strip()
    if stripped.startswith("---") or "```" in stripped:
        raise ValueError("YAML preambles and Markdown fences are not admitted")
    node = yaml.compose(stripped, Loader=yaml.SafeLoader)
    if not isinstance(node, yaml.nodes.MappingNode):
        raise ValueError("the YAML root is not a mapping")
    key_nodes = tuple(key for key, _value in node.value)
    value_nodes = tuple(value for _key, value in node.value)
    keys = tuple(
        key.value if isinstance(key, yaml.nodes.ScalarNode) else None
        for key in key_nodes
    )
    if keys != ("descriptive", "requesting"):
        raise ValueError("the YAML mapping does not contain the two ordered keys")
    if any(not isinstance(value, yaml.nodes.SequenceNode) for value in value_nodes):
        raise ValueError("both YAML blocks must be sequences")
    sentence_nodes = tuple(
        item
        for value in value_nodes
        for item in value.value
    )
    if any(
        not isinstance(item, yaml.nodes.ScalarNode) or item.style != '"'
        for item in sentence_nodes
    ):
        raise ValueError("YAML sentence items must be double-quoted scalars")
    return _sequence_pair(yaml.safe_load(stripped))


def _json_sequence_pair(content: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    stripped = content.strip()
    if "```" in stripped:
        raise ValueError("Markdown fences are not admitted around JSON")
    return _sequence_pair(json.loads(stripped))


def _xml_sequence_pair(content: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    stripped = content.strip()
    if (
        not stripped.startswith("<response>")
        or not stripped.endswith("</response>")
        or "<?xml" in stripped
        or "<!--" in stripped
        or "```" in stripped
    ):
        raise ValueError("the XML wrapper is not the exact response envelope")
    root = element_tree.fromstring(stripped)
    if root.tag != "response" or root.attrib:
        raise ValueError("the XML root must be an attribute-free response element")
    blocks = tuple(root)
    if tuple(block.tag for block in blocks) != ("descriptive", "requesting"):
        raise ValueError("the XML blocks are missing or out of order")
    if any(block.attrib for block in blocks):
        raise ValueError("XML block attributes are not admitted")
    if root.text and root.text.strip():
        raise ValueError("text outside the XML blocks is not admitted")
    sentences: list[tuple[str, ...]] = []
    for block in blocks:
        if block.text and block.text.strip():
            raise ValueError("text outside XML sentence elements is not admitted")
        elements = tuple(block)
        if any(
            sentence.tag != "sentence"
            or sentence.attrib
            or len(sentence)
            or (sentence.tail and sentence.tail.strip())
            for sentence in elements
        ):
            raise ValueError("XML blocks may contain only sentence elements")
        if block.tail and block.tail.strip():
            raise ValueError("text between XML blocks is not admitted")
        sentences.append(tuple(sentence.text or "" for sentence in elements))
    return sentences[0], sentences[1]


def _markdown_sequence_pair(
    content: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if "```" in content:
        raise ValueError("Markdown code fences are not admitted")
    lines = tuple(line for line in content.strip().splitlines() if line.strip())
    if not lines or lines[0] != "## Descriptive":
        raise ValueError("the descriptive Markdown heading is missing")
    requesting_headings = tuple(
        index for index, line in enumerate(lines) if line == "## Requesting"
    )
    if len(requesting_headings) != 1:
        raise ValueError("the requesting Markdown heading is missing or repeated")
    boundary = requesting_headings[0]
    if any(line.startswith("#") for line in lines[1:boundary]):
        raise ValueError("another Markdown heading appears in the descriptive block")
    if any(line.startswith("#") for line in lines[boundary + 1 :]):
        raise ValueError("another Markdown heading appears in the requesting block")
    descriptive_lines = lines[1:boundary]
    requesting_lines = lines[boundary + 1 :]
    if any(
        not line.startswith("- ")
        for line in (*descriptive_lines, *requesting_lines)
    ):
        raise ValueError("every Markdown sentence must be one '- ' list item")
    return (
        tuple(line[2:] for line in descriptive_lines),
        tuple(line[2:] for line in requesting_lines),
    )


def _tagged_text_sequence_pair(
    content: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    lines = tuple(content.strip().splitlines())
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
        not line.startswith("- ")
        for line in (*descriptive_lines, *requesting_lines)
    ):
        raise ValueError("every tagged-text sentence must be one '- ' list item")
    return (
        tuple(line[2:] for line in descriptive_lines),
        tuple(line[2:] for line in requesting_lines),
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
        return ParsedBlocks("", "", (), (), "unknown_format", output_format)
    try:
        descriptive, requesting = parser(content)
    except Exception as error:  # noqa: BLE001 - parse failure is result data
        return ParsedBlocks(
            "",
            "",
            (),
            (),
            f"invalid_{output_format}",
            f"{type(error).__name__}: {error}",
        )
    return ParsedBlocks(
        " ".join(descriptive),
        " ".join(requesting),
        descriptive,
        requesting,
        "parsed",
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
