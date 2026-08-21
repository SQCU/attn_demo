#!/usr/bin/env python3
"""Measure a completed Minimax H3 Gemma query campaign end to end.

This is a durable campaign evaluator, not a network test.  It reads every
span, request, and result row; checks the exact query algebra and wire-format
projections; and publishes one immutable JSON receipt beside the campaign.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence
import time

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
RESPONSE_SCHEMA_VERSION = "minimax_h3_query_response/v1"
OBSERVATION_SYSTEM = (
    "Reason from ordered visual evidence literally and temporally. Separate "
    "what each anchor visibly establishes from the transition you infer. Do "
    "not identify a series or production and do not invent unsupported events. "
    "Return only the object required by the supplied JSON schema."
)
CONTINUATION_SYSTEM = (
    "Reason from ordered reference frames and their structured factual "
    "annotation, then write a concrete audiovisual continuation. Preserve the "
    "established initial facts, follow the requested intervention exactly, and "
    "return only the object required by the supplied JSON schema."
)
MAX_RECORDED_PROBLEMS = 4096


class Part(NamedTuple):
    path: str
    sha256: str
    bytes: int
    rows: int
    metadata: Mapping[str, str]


class Dataset(NamedTuple):
    rows: tuple[dict[str, Any], ...]
    parts: tuple[Part, ...]


class ProblemLedger:
    __slots__ = ("by_code", "problems", "total")

    def __init__(self) -> None:
        self.by_code: Counter[str] = Counter()
        self.problems: list[dict[str, Any]] = []
        self.total = 0

    def add(self, code: str, message: str, **context: Any) -> None:
        self.total += 1
        self.by_code[code] += 1
        if len(self.problems) < MAX_RECORDED_PROBLEMS:
            self.problems.append(
                {"code": code, "message": message, "context": context}
            )


def _path(value: str | Path, base: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while content := stream.read(1 << 20):
            digest.update(content)
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _json(path: Path, ledger: ProblemLedger, code: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except Exception as error:  # noqa: BLE001 - malformed artifacts are evidence
        ledger.add(code, f"could not read JSON: {type(error).__name__}: {error}", path=str(path))
        return {}
    if not isinstance(value, dict):
        ledger.add(code, "top-level JSON value is not an object", path=str(path))
        return {}
    return value


def _metadata(path: Path) -> dict[str, str]:
    metadata = pq.ParquetFile(path).schema_arrow.metadata or {}
    return {
        key.decode("utf-8", errors="replace"): value.decode("utf-8", errors="replace")
        for key, value in metadata.items()
    }


def _dataset(
    directory: Path,
    *,
    expected_format: str,
    expected_phase: str,
    row_cap: int,
    ledger: ProblemLedger,
) -> Dataset:
    rows: list[dict[str, Any]] = []
    parts: list[Part] = []
    paths = tuple(sorted(directory.glob("part-*.parquet")))
    if not paths:
        ledger.add("dataset_missing", "no Parquet parts found", directory=str(directory))
    for path in paths:
        try:
            parquet = pq.ParquetFile(path)
            physical_rows = int(parquet.metadata.num_rows)
            values = tuple(dict(row) for row in parquet.read().to_pylist())
            metadata = _metadata(path)
            parts.append(
                Part(
                    path=str(path),
                    sha256=_sha256_file(path),
                    bytes=path.stat().st_size,
                    rows=physical_rows,
                    metadata=metadata,
                )
            )
            rows.extend(values)
            if physical_rows != len(values):
                ledger.add("parquet_row_count", "physical and decoded row counts differ", path=str(path), physical=physical_rows, decoded=len(values))
            if physical_rows < 1 or physical_rows > row_cap:
                ledger.add("parquet_part_cap", "part row count is outside the admitted range", path=str(path), rows=physical_rows, cap=row_cap)
            if metadata.get("format") != expected_format or metadata.get("phase") != expected_phase:
                ledger.add("parquet_metadata", "part metadata does not match its dataset", path=str(path), expected_format=expected_format, expected_phase=expected_phase, observed=metadata)
        except Exception as error:  # noqa: BLE001 - corrupt parts belong in receipt
            ledger.add("parquet_read", f"could not read part: {type(error).__name__}: {error}", path=str(path))
    return Dataset(tuple(rows), tuple(parts))


def _digest(*parts: object, size: int = 16) -> str:
    return hashlib.blake2b(
        "\0".join(str(part) for part in parts).encode("utf-8"), digest_size=size
    ).hexdigest()


def _seed(campaign_seed: int, *parts: object) -> int:
    return int(_digest(campaign_seed, *parts, size=8), 16) & 0x7FFF_FFFF


def _expected_query_id(row: Mapping[str, Any], campaign_seed: int) -> str:
    return "h3query-" + _digest(
        campaign_seed,
        row.get("phase", ""),
        row.get("span_id", ""),
        row.get("presentation_id", ""),
        row.get("parent_query_id", ""),
        row.get("directive_id", ""),
        row.get("sentence_count", 0),
        row.get("rollout_ordinal", 0),
        size=16,
    )


def _expected_schema(row: Mapping[str, Any]) -> dict[str, Any]:
    phase = str(row["phase"])
    sentence_count = int(row["sentence_count"])
    sentence_array = {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "minItems": sentence_count,
        "maxItems": sentence_count,
    }
    common = {
        "schema_version": {"type": "string", "const": RESPONSE_SCHEMA_VERSION},
        "phase": {"type": "string", "const": phase},
    }
    if phase == "observation":
        anchor_count = len(row["anchor_paths"])
        roles = ("start", "end") if anchor_count == 2 else ("start", "middle", "end")
        properties = {
            **common,
            "anchor_observations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "anchor_ordinal": {"type": "integer", "minimum": 0, "maximum": anchor_count - 1},
                        "anchor_role": {"type": "string", "enum": list(roles)},
                        "visible_facts": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "minItems": 1,
                            "maxItems": 32,
                        },
                    },
                    "required": ["anchor_ordinal", "anchor_role", "visible_facts"],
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
        required = ["schema_version", "phase", "anchor_observations", "temporal_inference", "sentences"]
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
        required = ["schema_version", "phase", "retained_facts", "continuation_outline", "sentences"]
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


def _validate_instance(
    value: Any,
    schema: Mapping[str, Any],
    path: str,
    query_id: str,
    ledger: ProblemLedger,
) -> None:
    expected_type = schema.get("type")
    matches = {
        "object": isinstance(value, Mapping),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
    }.get(str(expected_type), True)
    if not matches:
        ledger.add("schema_instance_type", "response value has the wrong JSON type", query_id=query_id, path=path, expected=expected_type, observed=type(value).__name__)
        return
    if "const" in schema and value != schema["const"]:
        ledger.add("schema_instance_const", "response value differs from schema const", query_id=query_id, path=path, expected=schema["const"], observed=value)
    if "enum" in schema and value not in schema["enum"]:
        ledger.add("schema_instance_enum", "response value is outside schema enum", query_id=query_id, path=path, allowed=schema["enum"], observed=value)
    if isinstance(value, str) and len(value) < int(schema.get("minLength", 0)):
        ledger.add("schema_instance_string", "response string is too short", query_id=query_id, path=path)
    if isinstance(value, int) and not isinstance(value, bool):
        if "minimum" in schema and value < int(schema["minimum"]):
            ledger.add("schema_instance_integer", "response integer is below minimum", query_id=query_id, path=path, observed=value)
        if "maximum" in schema and value > int(schema["maximum"]):
            ledger.add("schema_instance_integer", "response integer is above maximum", query_id=query_id, path=path, observed=value)
    if isinstance(value, list):
        if len(value) < int(schema.get("minItems", 0)) or len(value) > int(schema.get("maxItems", len(value))):
            ledger.add("schema_instance_cardinality", "response array violates exact/bounded cardinality", query_id=query_id, path=path, observed=len(value), minimum=schema.get("minItems"), maximum=schema.get("maxItems"))
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for ordinal, item in enumerate(value):
                _validate_instance(item, item_schema, f"{path}[{ordinal}]", query_id, ledger)
    if isinstance(value, Mapping):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        for name in required:
            if name not in value:
                ledger.add("schema_instance_required", "response object omits a required property", query_id=query_id, path=path, property=name)
        unknown = sorted(str(name) for name in value if name not in properties)
        if schema.get("additionalProperties") is False and unknown:
            ledger.add("schema_instance_additional", "response object has additional properties", query_id=query_id, path=path, properties=unknown)
        for name, child_schema in properties.items():
            if name in value and isinstance(child_schema, Mapping):
                _validate_instance(value[name], child_schema, f"{path}.{name}", query_id, ledger)


def _duplicates(rows: Sequence[Mapping[str, Any]], key: str) -> tuple[str, ...]:
    counts = Counter(str(row.get(key, "")) for row in rows)
    return tuple(sorted(value for value, count in counts.items() if count != 1))


def _check_count(ledger: ProblemLedger, code: str, observed: int, expected: int) -> None:
    if observed != expected:
        ledger.add(code, "dataset cardinality differs from campaign algebra", observed=observed, expected=expected)


def _response_text(raw: str) -> str:
    document = json.loads(raw)
    content = document["choices"][0]["message"]["content"]
    if isinstance(content, str):
        return content.strip()
    return "".join(
        str(item["text"])
        for item in content
        if isinstance(item, Mapping) and "text" in item
    ).strip()


def _expected_replica(span_id: str, replicas: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    digest = hashlib.blake2b(span_id.encode("utf-8"), digest_size=8).digest()
    return replicas[int.from_bytes(digest, "big") % len(replicas)]


def _index(
    rows: Sequence[dict[str, Any]],
    key: str,
    dataset: str,
    ledger: ProblemLedger,
) -> dict[str, dict[str, Any]]:
    duplicated = _duplicates(rows, key)
    for value in duplicated:
        ledger.add("duplicate_row_key", "logical row occurs a non-unit number of times", dataset=dataset, key=key, value=value)
    return {str(row.get(key, "")): row for row in rows}


def _check_pool(
    pool: Mapping[str, Any], pool_path: Path, ledger: ProblemLedger
) -> tuple[Mapping[str, Any], ...]:
    if pool.get("format") != "minimax_h3_gemma4_pool_receipt/v1":
        ledger.add("pool_format", "pool receipt has the wrong format", observed=pool.get("format"))
    spec_json = _canonical(pool.get("calibration_spec", {}))
    spec_sha = _sha256_bytes(spec_json.encode("utf-8"))
    if pool.get("calibration_spec_sha256") != spec_sha:
        ledger.add("pool_spec_hash", "calibration specification hash differs", expected=spec_sha, observed=pool.get("calibration_spec_sha256"))
    seed = "\0".join((str(pool.get("deployment_configuration_sha256", "")), spec_sha, str(pool.get("negotiated_at", ""))))
    receipt_id = "h3pool-" + hashlib.blake2b(seed.encode("utf-8"), digest_size=12).hexdigest()
    if pool.get("receipt_id") != receipt_id:
        ledger.add("pool_receipt_id", "pool receipt identifier is not content-derived as declared", expected=receipt_id, observed=pool.get("receipt_id"))
    for path_key, hash_key in (("deployment_path", "deployment_configuration_sha256"), ("calibration_parquet", "calibration_parquet_sha256")):
        target = _path(str(pool.get(path_key, "")))
        if not target.is_file():
            ledger.add("pool_artifact_missing", "pool artifact is missing", field=path_key, path=str(target))
        else:
            observed = _sha256_file(target)
            if observed != pool.get(hash_key):
                ledger.add("pool_artifact_hash", "pool artifact hash differs", field=path_key, expected=pool.get(hash_key), observed=observed)
    replicas = tuple(value for value in pool.get("replicas", ()) if isinstance(value, Mapping))
    if len(replicas) != 4 or len({str(value.get("name")) for value in replicas}) != len(replicas):
        ledger.add("pool_replica_set", "pool does not contain four uniquely named replicas", count=len(replicas))
    for replica in replicas:
        if replica.get("continuous_capable") is not True or int(replica.get("health_http_status", 0)) != 200 or int(replica.get("models_http_status", 0)) != 200:
            ledger.add("pool_replica_admission", "replica was not fully admitted", replica=replica.get("name"))
        if int(replica.get("admitted_max_in_flight", 0)) < 1:
            ledger.add("pool_replica_lanes", "replica has no admitted lanes", replica=replica.get("name"))
    if not pool_path.is_file():
        ledger.add("pool_receipt_missing", "configured pool receipt is missing", path=str(pool_path))
    return replicas


def _check_axes(campaign: Mapping[str, Any], ledger: ProblemLedger) -> tuple[int, int]:
    axes = campaign["query_design"]
    presentations = tuple(str(value) for value in axes["presentations"])
    sentences = tuple(int(value) for value in axes["sentence_counts"])
    directives = tuple(str(value["directive_id"]) for value in axes["directives"])
    if presentations != ("start_end", "start_middle_end"):
        ledger.add("presentation_axes", "presentation axis is not the exact two-view design", observed=presentations)
    if sentences != (4, 5, 6, 7, 8):
        ledger.add("sentence_axes", "sentence axis is not the exact 4..8 design", observed=sentences)
    if len(directives) != 4 or len(set(directives)) != 4:
        ledger.add("directive_axes", "directive axis is not four unique interventions", observed=directives)
    children = len(sentences) * len(directives)
    per_span = children * len(presentations)
    if int(axes["materialized_continuations_per_span"]) != per_span or children != 20 or per_span != 40:
        ledger.add("materialized_axes", "declared materialization is not 20 children per parent and 40 per span", children_per_parent=children, children_per_span=per_span, declared=axes["materialized_continuations_per_span"])
    labeler = campaign["labeler"]
    policy = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "max_tokens": 16000,
    }
    observed = {key: labeler.get(key) for key in policy}
    if observed != policy:
        ledger.add("sampling_policy", "campaign is not using the declared untruncated autoregressive policy", expected=policy, observed=observed)
    return children, per_span


def _check_spans(
    spans: Sequence[dict[str, Any]], artifact_root: Path, expected: int, ledger: ProblemLedger
) -> dict[str, dict[str, Any]]:
    _check_count(ledger, "span_count", len(spans), expected)
    indexed = _index(spans, "span_id", "spans", ledger)
    seen_anchors: set[str] = set()
    for span_id, row in indexed.items():
        paths = tuple(str(value) for value in row.get("anchor_paths", ()))
        hashes = tuple(str(value) for value in row.get("anchor_sha256", ()))
        if len(paths) != 3 or len(hashes) != 3:
            ledger.add("span_anchor_geometry", "span does not have start/middle/end anchor triples", span_id=span_id, paths=len(paths), hashes=len(hashes))
            continue
        for relative, expected_hash in zip(paths, hashes):
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts:
                ledger.add("anchor_path", "anchor path is not artifact-relative", span_id=span_id, path=relative)
                continue
            absolute = artifact_root / path
            if not absolute.is_file():
                ledger.add("anchor_missing", "anchor file is missing", span_id=span_id, path=str(absolute))
            elif relative not in seen_anchors:
                seen_anchors.add(relative)
                observed_hash = _sha256_file(absolute)
                if observed_hash != expected_hash:
                    ledger.add("anchor_hash", "anchor bytes differ from recorded digest", span_id=span_id, path=relative, expected=expected_hash, observed=observed_hash)
    return indexed


def _expected_observation_prompt(row: Mapping[str, Any]) -> tuple[str, str, str]:
    count = int(row["sentence_count"])
    return (
        OBSERVATION_SYSTEM,
        "The supplied images are ordered temporal anchors from one contiguous three-second span. ",
        "Populate anchor_observations in supplied-image order, then temporal_inference, then sentences. In exactly "
        f"{count} sentence-array elements, describe the starting state, ending state, visible subjects, setting, composition, art treatment, and only the motion supported between the anchors. Each element must be one complete sentence.",
    )


def _check_request_common(
    row: Mapping[str, Any], span: Mapping[str, Any], campaign_seed: int, ledger: ProblemLedger
) -> None:
    query_id = str(row.get("query_id", ""))
    if query_id != _expected_query_id(row, campaign_seed):
        ledger.add("query_id", "query identifier differs from mixed-radix address", query_id=query_id)
    if int(row.get("sampling_seed", -1)) != _seed(campaign_seed, "sampling", query_id):
        ledger.add("sampling_seed", "sampling seed differs from query address", query_id=query_id)
    prompt = "\0".join((str(row.get("system_prompt", "")), str(row.get("prefix_prompt", "")), str(row.get("suffix_prompt", ""))))
    if row.get("prompt_sha256") != _sha256_bytes(prompt.encode("utf-8")):
        ledger.add("request_prompt_hash", "request prompt digest differs", query_id=query_id)
    for name in ("span_id", "collection_id", "media_id", "source_path", "start_seconds", "middle_seconds", "end_seconds"):
        if row.get(name) != span.get(name):
            ledger.add("request_span_provenance", "request field differs from its span", query_id=query_id, field=name, expected=span.get(name), observed=row.get(name))


def _check_observations(
    rows: Sequence[dict[str, Any]], spans: Mapping[str, dict[str, Any]], campaign: Mapping[str, Any], ledger: ProblemLedger
) -> dict[str, dict[str, Any]]:
    seed = int(campaign["sampling"]["seed"])
    presentations = tuple(str(value) for value in campaign["query_design"]["presentations"])
    sentence_counts = tuple(int(value) for value in campaign["query_design"]["sentence_counts"])
    indexed = _index(rows, "query_id", "observation requests", ledger)
    pairs = Counter((str(row.get("span_id")), str(row.get("presentation_id"))) for row in rows)
    for span_id in spans:
        for presentation in presentations:
            if pairs[(span_id, presentation)] != 1:
                ledger.add("observation_axis", "span/presentation does not have exactly one observation", span_id=span_id, presentation=presentation, count=pairs[(span_id, presentation)])
    for query_id, row in indexed.items():
        span = spans.get(str(row.get("span_id")))
        if span is None:
            ledger.add("observation_span", "observation references an unknown span", query_id=query_id)
            continue
        _check_request_common(row, span, seed, ledger)
        presentation = str(row.get("presentation_id"))
        positions = (0, 2) if presentation == "start_end" else (0, 1, 2)
        expected_paths = [span["anchor_paths"][index] for index in positions]
        expected_hashes = [span["anchor_sha256"][index] for index in positions]
        if list(row.get("anchor_paths", ())) != expected_paths or list(row.get("anchor_sha256", ())) != expected_hashes:
            ledger.add("observation_anchor_order", "observation anchors are not the declared ordered projection", query_id=query_id)
        expected_count = sentence_counts[_seed(seed, "observation-sentences", span["span_id"], presentation) % len(sentence_counts)]
        if row.get("phase") != "observation" or row.get("parent_query_id") != "" or row.get("directive_id") != "factual_observation" or int(row.get("rollout_ordinal", -1)) != 0 or int(row.get("sentence_count", -1)) != expected_count:
            ledger.add("observation_address", "observation address fields differ from campaign algebra", query_id=query_id)
        expected_prompts = _expected_observation_prompt(row)
        observed_prompts = (row.get("system_prompt"), row.get("prefix_prompt"), row.get("suffix_prompt"))
        if observed_prompts != expected_prompts:
            ledger.add("observation_prompt", "observation prompt differs from declared reasoning program", query_id=query_id)
    return indexed


def _result_successes(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row.get("query_id")): row for row in rows if row.get("status") == "success"}


def _check_continuations(
    rows: Sequence[dict[str, Any]], observations: Mapping[str, dict[str, Any]], observation_results: Sequence[dict[str, Any]], spans: Mapping[str, dict[str, Any]], campaign: Mapping[str, Any], children_per_parent: int, ledger: ProblemLedger
) -> dict[str, dict[str, Any]]:
    seed = int(campaign["sampling"]["seed"])
    directives = {str(value["directive_id"]): str(value["instruction"]) for value in campaign["query_design"]["directives"]}
    counts = tuple(int(value) for value in campaign["query_design"]["sentence_counts"])
    successes = _result_successes(observation_results)
    indexed = _index(rows, "query_id", "continuation requests", ledger)
    by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_span: Counter[str] = Counter()
    for row in rows:
        by_parent[str(row.get("parent_query_id"))].append(row)
        by_span[str(row.get("span_id"))] += 1
    for parent_id in observations:
        children = by_parent.get(parent_id, [])
        if len(children) != children_per_parent:
            ledger.add("continuation_parent_cardinality", "parent does not have exactly 20 children", parent_query_id=parent_id, observed=len(children), expected=children_per_parent)
        axes = Counter((str(row.get("directive_id")), int(row.get("sentence_count", -1))) for row in children)
        for directive in directives:
            for count in counts:
                if axes[(directive, count)] != 1:
                    ledger.add("continuation_cartesian_axis", "parent is missing or duplicates one 4x5 coordinate", parent_query_id=parent_id, directive_id=directive, sentence_count=count, observed=axes[(directive, count)])
    for span_id in spans:
        if by_span[span_id] != 40:
            ledger.add("continuation_span_cardinality", "span does not have exactly 40 continuations", span_id=span_id, observed=by_span[span_id])
    for query_id, row in indexed.items():
        parent_id = str(row.get("parent_query_id"))
        parent = observations.get(parent_id)
        parent_result = successes.get(parent_id)
        span = spans.get(str(row.get("span_id")))
        if parent is None or parent_result is None or span is None:
            ledger.add("continuation_parent", "continuation lacks a known successful factual parent", query_id=query_id, parent_query_id=parent_id)
            continue
        _check_request_common(row, span, seed, ledger)
        for name in ("span_id", "collection_id", "media_id", "presentation_id", "anchor_paths", "anchor_sha256", "source_path", "start_seconds", "middle_seconds", "end_seconds"):
            if row.get(name) != parent.get(name):
                ledger.add("continuation_parent_geometry", "child geometry differs from factual parent", query_id=query_id, field=name)
        factual = str(parent_result.get("structured_response_json", "")).strip()
        expected_prefix = f"The ordered anchors have this factual annotation object:\n{factual}\n\nPreserve those initial facts. "
        if row.get("prefix_prompt") != expected_prefix:
            ledger.add("continuation_parent_embedding", "child does not embed the exact canonical parent object", query_id=query_id, parent_query_id=parent_id)
        directive = str(row.get("directive_id"))
        count = int(row.get("sentence_count", -1))
        expected_suffix = f"{directives.get(directive, '')} Populate retained_facts, then continuation_outline, then sentences. Write exactly {count} sentence-array elements, each containing one complete sentence."
        if row.get("phase") != "continuation" or int(row.get("rollout_ordinal", -1)) != 0 or row.get("system_prompt") != CONTINUATION_SYSTEM or row.get("suffix_prompt") != expected_suffix:
            ledger.add("continuation_prompt", "continuation prompt/address differs from declared program", query_id=query_id)
    return indexed


def _check_result(
    result: Mapping[str, Any], request: Mapping[str, Any], replicas: Sequence[Mapping[str, Any]], pool: Mapping[str, Any], labeler: Mapping[str, Any], ledger: ProblemLedger
) -> bool:
    query_id = str(request["query_id"])
    expected_replica = _expected_replica(str(request["span_id"]), replicas)
    route_mismatch = (
        result.get("replica") != expected_replica["name"]
        or result.get("endpoint") != expected_replica["continuous_url"]
    )
    expected_parameters = {name: labeler[name] for name in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty", "max_tokens")}
    checks = {
        "span_id": request["span_id"],
        "presentation_id": request["presentation_id"],
        "directive_id": request["directive_id"],
        "sampling_seed": request["sampling_seed"],
        "replica": expected_replica["name"],
        "endpoint": expected_replica["continuous_url"],
        "model": expected_replica["served_model_name"],
        "deployment_configuration_sha256": pool["deployment_configuration_sha256"],
        "pool_receipt_id": pool["receipt_id"],
        "prompt_sha256": request["prompt_sha256"],
        "expected_sentence_count": request["sentence_count"],
    }
    for name, expected in checks.items():
        if result.get(name) != expected:
            ledger.add("result_provenance", "result field differs from request/pool authority", query_id=query_id, field=name, expected=expected, observed=result.get(name))
    for field, expected in (("request_parameters_json", expected_parameters), ("anchor_sha256_json", list(request["anchor_sha256"])), ("provenance_json", dict(request))):
        try:
            observed = json.loads(str(result.get(field, "")))
        except Exception as error:  # noqa: BLE001
            ledger.add("result_json_projection", f"recorded JSON field is malformed: {error}", query_id=query_id, field=field)
        else:
            if observed != expected:
                ledger.add("result_json_projection", "recorded JSON field differs from its exact source", query_id=query_id, field=field)
    try:
        schema_document = json.loads(str(result.get("response_schema_json", "")))
    except Exception as error:  # noqa: BLE001
        ledger.add("response_schema_json", f"recorded schema is malformed: {error}", query_id=query_id)
        schema_document = {}
    expected_schema = _expected_schema(request)
    if schema_document != expected_schema:
        ledger.add("response_schema_exact", "recorded schema differs from the complete request-specific schema", query_id=query_id)
    schema_text = str(result.get("response_schema_json", ""))
    if result.get("response_schema_sha256") != _sha256_bytes(schema_text.encode("utf-8")):
        ledger.add("response_schema_hash", "recorded schema digest differs", query_id=query_id)
    if result.get("status") != "success" or result.get("parse_status") != "matched" or result.get("error") not in ("", None) or int(result.get("http_status", 0)) != 200:
        ledger.add("result_status", "query did not terminate as a schema-matched HTTP success", query_id=query_id, status=result.get("status"), parse_status=result.get("parse_status"), error=result.get("error"), http_status=result.get("http_status"))
    try:
        roundtrip_content = _response_text(str(result.get("raw_response", "")))
    except Exception as error:  # noqa: BLE001
        ledger.add("raw_response", f"raw response cannot be projected through choices[0].message.content: {error}", query_id=query_id)
        roundtrip_content = ""
    if roundtrip_content != result.get("response_content"):
        ledger.add("response_content_roundtrip", "response_content is not the exact raw response projection", query_id=query_id)
    try:
        document = json.loads(str(result.get("response_content", "")))
    except Exception as error:  # noqa: BLE001
        ledger.add("response_content_json", f"response content is not JSON: {error}", query_id=query_id)
        return route_mismatch
    canonical = _canonical(document)
    if result.get("structured_response_json") != canonical:
        ledger.add("structured_response_canonical", "structured response is not the canonical response-content object", query_id=query_id)
    inner_schema = schema_document.get("json_schema", {}).get("schema", {}) if isinstance(schema_document, Mapping) else {}
    if isinstance(inner_schema, Mapping):
        _validate_instance(document, inner_schema, "$", query_id, ledger)
    sentences = document.get("sentences", []) if isinstance(document, Mapping) else []
    stripped = [value.strip() for value in sentences] if isinstance(sentences, list) and all(isinstance(value, str) for value in sentences) else []
    try:
        recorded_sentences = json.loads(str(result.get("sentences_json", "")))
    except Exception as error:  # noqa: BLE001
        ledger.add("sentences_json", f"sentences projection is malformed: {error}", query_id=query_id)
        recorded_sentences = None
    if recorded_sentences != stripped or result.get("parsed_text") != " ".join(stripped) or int(result.get("observed_sentence_count", -1)) != len(stripped):
        ledger.add("sentence_projection", "sentences_json, parsed_text, or observed count is not the exact sentence projection", query_id=query_id)
    reasoning_keys = ("anchor_observations", "temporal_inference") if request["phase"] == "observation" else ("retained_facts", "continuation_outline")
    reasoning = {key: document.get(key) for key in reasoning_keys} if isinstance(document, Mapping) else {}
    if result.get("reasoning_trace_json") != _canonical(reasoning):
        ledger.add("reasoning_projection", "reasoning trace is not the exact phase-specific projection", query_id=query_id)
    if request["phase"] == "observation" and isinstance(document, Mapping):
        anchors = document.get("anchor_observations", [])
        roles = ("start", "end") if len(request["anchor_paths"]) == 2 else ("start", "middle", "end")
        if isinstance(anchors, list):
            for ordinal, role in enumerate(roles):
                value = anchors[ordinal] if ordinal < len(anchors) else {}
                if not isinstance(value, Mapping) or value.get("anchor_ordinal") != ordinal or value.get("anchor_role") != role:
                    ledger.add("anchor_observation_order", "anchor observation does not preserve supplied-image ordinal and role", query_id=query_id, ordinal=ordinal, role=role)
    return route_mismatch


def _check_results(
    rows: Sequence[dict[str, Any]], requests: Mapping[str, dict[str, Any]], replicas: Sequence[Mapping[str, Any]], pool: Mapping[str, Any], campaign: Mapping[str, Any], phase: str, ledger: ProblemLedger
) -> dict[str, Any]:
    indexed = _index(rows, "query_id", f"{phase} results", ledger)
    missing = sorted(set(requests) - set(indexed))
    extra = sorted(set(indexed) - set(requests))
    for query_id in missing:
        ledger.add("result_missing", "request has no result row", phase=phase, query_id=query_id)
    for query_id in extra:
        ledger.add("result_orphan", "result has no request row", phase=phase, query_id=query_id)
    route_mismatches = 0
    for query_id in sorted(set(requests) & set(indexed)):
        route_mismatches += int(
            _check_result(
                indexed[query_id],
                requests[query_id],
                replicas,
                pool,
                campaign["labeler"],
                ledger,
            )
        )
    attempts = Counter(int(row.get("attempts", 0)) for row in rows)
    max_attempts = int(campaign["labeler"]["max_attempts"])
    for row in rows:
        attempt = int(row.get("attempts", 0))
        if attempt < 1 or attempt > max_attempts:
            ledger.add("retry_attempts", "attempt count is outside configured retry program", phase=phase, query_id=row.get("query_id"), attempts=attempt, max_attempts=max_attempts)
    retried = tuple(row for row in rows if int(row.get("attempts", 0)) > 1)
    return {
        "attempt_distribution": {str(key): attempts[key] for key in sorted(attempts)},
        "retry_exercised": bool(retried),
        "retried_rows": len(retried),
        "retried_successes": sum(row.get("status") == "success" for row in retried),
        "retried_failures": sum(row.get("status") != "success" for row in retried),
        "retry_not_exercised_is_failure": False,
        "deterministic_route_problem_count": route_mismatches,
    }


def _part_document(dataset: Dataset, expected_parts: int | None = None) -> dict[str, Any]:
    digest = hashlib.sha256()
    for part in dataset.parts:
        digest.update(f"{part.path}\0{part.sha256}\0{part.bytes}\0{part.rows}\n".encode("utf-8"))
    return {
        "part_count": len(dataset.parts),
        "expected_part_count": expected_parts,
        "row_count": len(dataset.rows),
        "bytes": sum(part.bytes for part in dataset.parts),
        "inventory_sha256": digest.hexdigest(),
        "parts": [part._asdict() for part in dataset.parts],
    }


def _atomic_json(destination: Path, payload: Mapping[str, Any]) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with temporary.open("xb") as stream:
        stream.write((json.dumps(dict(payload), indent=2) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, destination)
    except FileExistsError:
        return False
    finally:
        temporary.unlink()
    directory = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return True


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    ledger = ProblemLedger()
    configuration_path = arguments.configuration.resolve()
    campaign = _json(configuration_path, ledger, "campaign_configuration")
    artifact_root = _path(str(campaign.get("artifact_root", "")))
    manifest_path = artifact_root / "campaign-manifest.json"
    manifest = _json(manifest_path, ledger, "campaign_manifest")
    pool_path = _path(str(campaign.get("labeler", {}).get("pool_receipt", "")))
    pool = _json(pool_path, ledger, "pool_receipt")
    replicas = _check_pool(pool, pool_path, ledger)
    children_per_parent, children_per_span = _check_axes(campaign, ledger)
    configuration_sha = _sha256_file(configuration_path)
    if manifest.get("configuration_sha256") != configuration_sha or Path(str(manifest.get("configuration", ""))).resolve() != configuration_path:
        ledger.add("campaign_manifest_provenance", "manifest does not bind the exact campaign configuration", expected_path=str(configuration_path), expected_sha256=configuration_sha, observed_path=manifest.get("configuration"), observed_sha256=manifest.get("configuration_sha256"))
    request_cap = int(campaign["labeler"]["request_shard_rows"])
    result_cap = int(campaign["labeler"]["result_part_rows"])
    spans_data = _dataset(artifact_root / "spans", expected_format="minimax_h3_reference_spans_v1", expected_phase="spans", row_cap=request_cap, ledger=ledger)
    observation_requests_data = _dataset(artifact_root / "requests/observations", expected_format="minimax_h3_query_requests_v1", expected_phase="observations", row_cap=request_cap, ledger=ledger)
    continuation_requests_data = _dataset(artifact_root / "requests/continuations", expected_format="minimax_h3_query_requests_v1", expected_phase="continuations", row_cap=request_cap, ledger=ledger)
    observation_results_data = _dataset(artifact_root / "results/observations", expected_format="minimax_h3_query_results_v1", expected_phase="observations", row_cap=result_cap, ledger=ledger)
    continuation_results_data = _dataset(artifact_root / "results/continuations", expected_format="minimax_h3_query_results_v1", expected_phase="continuations", row_cap=result_cap, ledger=ledger)
    span_count = int(campaign["sampling"]["span_count"])
    presentation_count = len(campaign["query_design"]["presentations"])
    observation_count = span_count * presentation_count
    continuation_count = span_count * children_per_span
    for observed, expected, code in (
        (manifest.get("span_count"), span_count, "manifest_span_count"),
        (manifest.get("observation_request_count"), observation_count, "manifest_observation_count"),
        (manifest.get("materialized_continuation_request_count"), continuation_count, "manifest_continuation_count"),
    ):
        if observed != expected:
            ledger.add(code, "manifest cardinality differs from config-derived cardinality", observed=observed, expected=expected)
    _check_count(ledger, "observation_request_count", len(observation_requests_data.rows), observation_count)
    _check_count(ledger, "continuation_request_count", len(continuation_requests_data.rows), continuation_count)
    _check_count(ledger, "observation_result_count", len(observation_results_data.rows), observation_count)
    _check_count(ledger, "continuation_result_count", len(continuation_results_data.rows), continuation_count)
    spans = _check_spans(spans_data.rows, artifact_root, span_count, ledger)
    observations = _check_observations(observation_requests_data.rows, spans, campaign, ledger)
    continuation_requests = _check_continuations(continuation_requests_data.rows, observations, observation_results_data.rows, spans, campaign, children_per_parent, ledger)
    observation_retry = _check_results(observation_results_data.rows, observations, replicas, pool, campaign, "observations", ledger)
    continuation_retry = _check_results(continuation_results_data.rows, continuation_requests, replicas, pool, campaign, "continuations", ledger)
    expected_span_parts = math.ceil(span_count / request_cap)
    expected_observation_parts = math.ceil(observation_count / request_cap)
    expected_continuation_parts = sum(math.ceil(part.rows * children_per_parent / request_cap) for part in observation_requests_data.parts)
    for observed, expected, dataset in (
        (len(spans_data.parts), expected_span_parts, "spans"),
        (len(observation_requests_data.parts), expected_observation_parts, "observation_requests"),
        (len(continuation_requests_data.parts), expected_continuation_parts, "continuation_requests"),
    ):
        if observed != expected:
            ledger.add("request_part_count", "physical request part count differs from compilation geometry", dataset=dataset, observed=observed, expected=expected)
    all_results = (*observation_results_data.rows, *continuation_results_data.rows)
    replica_names = tuple(str(replica["name"]) for replica in replicas)
    distributions = {
        phase: dict(sorted(Counter(str(row.get("replica")) for row in rows).items()))
        for phase, rows in (("observations", observation_results_data.rows), ("continuations", continuation_results_data.rows), ("all", all_results))
    }
    covered = tuple(sorted(name for name in replica_names if distributions["all"].get(name, 0) > 0))
    all_replica_coverage = set(covered) == set(replica_names)
    if not all_replica_coverage:
        ledger.add("replica_coverage", "campaign did not exercise every admitted replica", expected=replica_names, observed=covered)
    input_digest = hashlib.sha256()
    for dataset in (spans_data, observation_requests_data, continuation_requests_data, observation_results_data, continuation_results_data):
        for part in dataset.parts:
            input_digest.update(f"{part.path}\0{part.sha256}\n".encode("utf-8"))
    evaluator_sha = _sha256_file(Path(__file__))
    pool_sha = _sha256_file(pool_path)
    measurement_seed = "\0".join((configuration_sha, pool_sha, input_digest.hexdigest(), evaluator_sha))
    measurement_id = "h3querymeasure-" + hashlib.blake2b(measurement_seed.encode("utf-8"), digest_size=12).hexdigest()
    output = arguments.output.expanduser().resolve() if arguments.output else artifact_root / "receipts/query-pool-measurements" / f"{measurement_id}.json"
    receipt = {
        "format": "minimax_h3_gemma_query_pool_measurement/v1",
        "measurement_id": measurement_id,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if ledger.total == 0 else "FAIL",
        "problem_count": ledger.total,
        "problem_counts_by_code": dict(sorted(ledger.by_code.items())),
        "recorded_problem_count": len(ledger.problems),
        "omitted_problem_count": ledger.total - len(ledger.problems),
        "problems": ledger.problems,
        "evaluator_path": str(Path(__file__).resolve()),
        "evaluator_sha256": evaluator_sha,
        "campaign_configuration": str(configuration_path),
        "campaign_configuration_sha256": configuration_sha,
        "campaign_manifest": str(manifest_path),
        "pool_receipt": str(pool_path),
        "pool_receipt_id": pool.get("receipt_id"),
        "pool_receipt_sha256": pool_sha,
        "artifact_root": str(artifact_root),
        "cardinalities": {
            "configured_spans": span_count,
            "observations": observation_count,
            "continuations": continuation_count,
            "children_per_observation": children_per_parent,
            "continuations_per_span": children_per_span,
        },
        "datasets": {
            "spans": _part_document(spans_data, expected_span_parts),
            "observation_requests": _part_document(observation_requests_data, expected_observation_parts),
            "continuation_requests": _part_document(continuation_requests_data, expected_continuation_parts),
            "observation_results": _part_document(observation_results_data),
            "continuation_results": _part_document(continuation_results_data),
        },
        "routing": {
            "deterministic_route_problem_count": (
                observation_retry["deterministic_route_problem_count"]
                + continuation_retry["deterministic_route_problem_count"]
            ),
            "replica_distributions": distributions,
            "covered_replicas": covered,
            "all_admitted_replicas_covered": all_replica_coverage,
        },
        "retry_coverage": {
            "observations": observation_retry,
            "continuations": continuation_retry,
            "retry_exercised": observation_retry["retry_exercised"] or continuation_retry["retry_exercised"],
            "retry_not_exercised_is_failure": False,
        },
        "input_inventory_sha256": input_digest.hexdigest(),
    }
    published = _atomic_json(output, receipt)
    durable = receipt if published else json.loads(output.read_text())
    print(
        json.dumps(
            {
                "receipt": str(output),
                "measurement_id": durable["measurement_id"],
                "status": durable["status"],
                "problem_count": durable["problem_count"],
                "published": published,
            },
            indent=2,
        )
    )
    raise SystemExit(0 if durable["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
