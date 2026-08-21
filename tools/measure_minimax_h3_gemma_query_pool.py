#!/usr/bin/env python3
"""Measure one completed Minimax H3 Gemma two-block query campaign.

Artifact integrity and sampling coverage determine the receipt status.  Gemma
formatting behavior remains measured evidence: parsing, sentence cardinality,
block order, wrapper extraction, reasoning use, and truncation never become
retry grounds or integrity failures merely because they differ from a prompt.
"""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.minimax_h3_query_campaign import (  # noqa: E402
    compile_query_requests,
    construct_query_axes,
)
from codec.minimax_h3_campaign_artifacts import (  # noqa: E402
    REPLICA_ROUTE_ABI,
    REPLICA_ROUTE_SALT,
    replica_route_index,
)
from codec.minimax_h3_query_results import (  # noqa: E402
    RESULT_SCHEMA,
    parse_blocks,
)


MAX_RECORDED_PROBLEMS = 4096
STREAM_BATCH_ROWS = 64
EXPECTED_PRESENTATIONS = ("start_end", "start_middle_end")
EXPECTED_BLOCK_SENTENCE_COUNTS = (4, 5, 6, 7, 8)
EXPECTED_OUTPUT_FORMATS = ("yaml", "xml", "markdown", "json", "tagged_text")
EXPECTED_RELATIONS = {
    "bitcrush_chromatic_smear": "continuation_under_corruption",
    "melting_cake_cut": "allusive_material_transformation",
    "low_budget_animatic": "allusive_production_pastiche",
    "model_free_continuation": "semantic_contradiction",
}
EXPECTED_POLICY_BASE = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "max_completion_tokens": 16384,
    "chat_template_kwargs": {
        "enable_thinking": True,
        "preserve_thinking": False,
    },
    "include_reasoning": True,
}
FORBIDDEN_POLICY_KEYS = frozenset(
    {
        "response_format",
        "guided_json",
        "guided_decoding",
        "guided_regex",
        "guided_grammar",
        "reasoning_effort",
        "max_tokens",
    }
)
SLIM_RESULT_FIELDS = (
    "query_id", "presentation_id", "directive_id", "semantic_relation",
    "expected_descriptive_sentence_count",
    "expected_requesting_sentence_count", "output_format", "parse_status",
    "wrapper_status", "block_order", "sentence_counts_match", "replica",
    "endpoint", "model", "deployment_configuration_sha256",
    "pool_receipt_id", "finish_reason", "http_status", "prompt_tokens",
    "completion_tokens", "total_tokens", "reasoning_tokens",
    "latency_seconds", "attempts", "outcome", "resume_complete",
    "completed_at", "provenance_sha256", "request_policy_sha256",
)


class Part(NamedTuple):
    path: str
    sha256: str
    bytes: int
    rows: int
    metadata: Mapping[str, str]


class Dataset(NamedTuple):
    parts: tuple[Part, ...]
    physical_rows: int


class RawProjection(NamedTuple):
    final: str
    reasoning: str
    reasoning_content: str
    finish_reason: str
    usage_json: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    reasoning_tokens: int | None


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


def _artifact_sha256(
    path: Path, ledger: ProblemLedger, code: str
) -> str:
    try:
        return _sha256_file(path)
    except Exception as error:  # noqa: BLE001 - absent artifacts are evidence
        ledger.add(
            code,
            f"could not hash artifact: {type(error).__name__}: {error}",
            path=str(path),
        )
        return ""


def _canonical(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _json(path: Path, ledger: ProblemLedger, code: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except Exception as error:  # noqa: BLE001 - malformed artifacts are evidence
        ledger.add(
            code,
            f"could not read JSON: {type(error).__name__}: {error}",
            path=str(path),
        )
        return {}
    if not isinstance(value, dict):
        ledger.add(code, "top-level JSON is not an object", path=str(path))
        return {}
    return value


def _metadata(path: Path) -> dict[str, str]:
    metadata = pq.ParquetFile(path).schema_arrow.metadata or {}
    return {
        key.decode("utf-8", errors="replace"): value.decode(
            "utf-8", errors="replace"
        )
        for key, value in metadata.items()
    }


def _dataset(
    directory: Path,
    *,
    expected_format: str,
    expected_phase: str,
    row_cap: int,
    ledger: ProblemLedger,
    expected_schema: Any | None = None,
    allow_empty: bool = False,
    paths: Sequence[Path] | None = None,
) -> Dataset:
    parts: list[Part] = []
    selected = tuple(paths) if paths is not None else tuple(sorted(directory.glob("part-*.parquet")))
    if not selected and not allow_empty:
        ledger.add("dataset_missing", "no Parquet parts found", directory=str(directory))
    for path in selected:
        try:
            observed_sha256 = _sha256_file(path)
            observed_bytes = path.stat().st_size
        except Exception as error:  # noqa: BLE001 - unreadable paths are evidence
            ledger.add(
                "parquet_artifact_read",
                f"could not inventory part: {type(error).__name__}: {error}",
                path=str(path),
            )
            parts.append(Part(str(path), "", -1, -1, {}))
            continue
        try:
            parquet = pq.ParquetFile(path)
            metadata = _metadata(path)
            part = Part(
                str(path), observed_sha256, observed_bytes,
                int(parquet.metadata.num_rows), metadata,
            )
            parts.append(part)
            if not 1 <= part.rows <= row_cap:
                ledger.add("parquet_part_cap", "part row count is outside the admitted range", path=str(path), rows=part.rows, cap=row_cap)
            if metadata.get("format") != expected_format or metadata.get("phase") != expected_phase:
                ledger.add("parquet_metadata", "part metadata does not identify the expected dataset", path=str(path), expected_format=expected_format, expected_phase=expected_phase, observed=metadata)
            if expected_schema is not None and not parquet.schema_arrow.equals(expected_schema, check_metadata=False):
                ledger.add("parquet_schema", "result part does not use the declared Arrow ABI", path=str(path), observed=str(parquet.schema_arrow))
        except Exception as error:  # noqa: BLE001 - corrupt parts belong in receipt
            ledger.add("parquet_read", f"could not inspect part: {type(error).__name__}: {error}", path=str(path))
            parts.append(
                Part(str(path), observed_sha256, observed_bytes, -1, {})
            )
    return Dataset(
        tuple(parts), sum(max(part.rows, 0) for part in parts)
    )


def _manifest_dataset(
    artifact_root: Path,
    entries: object,
    *,
    relative_directory: Path,
    expected_format: str,
    expected_phase: str,
    expected_rows: int,
    row_cap: int,
    ledger: ProblemLedger,
) -> Dataset:
    expected_keys = {"path", "sha256", "bytes", "rows", "metadata", "logical_rows_sha256"}
    expected_part_count = math.ceil(expected_rows / row_cap)
    if not isinstance(entries, list):
        ledger.add("manifest_part_inventory", "manifest part inventory is not a list", dataset=relative_directory.as_posix())
        entries = []
    if len(entries) != expected_part_count:
        ledger.add("manifest_part_count", "manifest part count differs from shard geometry", dataset=relative_directory.as_posix(), observed=len(entries), expected=expected_part_count)
    declared: list[tuple[int, Mapping[str, Any], Path]] = []
    for ordinal, entry in enumerate(entries):
        if not isinstance(entry, Mapping) or set(entry) != expected_keys:
            ledger.add("manifest_part_shape", "manifest part entry has the wrong field set", dataset=relative_directory.as_posix(), ordinal=ordinal)
            continue
        expected_relative = relative_directory / f"part-{ordinal:06d}.parquet"
        relative = Path(str(entry["path"]))
        if relative.is_absolute() or ".." in relative.parts or relative != expected_relative:
            ledger.add("manifest_part_path", "manifest part path differs from its ordinal address", dataset=relative_directory.as_posix(), ordinal=ordinal, expected=expected_relative.as_posix(), observed=relative.as_posix())
            continue
        path = artifact_root / relative
        declared.append((ordinal, entry, path))
        if not path.is_file():
            ledger.add("manifest_part_missing", "manifest-declared Parquet part is absent", path=str(path))
    actual_paths = tuple(sorted(path for path in (artifact_root / relative_directory).glob("part-*.parquet") if path.is_file()))
    declared_paths = tuple(path for _, _, path in declared)
    if declared_paths != actual_paths:
        ledger.add("manifest_part_set", "manifest and physical Parquet part sets differ", dataset=relative_directory.as_posix(), declared=[str(path) for path in declared_paths], observed=[str(path) for path in actual_paths])
    dataset = _dataset(
        artifact_root / relative_directory,
        expected_format=expected_format,
        expected_phase=expected_phase,
        row_cap=row_cap,
        ledger=ledger,
        paths=tuple(path for path in declared_paths if path.is_file()),
    )
    by_path = {part.path: part for part in dataset.parts}
    for ordinal, entry, path in declared:
        part = by_path.get(str(path))
        if part is None:
            continue
        observed_entry = {
            "path": path.relative_to(artifact_root).as_posix(),
            "sha256": part.sha256,
            "bytes": part.bytes,
            "rows": part.rows,
            "metadata": dict(part.metadata),
            "logical_rows_sha256": part.metadata.get("logical_rows_sha256"),
        }
        if _canonical(entry) != _canonical(observed_entry):
            ledger.add("manifest_part_projection", "Parquet part differs from its manifest inventory", path=str(path), expected=dict(entry), observed=observed_entry)
        if part.metadata.get("logical_row_count") != str(part.rows):
            ledger.add("manifest_logical_row_count", "logical row count metadata differs from Parquet row count", path=str(path))
        if ordinal + 1 < len(entries) and part.rows != row_cap:
            ledger.add("manifest_short_interior_part", "manifest contains a short non-final part", path=str(path), rows=part.rows, cap=row_cap)
    _check_count(ledger, "manifest_population_count", dataset.physical_rows, expected_rows)
    return dataset


def _manifest_schedule(
    artifact_root: Path,
    entry: object,
    schedule_identity_sha256: object,
    expected_rows: int,
    ledger: ProblemLedger,
) -> Mapping[str, Any]:
    expected_keys = {
        "path",
        "sha256",
        "bytes",
        "rows",
        "metadata",
        "logical_rows_sha256",
    }
    if not isinstance(entry, Mapping) or set(entry) != expected_keys:
        ledger.add(
            "manifest_schedule_shape",
            "schedule Parquet inventory has the wrong field set",
        )
        return {"declared": entry}
    declared = dict(entry)
    document: dict[str, Any] = {"declared": declared}
    expected_relative = (
        Path("analysis/span-schedules")
        / f"{schedule_identity_sha256}.parquet"
    )
    relative = Path(str(entry["path"]))
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or relative != expected_relative
    ):
        ledger.add(
            "manifest_schedule_path",
            "schedule Parquet path differs from its identity address",
            expected=expected_relative.as_posix(),
            observed=relative.as_posix(),
        )
        return document
    path = artifact_root / relative
    if not path.is_file() or path.is_symlink():
        ledger.add(
            "manifest_schedule_missing",
            "schedule Parquet is absent or not a regular file",
            path=str(path),
        )
        return document
    try:
        observed_sha256 = _sha256_file(path)
        observed_bytes = path.stat().st_size
    except Exception as error:  # noqa: BLE001 - unreadable bytes are evidence
        ledger.add(
            "manifest_schedule_artifact_read",
            f"could not inventory schedule: {type(error).__name__}: {error}",
            path=str(path),
        )
        document["observed_artifact"] = {
            "path": relative.as_posix(),
            "sha256": "",
            "bytes": -1,
        }
        return document
    document["observed_artifact"] = {
        "path": relative.as_posix(),
        "sha256": observed_sha256,
        "bytes": observed_bytes,
    }
    try:
        parquet = pq.ParquetFile(path)
        metadata = _metadata(path)
        part = Part(
            str(path),
            observed_sha256,
            observed_bytes,
            int(parquet.metadata.num_rows),
            metadata,
        )
    except Exception as error:  # noqa: BLE001 - corrupt artifacts are evidence
        ledger.add(
            "manifest_schedule_read",
            f"could not inspect schedule: {type(error).__name__}: {error}",
            path=str(path),
        )
        return document
    observed = {
        "path": relative.as_posix(),
        "sha256": part.sha256,
        "bytes": part.bytes,
        "rows": part.rows,
        "metadata": dict(part.metadata),
        "logical_rows_sha256": part.metadata.get("logical_rows_sha256"),
    }
    document["observed"] = observed
    if _canonical(declared) != _canonical(observed):
        ledger.add(
            "manifest_schedule_projection",
            "schedule Parquet differs from its manifest inventory",
            expected=declared,
            observed=observed,
        )
    expected_metadata_keys = {
        "format",
        "schedule_identity_sha256",
        "schedule_identity_json",
        "logical_row_count",
        "logical_rows_sha256",
    }
    identity_json = part.metadata.get("schedule_identity_json", "")
    if set(part.metadata) != expected_metadata_keys:
        ledger.add(
            "manifest_schedule_metadata_shape",
            "schedule Parquet metadata has the wrong field set",
            observed=sorted(part.metadata),
        )
    if (
        part.metadata.get("format")
        != "minimax_h3_balanced_span_schedule_v1"
        or part.metadata.get("schedule_identity_sha256")
        != schedule_identity_sha256
        or _sha256_bytes(identity_json.encode("utf-8"))
        != schedule_identity_sha256
        or part.metadata.get("logical_row_count") != str(expected_rows)
    ):
        ledger.add(
            "manifest_schedule_metadata",
            "schedule Parquet metadata does not bind the selected schedule",
            path=str(path),
            observed=dict(part.metadata),
        )
    _check_count(
        ledger,
        "manifest_schedule_population",
        part.rows,
        expected_rows,
    )
    for _ in _rows(Dataset((part,), part.rows), ledger):
        pass
    return document


def _rows(dataset: Dataset, ledger: ProblemLedger) -> Iterable[dict[str, Any]]:
    for part in dataset.parts:
        if part.rows < 0:
            continue
        decoded_rows = 0
        logical_digest = (
            hashlib.sha256()
            if part.metadata.get("logical_rows_sha256")
            else None
        )
        try:
            parquet = pq.ParquetFile(part.path)
            for batch in parquet.iter_batches(batch_size=STREAM_BATCH_ROWS):
                for value in batch.to_pylist():
                    row = dict(value)
                    decoded_rows += 1
                    if logical_digest is not None:
                        logical_digest.update(
                            json.dumps(
                                row, sort_keys=True, separators=(",", ":")
                            ).encode("utf-8")
                        )
                        logical_digest.update(b"\n")
                    yield row
        except Exception as error:  # noqa: BLE001 - corrupt parts are evidence
            ledger.add(
                "parquet_read",
                f"could not stream part: {type(error).__name__}: {error}",
                path=part.path,
            )
        if decoded_rows != part.rows:
            ledger.add(
                "parquet_row_count",
                "physical and decoded row counts differ",
                path=part.path,
                physical=part.rows,
                decoded=decoded_rows,
            )
        if (
            logical_digest is not None
            and logical_digest.hexdigest()
            != part.metadata.get("logical_rows_sha256")
        ):
            ledger.add(
                "parquet_logical_rows",
                "decoded logical rows differ from their declared digest",
                path=part.path,
            )


def _duplicates(
    rows: Sequence[Mapping[str, Any]], key: str
) -> tuple[str, ...]:
    counts = Counter(str(row.get(key, "")) for row in rows)
    return tuple(sorted(value for value, count in counts.items() if count != 1))


def _index(
    rows: Sequence[dict[str, Any]],
    key: str,
    dataset: str,
    ledger: ProblemLedger,
) -> dict[str, dict[str, Any]]:
    for value in _duplicates(rows, key):
        ledger.add(
            "duplicate_row_key",
            "logical row occurs a non-unit number of times",
            dataset=dataset,
            key=key,
            value=value,
        )
    return {str(row.get(key, "")): row for row in rows}


def _check_count(
    ledger: ProblemLedger, code: str, observed: int, expected: int
) -> None:
    if observed != expected:
        ledger.add(
            code,
            "dataset cardinality differs from campaign algebra",
            observed=observed,
            expected=expected,
        )


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: Any) -> bool:
    return isinstance(value, float) and math.isfinite(value)


def _is_finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _is_string_sequence(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and all(isinstance(item, str) for item in value)
    )


def _typed_fields(
    row: Mapping[str, Any],
    *,
    dataset: str,
    identity: str,
    strings: Sequence[str],
    integers: Sequence[str],
    reals: Sequence[str],
    ledger: ProblemLedger,
) -> None:
    for field in strings:
        if not isinstance(row.get(field), str):
            ledger.add(
                "coordinate_type",
                "coordinate is not a string",
                dataset=dataset,
                identity=identity,
                field=field,
                observed=type(row.get(field)).__name__,
            )
    for field in integers:
        if not _is_integer(row.get(field)):
            ledger.add(
                "coordinate_type",
                "coordinate is not an integer",
                dataset=dataset,
                identity=identity,
                field=field,
                observed=type(row.get(field)).__name__,
            )
    for field in reals:
        if not _is_real(row.get(field)):
            ledger.add(
                "coordinate_type",
                "coordinate is not a finite real",
                dataset=dataset,
                identity=identity,
                field=field,
                observed=type(row.get(field)).__name__,
            )


def _check_pool(
    pool: Mapping[str, Any], pool_path: Path, ledger: ProblemLedger
) -> tuple[tuple[Mapping[str, Any], ...], Mapping[str, Any]]:
    if pool.get("format") != "minimax_h3_gemma4_pool_receipt/v1":
        ledger.add("pool_format", "pool receipt has the wrong format", observed=pool.get("format"))
    spec_json = json.dumps(
        pool.get("calibration_spec", {}),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    spec_sha = _sha256_bytes(spec_json.encode("utf-8"))
    if pool.get("calibration_spec_sha256") != spec_sha:
        ledger.add("pool_spec_hash", "calibration specification hash differs")
    receipt_seed = "\0".join(
        (
            str(pool.get("deployment_configuration_sha256", "")),
            spec_sha,
            str(pool.get("negotiated_at", "")),
        )
    )
    expected_receipt_id = "h3pool-" + hashlib.blake2b(
        receipt_seed.encode("utf-8"), digest_size=12
    ).hexdigest()
    if pool.get("receipt_id") != expected_receipt_id:
        ledger.add(
            "pool_receipt_id",
            "pool receipt identifier is not content-derived as declared",
            expected=expected_receipt_id,
            observed=pool.get("receipt_id"),
        )
    artifact_inventory: dict[str, Any] = {}
    for path_key, hash_key in (
        ("deployment_path", "deployment_configuration_sha256"),
        ("calibration_parquet", "calibration_parquet_sha256"),
    ):
        target = _path(str(pool.get(path_key, "")))
        observed_hash = (
            _artifact_sha256(target, ledger, "pool_artifact_read")
            if target.is_file()
            else ""
        )
        artifact_inventory[path_key] = {
            "path": str(target),
            "exists": target.is_file(),
            "sha256": observed_hash,
        }
        if not target.is_file():
            ledger.add(
                "pool_artifact_missing",
                "pool artifact is missing",
                field=path_key,
                path=str(target),
            )
        elif observed_hash != pool.get(hash_key):
            ledger.add(
                "pool_artifact_hash",
                "pool artifact hash differs",
                field=path_key,
                path=str(target),
            )
    replica_values = pool.get("replicas", ())
    if not isinstance(replica_values, list):
        ledger.add(
            "pool_replica_shape",
            "pool replica inventory is not a list",
            observed=type(replica_values).__name__,
        )
        replica_values = []
    replicas = tuple(
        value for value in replica_values if isinstance(value, Mapping)
    )
    unique_names = len({str(row.get("name")) for row in replicas}) == 4
    if (
        len(replica_values) != 4
        or len(replicas) != 4
        or not unique_names
    ):
        ledger.add(
            "pool_replica_set",
            "pool does not contain four uniquely named replicas",
            physical_count=len(replica_values),
            mapping_count=len(replicas),
        )
    admitted_replicas: list[Mapping[str, Any]] = []
    for replica in replicas:
        health_status = replica.get("health_http_status")
        models_status = replica.get("models_http_status")
        admitted_lanes = replica.get("admitted_max_in_flight")
        admitted = (
            replica.get("continuous_capable") is True
            and _is_integer(health_status)
            and health_status == 200
            and _is_integer(models_status)
            and models_status == 200
            and _is_integer(admitted_lanes)
            and admitted_lanes >= 1
            and all(
                isinstance(replica.get(field), str)
                and bool(str(replica.get(field)))
                for field in ("name", "continuous_url", "served_model_name")
            )
        )
        if not admitted:
            ledger.add(
                "pool_replica_admission",
                "replica was not fully admitted",
                replica=replica.get("name"),
            )
        else:
            admitted_replicas.append(replica)
    if not pool_path.is_file():
        ledger.add("pool_receipt_missing", "configured pool receipt is missing", path=str(pool_path))
    return (
        tuple(admitted_replicas)
        if (
            len(replica_values) == len(replicas) == len(admitted_replicas) == 4
            and unique_names
        )
        else (),
        artifact_inventory,
    )


def _check_axes(campaign: Mapping[str, Any], ledger: ProblemLedger) -> int:
    design_value = campaign.get("query_design", {})
    design = design_value if isinstance(design_value, Mapping) else {}
    presentations_value = design.get("presentations", ())
    counts_value = design.get("block_sentence_counts", ())
    formats_value = design.get("output_formats", ())
    presentations = (
        tuple(presentations_value)
        if isinstance(presentations_value, list)
        else ()
    )
    counts = tuple(counts_value) if isinstance(counts_value, list) else ()
    formats = tuple(formats_value) if isinstance(formats_value, list) else ()
    directives_value = design.get("directives", ())
    directive_rows = directives_value if isinstance(directives_value, list) else ()
    directives = tuple(
        value for value in directive_rows if isinstance(value, Mapping)
    )
    relations = {
        str(value.get("directive_id")): str(value.get("semantic_relation"))
        for value in directives
    }
    if presentations != EXPECTED_PRESENTATIONS or not all(
        isinstance(value, str) for value in presentations
    ):
        ledger.add("presentation_axes", "presentation axis differs", observed=presentations)
    if counts != EXPECTED_BLOCK_SENTENCE_COUNTS or not all(
        _is_integer(value) for value in counts
    ):
        ledger.add("sentence_axes", "block sentence-count axis differs", observed=counts)
    if formats != EXPECTED_OUTPUT_FORMATS or not all(
        isinstance(value, str) for value in formats
    ):
        ledger.add("format_axes", "literal output-format axis differs", observed=formats)
    if relations != EXPECTED_RELATIONS or len(directives) != 4:
        ledger.add("directive_axes", "semantic intervention axis differs", observed=relations)
    labeler_value = campaign.get("labeler", {})
    labeler = labeler_value if isinstance(labeler_value, Mapping) else {}
    observed_base = {
        name: labeler.get(name)
        for name in EXPECTED_POLICY_BASE
        if name not in {"chat_template_kwargs", "include_reasoning"}
    }
    expected_base = {
        name: value
        for name, value in EXPECTED_POLICY_BASE.items()
        if name not in {"chat_template_kwargs", "include_reasoning"}
    }
    if _canonical(observed_base) != _canonical(expected_base):
        ledger.add(
            "sampling_policy",
            "campaign does not use the declared raw Gemma policy",
            expected=expected_base,
            observed=observed_base,
        )
    forbidden = sorted(FORBIDDEN_POLICY_KEYS.intersection(labeler))
    if forbidden:
        ledger.add(
            "guided_policy",
            "campaign configuration contains forbidden decoding controls",
            keys=forbidden,
        )
    return len(EXPECTED_PRESENTATIONS) * len(EXPECTED_RELATIONS) * len(
        EXPECTED_BLOCK_SENTENCE_COUNTS
    )


def _check_spans(
    rows: Sequence[dict[str, Any]],
    artifact_root: Path,
    expected_count: int,
    ledger: ProblemLedger,
) -> tuple[dict[str, dict[str, Any]], Mapping[str, Any]]:
    _check_count(ledger, "span_count", len(rows), expected_count)
    indexed = _index(rows, "span_id", "spans", ledger)
    seen_anchors: set[str] = set()
    anchor_inventory: list[tuple[str, str, int]] = []
    for span_id, row in indexed.items():
        _typed_fields(
            row,
            dataset="spans",
            identity=span_id,
            strings=("span_id", "collection_id", "media_id", "source_path", "relative_path"),
            integers=(
                "source_width",
                "source_height",
                "source_bytes",
                "candidate_index",
                "start_frame",
                "middle_frame",
                "end_frame",
                "stratum_ordinal",
                "stratum_candidate_begin",
                "stratum_candidate_end",
                "eligible_count",
            ),
            reals=(
                "source_duration_seconds",
                "source_fps",
                "start_seconds",
                "middle_seconds",
                "end_seconds",
                "conditional_inclusion_probability",
                "covariance_score",
                "covariance_trace",
                "leading_mass",
                "effective_rank",
                "lag_correlation",
                "maximum_step_ratio",
            ),
            ledger=ledger,
        )
        frames = tuple(row.get(name) for name in ("start_frame", "middle_frame", "end_frame"))
        seconds = tuple(row.get(name) for name in ("start_seconds", "middle_seconds", "end_seconds"))
        if all(_is_integer(value) for value in frames) and not frames[0] < frames[1] < frames[2]:
            ledger.add("span_frame_order", "span frame coordinates are not increasing", span_id=span_id, observed=frames)
        if all(_is_real(value) for value in seconds) and not seconds[0] < seconds[1] < seconds[2]:
            ledger.add("span_time_order", "span second coordinates are not increasing", span_id=span_id, observed=seconds)
        paths_value = row.get("anchor_paths")
        hashes_value = row.get("anchor_sha256")
        paths = tuple(paths_value) if _is_string_sequence(paths_value) else ()
        hashes = tuple(hashes_value) if _is_string_sequence(hashes_value) else ()
        if len(paths) != 3 or len(hashes) != 3:
            ledger.add("span_anchor_geometry", "span does not have three typed anchor paths and hashes", span_id=span_id)
            continue
        for relative, expected_hash in zip(paths, hashes, strict=True):
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts:
                ledger.add("anchor_path", "anchor path is not artifact-relative", span_id=span_id, path=relative)
                continue
            absolute = artifact_root / path
            if not absolute.is_file():
                ledger.add("anchor_missing", "anchor file is missing", span_id=span_id, path=str(absolute))
            elif relative not in seen_anchors:
                seen_anchors.add(relative)
                try:
                    observed_hash = _sha256_file(absolute)
                    observed_bytes = absolute.stat().st_size
                except Exception as error:  # noqa: BLE001 - bad anchors are evidence
                    ledger.add(
                        "anchor_read",
                        f"could not inventory anchor: {type(error).__name__}: {error}",
                        span_id=span_id,
                        path=relative,
                    )
                    anchor_inventory.append((relative, "", -1))
                    continue
                anchor_inventory.append(
                    (relative, observed_hash, observed_bytes)
                )
                if observed_hash != expected_hash:
                    ledger.add("anchor_hash", "anchor bytes differ from their digest", span_id=span_id, path=relative)
    digest = hashlib.sha256()
    for relative, observed_hash, byte_count in sorted(anchor_inventory):
        digest.update(
            f"{relative}\0{observed_hash}\0{byte_count}\n".encode("utf-8")
        )
    return indexed, {
        "file_count": len(anchor_inventory),
        "inventory_sha256": digest.hexdigest(),
    }


def _request_row(value: object) -> dict[str, Any]:
    return dict(value._asdict())  # type: ignore[attr-defined]


def _check_requests(
    rows: Iterable[dict[str, Any]],
    spans: Mapping[str, dict[str, Any]],
    campaign: Mapping[str, Any],
    per_span: int,
    ledger: ProblemLedger,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    design = campaign.get("query_design")
    sampling = campaign.get("sampling")
    try:
        axes = construct_query_axes(design) if isinstance(design, Mapping) else None
    except Exception as error:  # noqa: BLE001 - bad config is evidence
        ledger.add(
            "query_axes_authority",
            f"could not construct query axes: {type(error).__name__}: {error}",
        )
        axes = None
    seed_value = sampling.get("seed") if isinstance(sampling, Mapping) else None
    campaign_seed = seed_value if _is_integer(seed_value) else None
    if not _is_integer(seed_value):
        ledger.add(
            "campaign_seed_authority",
            "campaign seed is not an integer",
            observed=seed_value,
        )
    expected: dict[str, dict[str, Any]] = {}
    indexed: dict[str, dict[str, Any]] = {}
    query_ids: Counter[str] = Counter()
    by_span: Counter[str] = Counter()
    by_presentation: Counter[tuple[str, str]] = Counter()
    span_formats: dict[str, list[str]] = {}
    group_coordinates: dict[
        tuple[str, str, str], list[tuple[Any, Any, Any, str]]
    ] = {}
    type_failures: dict[str, tuple[tuple[str, str, str], ...]] = {}
    quarantined: set[str] = set()
    count_pairs: Counter[str] = Counter()
    physical_count = 0
    with tempfile.TemporaryDirectory(
        prefix="minimax-h3-query-measure-"
    ) as temporary, closing(
        sqlite3.connect(str(Path(temporary) / "canonical-rows.sqlite3"))
    ) as spool:
        spool.create_collation(
            "PYTHON_TEXT", lambda left, right: (left > right) - (left < right)
        )
        spool.executescript(
            "PRAGMA temp_store=FILE; PRAGMA journal_mode=OFF; "
            "PRAGMA synchronous=OFF; CREATE TABLE rows ("
            "population INTEGER NOT NULL, query_id TEXT NOT NULL, "
            "ordinal INTEGER NOT NULL, canonical TEXT NOT NULL, "
            "PRIMARY KEY (population, query_id, ordinal)) WITHOUT ROWID"
        )
        expected_ordinal = 0
        for span in (
            spans.values()
            if axes is not None and campaign_seed is not None
            else ()
        ):
            try:
                compiled = compile_query_requests(
                    spans=(span,), query_axes=axes, campaign_seed=campaign_seed
                )
            except Exception as error:  # noqa: BLE001 - bad spans are evidence
                ledger.add(
                    "request_compiler_authority",
                    f"could not compile span: {type(error).__name__}: {error}",
                    span_id=span.get("span_id"),
                )
                continue
            for value in compiled:
                expected_ordinal += 1
                row = _request_row(value)
                canonical = _canonical(row)
                query_id = str(row["query_id"])
                spool.execute(
                    "INSERT INTO rows VALUES (0, ?, ?, ?)",
                    (query_id, expected_ordinal, canonical),
                )
                row.pop("system_prompt")
                row.pop("user_prompt")
                row["_canonical_sha256"] = _sha256_bytes(
                    canonical.encode("utf-8")
                )
                row["_provenance_sha256"] = row["_canonical_sha256"]
                expected[query_id] = row
        regenerated_digest = hashlib.sha256()
        for (canonical,) in spool.execute(
            "SELECT canonical FROM rows WHERE population=0 "
            "ORDER BY query_id COLLATE PYTHON_TEXT, ordinal"
        ):
            regenerated_digest.update((str(canonical) + "\n").encode("utf-8"))
        regenerated_population_sha256 = regenerated_digest.hexdigest()
        spool.execute("DELETE FROM rows WHERE population=0")
        for row in rows:
            physical_count += 1
            query_id = str(row.get("query_id", ""))
            canonical = _canonical(row)
            spool.execute(
                "INSERT INTO rows VALUES (1, ?, ?, ?)",
                (query_id, physical_count, canonical),
            )
            canonical_sha256 = _sha256_bytes(canonical.encode("utf-8"))
            failures: list[tuple[str, str, str]] = []
            for field in (
                "query_id", "span_id", "collection_id", "media_id",
                "presentation_id", "directive_id", "semantic_relation",
                "output_format", "system_prompt", "user_prompt",
                "prompt_sha256", "source_path",
            ):
                if not isinstance(row.get(field), str):
                    failures.append((field, "string", type(row.get(field)).__name__))
            for field in (
                "length_pair_ordinal", "descriptive_sentence_count",
                "requesting_sentence_count", "sampling_seed",
            ):
                if not _is_integer(row.get(field)):
                    failures.append((field, "integer", type(row.get(field)).__name__))
            for field in ("start_seconds", "middle_seconds", "end_seconds"):
                if not _is_real(row.get(field)):
                    failures.append((field, "finite real", type(row.get(field)).__name__))
            for field in ("anchor_paths", "anchor_sha256"):
                if not _is_string_sequence(row.get(field)):
                    failures.append(
                        (field, "string sequence", type(row.get(field)).__name__)
                    )
            if failures:
                type_failures[query_id] = tuple(failures)
                quarantined.add(query_id)
                indexed.pop(query_id, None)
            elif query_id not in quarantined:
                type_failures.pop(query_id, None)
            authority = expected.get(query_id)
            if (
                not failures
                and authority is not None
                and authority["_canonical_sha256"] != canonical_sha256
            ):
                authority = dict(row)
                authority.pop("system_prompt", None)
                authority.pop("user_prompt", None)
                authority["_canonical_sha256"] = canonical_sha256
                authority["_provenance_sha256"] = canonical_sha256
            if authority is not None and query_id not in quarantined:
                indexed[query_id] = authority
            query_ids[query_id] += 1
            span_id = str(row.get("span_id"))
            presentation = str(row.get("presentation_id"))
            directive = str(row.get("directive_id"))
            output_format = str(row.get("output_format"))
            by_span[span_id] += 1
            by_presentation[(span_id, presentation)] += 1
            span_formats.setdefault(span_id, []).append(output_format)
            coordinates: list[Any] = []
            for coordinate in (
                row.get("length_pair_ordinal", -1),
                row.get("descriptive_sentence_count", -1),
                row.get("requesting_sentence_count", -1),
            ):
                try:
                    coordinate = int(coordinate)
                except (OverflowError, TypeError, ValueError):
                    coordinate = _canonical(coordinate)
                coordinates.append(coordinate)
            group_coordinates.setdefault(
                (span_id, presentation, directive), []
            ).append((*coordinates, output_format))
            count_pairs[
                f"{row.get('descriptive_sentence_count')}x{row.get('requesting_sentence_count')}"
            ] += 1
        request_digest = hashlib.sha256()
        for (canonical,) in spool.execute(
            "SELECT canonical FROM rows WHERE population=1 "
            "ORDER BY query_id COLLATE PYTHON_TEXT, ordinal"
        ):
            request_digest.update((str(canonical) + "\n").encode("utf-8"))
        request_population_sha256 = request_digest.hexdigest()

    for query_id in sorted(value for value, count in query_ids.items() if count != 1):
        ledger.add(
            "duplicate_row_key",
            "logical row occurs a non-unit number of times",
            dataset="query requests",
            key="query_id",
            value=query_id,
        )
    _check_count(
        ledger,
        "query_request_count",
        physical_count,
        len(spans) * per_span,
    )
    for missing in sorted(set(expected) - set(indexed)):
        ledger.add("request_missing", "compiled query is absent", query_id=missing)
    for extra in sorted(set(query_ids) - set(expected)):
        ledger.add("request_orphan", "query is outside compiled population", query_id=extra)
    for query_id in sorted(type_failures):
        for field, expected_type, observed_type in type_failures.get(query_id, ()):
            ledger.add(
                "coordinate_type",
                f"coordinate is not a {expected_type}",
                dataset="queries",
                identity=query_id,
                field=field,
                observed=observed_type,
            )
    for query_id in sorted(set(expected) & set(indexed)):
        if indexed[query_id]["_canonical_sha256"] != expected[query_id]["_canonical_sha256"]:
            ledger.add("request_projection", "request differs from regenerated compiler output", query_id=query_id)
    for span_id in spans:
        if by_span[span_id] != 40:
            ledger.add("query_span_cardinality", "span does not have forty queries", span_id=span_id, observed=by_span[span_id])
        observed_formats = Counter(span_formats.get(span_id, ()))
        if observed_formats != Counter({value: 8 for value in EXPECTED_OUTPUT_FORMATS}):
            ledger.add("query_span_formats", "span does not contain eight of every literal format", span_id=span_id, observed=dict(observed_formats))
        for presentation in EXPECTED_PRESENTATIONS:
            if by_presentation[(span_id, presentation)] != 20:
                ledger.add("query_presentation_cardinality", "span presentation does not have twenty queries", span_id=span_id, presentation=presentation, observed=by_presentation[(span_id, presentation)])
            for directive in EXPECTED_RELATIONS:
                prefix = (span_id, presentation, directive)
                coordinates = group_coordinates.get(prefix, ())
                ordinals = Counter(value[0] for value in coordinates)
                descriptive = Counter(value[1] for value in coordinates)
                requesting = Counter(value[2] for value in coordinates)
                formats = Counter(value[3] for value in coordinates)
                expected_once = Counter({value: 1 for value in EXPECTED_BLOCK_SENTENCE_COUNTS})
                if ordinals != Counter({value: 1 for value in range(5)}):
                    ledger.add("query_ordinals", "query group does not cover ordinals 0..4 exactly once", span_id=span_id, presentation=presentation, directive=directive, observed=dict(ordinals))
                if descriptive != expected_once:
                    ledger.add("descriptive_marginal", "descriptive 4..8 marginal is not uniform", span_id=span_id, presentation=presentation, directive=directive, observed=dict(descriptive))
                if requesting != expected_once:
                    ledger.add("requesting_marginal", "requesting 4..8 marginal is not uniform", span_id=span_id, presentation=presentation, directive=directive, observed=dict(requesting))
                if formats != Counter({value: 1 for value in EXPECTED_OUTPUT_FORMATS}):
                    ledger.add("format_marginal", "query group does not cover every literal format", span_id=span_id, presentation=presentation, directive=directive, observed=dict(formats))
    return indexed, {
        "physical_request_row_count": physical_count,
        "request_population_sha256": request_population_sha256,
        "regenerated_population_sha256": regenerated_population_sha256,
        "requested_count_pairs": dict(sorted(count_pairs.items())),
    }


def _expected_replica(
    span_id: str, replicas: Sequence[Mapping[str, Any]]
) -> Mapping[str, Any] | None:
    if not replicas:
        return None
    return replicas[replica_route_index(span_id, len(replicas))]


def _request_policy(
    request: Mapping[str, Any],
    labeler: Mapping[str, Any],
    query_id: str,
    ledger: ProblemLedger,
) -> dict[str, Any] | None:
    try:
        return {
            "temperature": float(labeler["temperature"]),
            "top_p": float(labeler["top_p"]),
            "top_k": int(labeler["top_k"]),
            "min_p": float(labeler["min_p"]),
            "repetition_penalty": float(labeler["repetition_penalty"]),
            "frequency_penalty": float(labeler["frequency_penalty"]),
            "presence_penalty": float(labeler["presence_penalty"]),
            "max_completion_tokens": int(labeler["max_completion_tokens"]),
            "seed": int(request["sampling_seed"]),
            "chat_template_kwargs": dict(
                EXPECTED_POLICY_BASE["chat_template_kwargs"]
            ),
            "include_reasoning": True,
        }
    except (KeyError, OverflowError, TypeError, ValueError) as error:
        ledger.add(
            "request_policy_authority",
            f"request policy authority is malformed: {type(error).__name__}: {error}",
            query_id=query_id,
        )
        return None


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
    except (OverflowError, TypeError, ValueError):
        return None


def _raw_projection(raw: str) -> RawProjection:
    document = json.loads(raw)
    choice = document["choices"][0]
    message = choice["message"]
    usage = document.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    if not isinstance(details, Mapping):
        details = {}
    return RawProjection(
        _message_text(message.get("content")),
        _message_text(message.get("reasoning")),
        _message_text(message.get("reasoning_content")),
        _message_text(choice.get("finish_reason")),
        _canonical(usage),
        _optional_int(usage.get("prompt_tokens")),
        _optional_int(usage.get("completion_tokens")),
        _optional_int(usage.get("total_tokens")),
        _optional_int(details.get("reasoning_tokens")),
    )


ATTEMPT_HISTORY_FIELDS = frozenset(
    {
        "ordinal",
        "delay_seconds",
        "started_at",
        "completed_at",
        "latency_seconds",
        "http_status",
        "error_kind",
        "error",
        "retryable",
        "raw_response",
    }
)


def _timestamp(value: Any) -> datetime | None:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.utcoffset() is not None else None


def _check_attempt_history(
    result: Mapping[str, Any],
    labeler: Mapping[str, Any],
    query_id: str,
    ledger: ProblemLedger,
) -> tuple[Mapping[str, Any], ...]:
    encoded = str(result.get("attempt_history_json", ""))
    try:
        value = json.loads(encoded)
    except Exception as error:  # noqa: BLE001 - malformed history is evidence
        ledger.add(
            "attempt_history_json",
            f"attempt history is not JSON: {type(error).__name__}: {error}",
            query_id=query_id,
        )
        return ()
    if not isinstance(value, list) or not all(
        isinstance(attempt, Mapping) for attempt in value
    ):
        ledger.add(
            "attempt_history_shape",
            "attempt history is not a list of mappings",
            query_id=query_id,
        )
        return ()
    attempts = tuple(value)
    if encoded != _canonical(value):
        ledger.add(
            "attempt_history_canonical",
            "attempt history is not canonically encoded",
            query_id=query_id,
        )
    backoff_value = labeler.get("retry_backoff_seconds")
    backoff = float(backoff_value) if _is_finite_number(backoff_value) else None
    if backoff is None:
        ledger.add(
            "retry_schedule_authority",
            "retry backoff is not a finite number",
            query_id=query_id,
            observed=backoff_value,
        )
    if result.get("attempts") != len(attempts):
        ledger.add(
            "attempt_history_count",
            "attempt count differs from history length",
            query_id=query_id,
            recorded=result.get("attempts"),
            observed=len(attempts),
        )
    previous_completed: datetime | None = None
    for index, attempt in enumerate(attempts):
        if frozenset(attempt) != ATTEMPT_HISTORY_FIELDS:
            ledger.add(
                "attempt_history_fields",
                "attempt history row has the wrong field set",
                query_id=query_id,
                ordinal=index + 1,
                observed=sorted(str(field) for field in attempt),
            )
        expected_delay = (
            0.0
            if index == 0
            else backoff * index
            if backoff is not None
            else None
        )
        if attempt.get("ordinal") != index + 1:
            ledger.add(
                "attempt_history_ordinal",
                "attempt ordinal differs from execution order",
                query_id=query_id,
                expected=index + 1,
                observed=attempt.get("ordinal"),
            )
        delay = attempt.get("delay_seconds")
        if expected_delay is not None and (
            not _is_finite_number(delay)
            or not math.isclose(
                float(delay), expected_delay, rel_tol=0.0, abs_tol=1.0e-9
            )
        ):
            ledger.add(
                "attempt_history_delay",
                "attempt delay differs from configured retry schedule",
                query_id=query_id,
                ordinal=index + 1,
                expected=expected_delay,
                observed=delay,
            )
        started = _timestamp(attempt.get("started_at"))
        completed = _timestamp(attempt.get("completed_at"))
        latency = attempt.get("latency_seconds")
        if started is None or completed is None or completed < started:
            ledger.add(
                "attempt_history_time",
                "attempt timestamps are missing, naive, or reversed",
                query_id=query_id,
                ordinal=index + 1,
            )
        elif not _is_finite_number(latency) or not math.isclose(
            float(latency),
            (completed - started).total_seconds(),
            rel_tol=0.0,
            abs_tol=2.0e-6,
        ):
            ledger.add(
                "attempt_history_latency",
                "attempt latency differs from its timestamp interval",
                query_id=query_id,
                ordinal=index + 1,
            )
        if (
            previous_completed is not None
            and started is not None
            and started < previous_completed
        ):
            ledger.add(
                "attempt_history_order",
                "attempts overlap or are out of temporal order",
                query_id=query_id,
                ordinal=index + 1,
            )
        if completed is not None:
            previous_completed = completed
        if index + 1 < len(attempts) and attempt.get("retryable") is not True:
            ledger.add(
                "attempt_history_retry",
                "a non-final attempt did not authorize its successor",
                query_id=query_id,
                ordinal=index + 1,
            )
    if attempts:
        final = attempts[-1]
        final_fields = {
            "raw_response": result.get("raw_response"),
            "http_status": result.get("http_status"),
            "error_kind": result.get("transport_error_kind"),
            "retryable": result.get("transport_retryable"),
        }
        for field, expected in final_fields.items():
            if final.get(field) != expected:
                ledger.add(
                    "attempt_history_final_projection",
                    "top-level transport field differs from the final attempt",
                    query_id=query_id,
                    field=field,
                )
        if result.get("transport_error_kind") and final.get("error") != result.get(
            "error"
        ):
            ledger.add(
                "attempt_history_final_error",
                "top-level transport error differs from the final attempt",
                query_id=query_id,
            )
        expected_exhausted = bool(final.get("error") and final.get("retryable"))
        if result.get("transport_retry_exhausted") is not expected_exhausted:
            ledger.add(
                "transport_retry_exhausted",
                "retry-exhausted projection differs from the final attempt",
                query_id=query_id,
            )
        outer_started = _timestamp(result.get("started_at"))
        outer_completed = _timestamp(result.get("completed_at"))
        first_started = _timestamp(attempts[0].get("started_at"))
        final_completed = _timestamp(final.get("completed_at"))
        if (
            outer_started is None
            or outer_completed is None
            or first_started is None
            or final_completed is None
            or not outer_started <= first_started <= final_completed <= outer_completed
        ):
            ledger.add(
                "attempt_history_envelope",
                "attempt history lies outside the result timestamp envelope",
                query_id=query_id,
            )
        elif not _is_finite_number(result.get("latency_seconds")) or not math.isclose(
            float(result["latency_seconds"]),
            (outer_completed - outer_started).total_seconds(),
            rel_tol=0.0,
            abs_tol=2.0e-6,
        ):
            ledger.add(
                "result_latency",
                "result latency differs from its timestamp envelope",
                query_id=query_id,
            )
    return attempts


def _expected_outcome(
    result: Mapping[str, Any], parse_status: str, count_match: bool
) -> str:
    transport_error = bool(str(result.get("transport_error_kind", "")))
    retryable = bool(result.get("transport_retryable"))
    if transport_error and retryable:
        return "transport_retry_exhausted"
    if result.get("transport_error_kind") == "protocol_error":
        return "protocol_error"
    if transport_error:
        return "transport_terminal_error"
    if bool(result.get("truncated")):
        return "truncated"
    if parse_status != "parsed":
        return "parse_error"
    if not count_match:
        return "count_mismatch"
    return "success"


def _check_result(
    result: Mapping[str, Any],
    request: Mapping[str, Any],
    replicas: Sequence[Mapping[str, Any]],
    pool: Mapping[str, Any],
    labeler: Mapping[str, Any],
    ledger: ProblemLedger,
) -> dict[str, Any]:
    query_id = str(request.get("query_id", ""))
    replica = _expected_replica(str(request.get("span_id", "")), replicas)
    if replica is None:
        ledger.add(
            "result_route_authority",
            "no admitted replica population can route this result",
            query_id=query_id,
        )
    direct = {
        "query_id": request.get("query_id"),
        "span_id": request.get("span_id"),
        "collection_id": request.get("collection_id"),
        "media_id": request.get("media_id"),
        "source_path": request.get("source_path"),
        "start_seconds": request.get("start_seconds"),
        "middle_seconds": request.get("middle_seconds"),
        "end_seconds": request.get("end_seconds"),
        "anchor_paths": request.get("anchor_paths"),
        "anchor_sha256": request.get("anchor_sha256"),
        "presentation_id": request.get("presentation_id"),
        "directive_id": request.get("directive_id"),
        "semantic_relation": request.get("semantic_relation"),
        "length_pair_ordinal": request.get("length_pair_ordinal"),
        "expected_descriptive_sentence_count": request.get(
            "descriptive_sentence_count"
        ),
        "expected_requesting_sentence_count": request.get(
            "requesting_sentence_count"
        ),
        "output_format": request.get("output_format"),
        "sampling_seed": request.get("sampling_seed"),
        "prompt_sha256": request.get("prompt_sha256"),
    }
    if replica is not None:
        direct.update(
            {
                "replica": replica.get("name"),
                "endpoint": replica.get("continuous_url"),
                "model": replica.get("served_model_name"),
                "receipt_admitted_max_in_flight": replica.get(
                    "admitted_max_in_flight"
                ),
            }
        )
    for field in ("deployment_configuration_sha256", "receipt_id"):
        value = pool.get(field)
        if isinstance(value, str):
            direct[
                "pool_receipt_id" if field == "receipt_id" else field
            ] = value
    for field, expected in direct.items():
        if _canonical(result.get(field)) != _canonical(expected):
            ledger.add("result_provenance", "result field differs from request or route authority", query_id=query_id, field=field, expected=expected, observed=result.get(field))
    run_lanes = result.get("run_max_in_flight")
    admitted_lanes = (
        replica.get("admitted_max_in_flight")
        if replica is not None
        else None
    )
    if (
        not _is_integer(run_lanes)
        or not _is_integer(admitted_lanes)
        or not 1 <= int(run_lanes) <= admitted_lanes
    ):
        ledger.add("result_route_lanes", "run concurrency is outside replica admission", query_id=query_id, observed=run_lanes)
    provenance_json = str(result.get("provenance_json", ""))
    if _sha256_bytes(provenance_json.encode("utf-8")) != request.get("_provenance_sha256"):
        ledger.add("result_json_projection", "recorded JSON projection differs from its authority", query_id=query_id, field="provenance_json")
    if result.get("provenance_sha256") != request.get("_provenance_sha256"):
        ledger.add("result_projection_hash", "recorded projection digest differs", query_id=query_id, field="provenance_sha256")
    policy = _request_policy(request, labeler, query_id, ledger)
    if policy is not None:
        policy_json = _canonical(policy)
        policy_sha256 = _sha256_bytes(policy_json.encode("utf-8"))
        if result.get("request_policy_json") != policy_json:
            ledger.add("result_json_projection", "recorded JSON projection differs from its authority", query_id=query_id, field="request_policy_json")
        if result.get("request_policy_sha256") != policy_sha256:
            ledger.add("result_projection_hash", "recorded projection digest differs", query_id=query_id, field="request_policy_sha256")
    attempts = result.get("attempts")
    maximum_attempts = labeler.get("max_attempts")
    if (
        not _is_integer(attempts)
        or not _is_integer(maximum_attempts)
        or not 1 <= int(attempts) <= maximum_attempts
    ):
        ledger.add("retry_attempts", "attempt count is outside the configured transport program", query_id=query_id, observed=attempts)
    _check_attempt_history(result, labeler, query_id, ledger)
    transport_kind = str(result.get("transport_error_kind", ""))
    if not transport_kind:
        try:
            raw = _raw_projection(str(result.get("raw_response", "")))
        except Exception as error:  # noqa: BLE001 - corrupt raw response is evidence
            ledger.add("raw_response", f"successful transport envelope cannot be projected: {type(error).__name__}: {error}", query_id=query_id)
        else:
            projections = {
                "response_final": raw.final,
                "response_reasoning": raw.reasoning,
                "response_reasoning_content": raw.reasoning_content,
                "finish_reason": raw.finish_reason,
                "usage_json": raw.usage_json,
                "prompt_tokens": raw.prompt_tokens,
                "completion_tokens": raw.completion_tokens,
                "total_tokens": raw.total_tokens,
                "reasoning_tokens": raw.reasoning_tokens,
            }
            for field, expected in projections.items():
                if result.get(field) != expected:
                    ledger.add("raw_projection", "result field is not the exact raw API projection", query_id=query_id, field=field)
            reasoning_text = raw.reasoning if raw.reasoning.strip() else raw.reasoning_content
            if result.get("reasoning_text") != reasoning_text:
                ledger.add("reasoning_projection", "canonical reasoning text differs from raw reasoning channels", query_id=query_id)
    parsed = (
        parse_blocks(
            str(result.get("response_final", "")),
            str(request.get("output_format", "")),
        )
        if not transport_kind
        else None
    )
    if parsed is None:
        parse_status = "transport_error"
        descriptive_sentences: tuple[str, ...] = ()
        requesting_sentences: tuple[str, ...] = ()
        transport_parse_fields = {
            "parse_status": "transport_error",
            "block_order": (),
            "block_order_conformant": None,
            "response_envelope": "",
            "wrapper_status": "unavailable",
            "descriptive_sentences": (),
            "requesting_sentences": (),
            "descriptive": "",
            "requesting": "",
            "response_final": "",
            "response_reasoning": "",
            "response_reasoning_content": "",
            "reasoning_text": "",
            "finish_reason": "",
            "usage_json": "",
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "reasoning_tokens": None,
        }
        for field, expected in transport_parse_fields.items():
            if _canonical(result.get(field)) != _canonical(expected):
                ledger.add(
                    "transport_empty_projection",
                    "transport failure carries a nonempty response projection",
                    query_id=query_id,
                    field=field,
                )
    else:
        parse_status = parsed.parse_status
        descriptive_sentences = parsed.descriptive_sentences
        requesting_sentences = parsed.requesting_sentences
        parsed_fields = {
            "parse_status": parsed.parse_status,
            "block_order": parsed.block_order,
            "block_order_conformant": parsed.block_order_conformant,
            "response_envelope": parsed.response_envelope,
            "wrapper_status": parsed.wrapper_status,
            "descriptive_sentences": parsed.descriptive_sentences,
            "requesting_sentences": parsed.requesting_sentences,
            "descriptive": parsed.descriptive,
            "requesting": parsed.requesting,
            "error": parsed.error,
        }
        for field, expected in parsed_fields.items():
            if _canonical(result.get(field)) != _canonical(expected):
                ledger.add("parser_projection", "stored parse projection differs from the literal parser", query_id=query_id, field=field)
    descriptive_count = len(descriptive_sentences)
    requesting_count = len(requesting_sentences)
    expected_descriptive = request.get("descriptive_sentence_count")
    expected_requesting = request.get("requesting_sentence_count")
    descriptive_match = (
        _is_integer(expected_descriptive)
        and descriptive_count == expected_descriptive
    )
    requesting_match = (
        _is_integer(expected_requesting)
        and requesting_count == expected_requesting
    )
    count_match = descriptive_match and requesting_match
    count_fields = {
        "observed_descriptive_sentence_count": descriptive_count,
        "observed_requesting_sentence_count": requesting_count,
        "descriptive_sentence_count_match": descriptive_match,
        "requesting_sentence_count_match": requesting_match,
        "sentence_counts_match": count_match,
    }
    for field, expected in count_fields.items():
        if result.get(field) != expected:
            ledger.add("count_projection", "stored count outcome differs from parsed blocks", query_id=query_id, field=field)
    truncated = str(result.get("finish_reason", "")).casefold() in {
        "length",
        "max_tokens",
        "max_completion_tokens",
    }
    if result.get("truncated") is not truncated or result.get("truncation_reason") != (result.get("finish_reason") if truncated else ""):
        ledger.add("truncation_projection", "stored truncation outcome differs from finish reason", query_id=query_id)
    expected_outcome = _expected_outcome(result, parse_status, count_match)
    if result.get("outcome") != expected_outcome or result.get("durable_outcome") is not True:
        ledger.add("outcome_projection", "stored terminal outcome differs from its operands", query_id=query_id, expected=expected_outcome, observed=result.get("outcome"))
    expected_resume_complete = expected_outcome != "transport_retry_exhausted"
    if result.get("resume_complete") is not expected_resume_complete:
        ledger.add(
            "resume_projection",
            "resume-complete projection differs from the terminal outcome",
            query_id=query_id,
            expected=expected_resume_complete,
            observed=result.get("resume_complete"),
        )
    left = str(result.get("response_reasoning", ""))
    right = str(result.get("response_reasoning_content", ""))
    reasoning_source = (
        "both_equal"
        if left and right and left == right
        else "both_distinct"
        if left and right
        else "reasoning"
        if left
        else "reasoning_content"
        if right
        else "neither"
    )
    raw_response = str(result.get("raw_response", ""))
    response_final = str(result.get("response_final", ""))
    reasoning_text = str(result.get("reasoning_text", ""))
    slim = {field: result.get(field) for field in SLIM_RESULT_FIELDS}
    slim.update(
        {
            "_reasoning_source": reasoning_source,
            "_nonempty_final": bool(response_final.strip()),
            "_nonempty_reasoning": bool(reasoning_text.strip()),
            "_raw_response_bytes": len(raw_response.encode("utf-8")),
            "_final_bytes": len(response_final.encode("utf-8")),
            "_reasoning_bytes": len(reasoning_text.encode("utf-8")),
            "_raw_response_sha256": _sha256_bytes(
                raw_response.encode("utf-8")
            ),
            "_attempt_history_sha256": _sha256_bytes(
                str(result.get("attempt_history_json", "")).encode("utf-8")
            ),
        }
    )
    return slim


def _normalized_outcome_row(row: Mapping[str, Any]) -> dict[str, str]:
    block_order_value = row.get("block_order")
    block_order = (
        ">".join(str(value) for value in block_order_value) or "unavailable"
        if isinstance(block_order_value, (list, tuple))
        else "unavailable"
    )
    count_pair = f"{row.get('expected_descriptive_sentence_count')}x{row.get('expected_requesting_sentence_count')}"
    return {
        "outcome": str(row.get("outcome")),
        "parse_status": str(row.get("parse_status")),
        "wrapper_status": str(row.get("wrapper_status")),
        "block_order": block_order,
        "count_match": str(bool(row.get("sentence_counts_match"))).lower(),
        "output_format": str(row.get("output_format")),
        "presentation": str(row.get("presentation_id")),
        "directive": str(row.get("directive_id")),
        "semantic_relation": str(row.get("semantic_relation")),
        "replica": str(row.get("replica")),
        "finish_reason": str(row.get("finish_reason")) or "unavailable",
        "http_status": str(row.get("http_status")),
        "requested_count_pair": count_pair,
    }


def _distribution(
    rows: Sequence[Mapping[str, str]], field: str
) -> dict[str, int]:
    return dict(sorted(Counter(row[field] for row in rows).items()))


def _crossing(
    rows: Sequence[Mapping[str, str]], dimensions: Sequence[str]
) -> list[dict[str, Any]]:
    counts = Counter(tuple(row[field] for field in dimensions) for row in rows)
    return [
        {
            "coordinate": dict(zip(dimensions, coordinate, strict=True)),
            "count": count,
        }
        for coordinate, count in sorted(counts.items())
    ]


def _numeric_summary(values: Iterable[int | float | None]) -> dict[str, Any]:
    materialized = sorted(
        float(value)
        for value in values
        if value is not None and _is_finite_number(value)
    )
    if not materialized:
        return {"count": 0}
    count = len(materialized)
    percentile = lambda fraction: materialized[min(count - 1, int((count - 1) * fraction))]
    return {
        "count": count,
        "sum": sum(materialized),
        "mean": sum(materialized) / count,
        "minimum": materialized[0],
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "maximum": materialized[-1],
    }


def _outcome_measurements(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    normalized = tuple(_normalized_outcome_row(row) for row in rows)
    dimensions = (
        "outcome", "parse_status", "wrapper_status", "block_order",
        "count_match", "finish_reason", "http_status", "output_format",
        "presentation", "directive", "semantic_relation", "replica",
        "requested_count_pair",
    )
    crossings = (
        ("output_format", "outcome"), ("output_format", "parse_status"),
        ("output_format", "wrapper_status"), ("output_format", "block_order"),
        ("output_format", "count_match"), ("presentation", "outcome"),
        ("semantic_relation", "outcome"), ("replica", "outcome"),
        ("requested_count_pair", "outcome"),
    )
    numeric = {
        field: _numeric_summary(row.get(field) for row in rows)
        for field in (
            "prompt_tokens", "completion_tokens", "total_tokens",
            "reasoning_tokens", "latency_seconds", "attempts",
        )
    }
    numeric.update(
        {
            name: _numeric_summary(row.get(source) for row in rows)
            for name, source in (
                ("raw_response_bytes", "_raw_response_bytes"),
                ("final_bytes", "_final_bytes"),
                ("reasoning_bytes", "_reasoning_bytes"),
            )
        }
    )
    return {
        "distributions": {
            field: _distribution(normalized, field) for field in dimensions
        },
        "crossings": {
            "_by_".join(fields): _crossing(normalized, fields)
            for fields in crossings
        },
        "reasoning_channel_distribution": dict(
            sorted(Counter(row["_reasoning_source"] for row in rows).items())
        ),
        "nonempty_final_count": sum(bool(row["_nonempty_final"]) for row in rows),
        "nonempty_reasoning_count": sum(bool(row["_nonempty_reasoning"]) for row in rows),
        "numeric": numeric,
    }


def _check_results(
    rows: Iterable[dict[str, Any]],
    requests: Mapping[str, dict[str, Any]],
    replicas: Sequence[Mapping[str, Any]],
    pool: Mapping[str, Any],
    labeler: Mapping[str, Any],
    ledger: ProblemLedger,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    orphans: Counter[str] = Counter()
    physical_count = 0
    for row in rows:
        physical_count += 1
        query_id = str(row.get("query_id", ""))
        request = requests.get(query_id)
        if request is None:
            orphans[query_id] += 1
            continue
        grouped.setdefault(query_id, []).append(
            _check_result(
                row, request, replicas, pool, labeler, ledger
            )
        )
    for orphan, event_count in sorted(orphans.items()):
        ledger.add(
            "result_orphan",
            "result history has no request",
            query_id=orphan,
            event_count=event_count,
        )
    effective_rows: list[dict[str, Any]] = []
    retry_history_rows: list[dict[str, Any]] = []
    missing_effective: list[str] = []
    multiple_effective: list[str] = []
    for query_id in requests:
        events = grouped.get(query_id, [])
        history = tuple(
            event for event in events if event.get("resume_complete") is False
        )
        effective = tuple(
            event for event in events if event.get("resume_complete") is True
        )
        retry_history_rows.extend(history)
        for event in history:
            if event.get("outcome") != "transport_retry_exhausted":
                ledger.add(
                    "retry_history_outcome",
                    "non-resume-complete event is not retry exhaustion",
                    query_id=query_id,
                    observed=event.get("outcome"),
                )
        if len(effective) == 1:
            effective_rows.append(effective[0])
        elif not effective:
            missing_effective.append(query_id)
        else:
            multiple_effective.append(query_id)
            ledger.add(
                "multiple_effective_results",
                "query has more than one resume-complete result",
                query_id=query_id,
                observed=len(effective),
            )
        seen_effective = False
        for event in sorted(
            events,
            key=lambda value: (
                _timestamp(value.get("completed_at"))
                or datetime.min.replace(tzinfo=timezone.utc),
                str(value.get("outcome", "")),
            ),
        ):
            if event.get("resume_complete") is True:
                seen_effective = True
            elif seen_effective:
                ledger.add(
                    "retry_history_order",
                    "retry-exhausted event occurs after a resume-complete result",
                    query_id=query_id,
                )
    grouped.clear()
    transport_outcomes = {
        "transport_retry_exhausted",
        "transport_terminal_error",
        "protocol_error",
    }
    effective_transport_failures = sum(
        str(row.get("outcome")) in transport_outcomes for row in effective_rows
    )
    route_digest = hashlib.sha256()
    provenance_digest = hashlib.sha256()
    policy_digest = hashlib.sha256()
    raw_digest = hashlib.sha256()
    history_digest = hashlib.sha256()
    for row in sorted(effective_rows, key=lambda value: str(value.get("query_id", ""))):
        route_digest.update(
            (
                "\0".join(
                    str(row.get(field, ""))
                    for field in (
                        "query_id", "replica", "endpoint", "model",
                        "deployment_configuration_sha256", "pool_receipt_id",
                    )
                )
                + "\n"
            ).encode("utf-8")
        )
        provenance_digest.update(
            f"{row.get('query_id')}\0{row.get('provenance_sha256')}\n".encode("utf-8")
        )
        policy_digest.update(
            f"{row.get('query_id')}\0{row.get('request_policy_sha256')}\n".encode("utf-8")
        )
        raw_digest.update(
            f"{row.get('query_id')}\0{row.get('_raw_response_sha256')}\n".encode("utf-8")
        )
    for row in sorted(
        retry_history_rows,
        key=lambda value: (
            str(value.get("query_id", "")),
            str(value.get("completed_at", "")),
            str(value.get("_raw_response_sha256", "")),
        ),
    ):
        history_digest.update(
            (
                f"{row.get('query_id')}\0{row.get('completed_at')}\0"
                f"{row.get('_attempt_history_sha256')}\n"
            ).encode("utf-8")
        )
    complete = (
        not missing_effective
        and not multiple_effective
        and len(effective_rows) == len(requests)
    )
    return {
        "physical_result_event_count": physical_count,
        "effective_result_count": len(effective_rows),
        "retry_history_event_count": len(retry_history_rows),
        "missing_effective_query_count": len(missing_effective),
        "missing_effective_query_ids": missing_effective[:MAX_RECORDED_PROBLEMS],
        "multiple_effective_query_count": len(multiple_effective),
        "multiple_effective_query_ids": multiple_effective[:MAX_RECORDED_PROBLEMS],
        "effective_transport_failure_count": effective_transport_failures,
        "sampling_status": "COMPLETE" if complete else "INCOMPLETE",
        "route_plan_sha256": route_digest.hexdigest(),
        "provenance_population_sha256": provenance_digest.hexdigest(),
        "policy_population_sha256": policy_digest.hexdigest(),
        "raw_response_population_sha256": raw_digest.hexdigest(),
        "retry_history_population_sha256": history_digest.hexdigest(),
        "effective_outcomes": _outcome_measurements(effective_rows),
        "retry_history_outcomes": _outcome_measurements(retry_history_rows),
    }


def _part_document(
    dataset: Dataset,
    observed_rows: int,
    expected_parts: int | None = None,
) -> dict[str, Any]:
    digest = hashlib.sha256()
    for part in dataset.parts:
        digest.update(
            f"{part.path}\0{part.sha256}\0{part.bytes}\0{part.rows}\n".encode(
                "utf-8"
            )
        )
    return {
        "part_count": len(dataset.parts),
        "expected_part_count": expected_parts,
        "row_count": observed_rows,
        "bytes": sum(max(part.bytes, 0) for part in dataset.parts),
        "inventory_sha256": digest.hexdigest(),
        "parts": [part._asdict() for part in dataset.parts],
    }


def _atomic_json(destination: Path, payload: Mapping[str, Any]) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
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


def _publish_receipt(
    destination: Path, payload: Mapping[str, Any]
) -> tuple[Mapping[str, Any], bool]:
    published = _atomic_json(destination, payload)
    if published:
        return payload, True
    try:
        existing = json.loads(destination.read_text())
        measured_at = existing["measured_at"]
    except Exception as error:  # noqa: BLE001 - collision is terminal
        raise RuntimeError(
            "no-clobber receipt collision: existing receipt is unreadable"
        ) from error
    if not isinstance(existing, Mapping) or not isinstance(measured_at, str):
        raise RuntimeError(
            "no-clobber receipt collision: existing receipt has no timestamp"
        )
    normalized = dict(payload)
    normalized["measured_at"] = measured_at
    intended = (json.dumps(normalized, indent=2) + "\n").encode("utf-8")
    if destination.read_bytes() != intended:
        raise RuntimeError(
            "no-clobber receipt collision: the destination bytes differ"
        )
    return existing, False


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    ledger = ProblemLedger()
    configuration_path = arguments.configuration.expanduser().resolve()
    campaign = _json(configuration_path, ledger, "campaign_configuration")
    artifact_root = _path(str(campaign.get("artifact_root", "")))
    manifest_path = artifact_root / "campaign-manifest.json"
    manifest = _json(manifest_path, ledger, "campaign_manifest")
    labeler_value = campaign.get("labeler")
    labeler = labeler_value if isinstance(labeler_value, Mapping) else {}
    sampling_value = campaign.get("sampling")
    sampling = sampling_value if isinstance(sampling_value, Mapping) else {}
    pool_path = _path(str(labeler.get("pool_receipt", "")))
    pool = _json(pool_path, ledger, "pool_receipt")
    replicas, pool_artifacts = _check_pool(pool, pool_path, ledger)
    per_span = _check_axes(campaign, ledger)
    request_cap_value = labeler.get("request_shard_rows")
    result_cap_value = labeler.get("result_part_rows")
    span_count_value = sampling.get("span_count")
    request_cap = (
        request_cap_value
        if _is_integer(request_cap_value) and request_cap_value > 0
        else 1
    )
    result_cap = (
        result_cap_value
        if _is_integer(result_cap_value) and result_cap_value > 0
        else 1
    )
    span_count = (
        span_count_value
        if _is_integer(span_count_value) and span_count_value >= 0
        else 0
    )
    for field, observed in (
        ("request_shard_rows", request_cap_value),
        ("result_part_rows", result_cap_value),
        ("span_count", span_count_value),
    ):
        if not _is_integer(observed) or observed < (0 if field == "span_count" else 1):
            ledger.add(
                "campaign_cardinality_authority",
                "campaign cardinality is not an admitted integer",
                field=field,
                observed=observed,
            )
    query_count = span_count * per_span
    configuration_sha = _artifact_sha256(
        configuration_path, ledger, "campaign_configuration_hash"
    )
    expected_manifest_keys = {
        "format",
        "configuration",
        "configuration_sha256",
        "builder_source_sha256",
        "schedule_identity_sha256",
        "schedule_part_inventory",
        "media_count",
        "span_count",
        "query_request_count",
        "part_inventories",
    }
    if set(manifest) != expected_manifest_keys:
        ledger.add(
            "manifest_shape",
            "campaign manifest has the wrong top-level field set",
            expected=sorted(expected_manifest_keys),
            observed=sorted(str(key) for key in manifest),
        )
    if manifest.get("format") != "minimax_h3_anime_query_campaign_v3":
        ledger.add("manifest_format", "campaign manifest has the wrong format", observed=manifest.get("format"))
    if manifest.get("configuration_sha256") != configuration_sha or Path(str(manifest.get("configuration", ""))).resolve() != configuration_path:
        ledger.add("campaign_manifest_provenance", "manifest does not bind the exact campaign configuration")
    for observed, expected, code in (
        (manifest.get("span_count"), span_count, "manifest_span_count"),
        (manifest.get("query_request_count"), query_count, "manifest_query_count"),
    ):
        if observed != expected:
            ledger.add(code, "manifest cardinality differs from configuration", observed=observed, expected=expected)
    schedule_identity = manifest.get("schedule_identity_sha256")
    if (
        not isinstance(schedule_identity, str)
        or len(schedule_identity) != 64
        or any(value not in "0123456789abcdef" for value in schedule_identity)
    ):
        ledger.add(
            "manifest_schedule_identity",
            "campaign manifest has an invalid schedule identity",
            observed=schedule_identity,
        )
    builder_source_sha = manifest.get("builder_source_sha256")
    if (
        not isinstance(builder_source_sha, str)
        or len(builder_source_sha) != 64
        or any(value not in "0123456789abcdef" for value in builder_source_sha)
    ):
        ledger.add(
            "manifest_builder_source",
            "campaign manifest has an invalid builder source digest",
            observed=builder_source_sha,
        )
    media_count = manifest.get("media_count")
    if not _is_integer(media_count) or int(media_count) < 1:
        ledger.add(
            "manifest_media_count",
            "campaign manifest media count is not a positive integer",
            observed=media_count,
        )
    inventories_value = manifest.get("part_inventories")
    inventories = (
        inventories_value
        if isinstance(inventories_value, Mapping)
        else {}
    )
    if set(inventories) != {"spans", "queries"}:
        ledger.add(
            "manifest_part_inventories",
            "campaign manifest part inventories have the wrong shape",
            observed=sorted(str(key) for key in inventories),
        )
    schedule_document = _manifest_schedule(
        artifact_root,
        manifest.get("schedule_part_inventory"),
        schedule_identity,
        span_count,
        ledger,
    )
    spans_data = _manifest_dataset(
        artifact_root,
        inventories.get("spans"),
        relative_directory=Path("spans"),
        expected_format="minimax_h3_reference_spans_v1",
        expected_phase="spans",
        expected_rows=span_count,
        row_cap=request_cap,
        ledger=ledger,
    )
    requests_data = _manifest_dataset(
        artifact_root,
        inventories.get("queries"),
        relative_directory=Path("requests/queries"),
        expected_format="minimax_h3_query_requests_v2",
        expected_phase="queries",
        expected_rows=query_count,
        row_cap=request_cap,
        ledger=ledger,
    )
    results_data = _dataset(
        artifact_root / "results/queries",
        expected_format="minimax_h3_query_results_v3",
        expected_phase="queries",
        row_cap=result_cap,
        ledger=ledger,
        expected_schema=RESULT_SCHEMA,
        allow_empty=True,
    )
    span_rows = tuple(_rows(spans_data, ledger))
    spans, anchor_inventory = _check_spans(
        span_rows, artifact_root, span_count, ledger
    )
    requests, request_measurements = _check_requests(
        _rows(requests_data, ledger), spans, campaign, per_span, ledger
    )
    result_measurements = _check_results(
        _rows(results_data, ledger), requests, replicas, pool, labeler, ledger
    )
    expected_span_parts = math.ceil(span_count / request_cap)
    expected_request_parts = math.ceil(query_count / request_cap)
    for observed, expected, dataset in (
        (len(spans_data.parts), expected_span_parts, "spans"),
        (len(requests_data.parts), expected_request_parts, "requests"),
    ):
        if observed != expected:
            ledger.add("request_part_count", "compiled part count differs from shard geometry", dataset=dataset, observed=observed, expected=expected)
    evaluator_path = Path(__file__).resolve()
    compiler_path = ROOT / "codec/minimax_h3_query_campaign.py"
    parser_path = ROOT / "codec/minimax_h3_query_results.py"
    runner_path = ROOT / "tools/run_minimax_h3_gemma_query_pool.py"
    builder_path = ROOT / "tools/build_minimax_h3_anime_query_pool.py"
    campaign_artifacts_path = ROOT / "codec/minimax_h3_campaign_artifacts.py"
    evaluator_sha = _sha256_file(evaluator_path)
    pool_sha = _artifact_sha256(pool_path, ledger, "pool_receipt_hash")
    runner_sha = _sha256_file(runner_path)
    current_builder_sha = _sha256_file(builder_path)
    if current_builder_sha != builder_source_sha:
        ledger.add(
            "campaign_builder_checkout",
            "current builder differs from the campaign producer",
            campaign_builder_sha256=builder_source_sha,
            current_builder_sha256=current_builder_sha,
        )
    source_programs = {
        "evaluator": {"path": str(evaluator_path), "sha256": evaluator_sha},
        "query_compiler": {
            "path": str(compiler_path),
            "sha256": _sha256_file(compiler_path),
        },
        "literal_parser": {
            "path": str(parser_path),
            "sha256": _sha256_file(parser_path),
        },
        "builder": {
            "path": str(builder_path),
            "sha256": builder_source_sha,
            "provenance": "campaign_manifest",
        },
        "current_builder": {
            "path": str(builder_path),
            "sha256": current_builder_sha,
            "matches_campaign_builder": current_builder_sha
            == builder_source_sha,
        },
        "runner": {"path": str(runner_path), "sha256": runner_sha},
        "campaign_artifacts": {
            "path": str(campaign_artifacts_path),
            "sha256": _sha256_file(campaign_artifacts_path),
        },
    }
    dataset_documents = {
        "spans": _part_document(spans_data, len(span_rows), expected_span_parts),
        "requests": _part_document(
            requests_data,
            request_measurements["physical_request_row_count"],
            expected_request_parts,
        ),
        "results": _part_document(
            results_data,
            result_measurements["physical_result_event_count"],
        ),
    }
    policy_sha = _sha256_bytes(
        _canonical(EXPECTED_POLICY_BASE).encode("utf-8")
    )
    evidence_state = {
        "identity_version": "minimax_h3_gemma_query_measurement_inputs/v1",
        "configuration": {
            "path": str(configuration_path),
            "sha256": configuration_sha,
        },
        "campaign_manifest": {
            "path": str(manifest_path),
            "sha256": _artifact_sha256(
                manifest_path, ledger, "campaign_manifest_hash"
            ),
            "builder_source_sha256": builder_source_sha,
            "schedule_part_inventory": schedule_document,
            "part_inventories": inventories,
        },
        "pool_receipt": {
            "path": str(pool_path),
            "sha256": pool_sha,
            "artifacts": pool_artifacts,
        },
        "artifact_root": str(artifact_root),
        "replica_route": {
            "abi": REPLICA_ROUTE_ABI,
            "salt": REPLICA_ROUTE_SALT,
        },
        "anchor_inventory": anchor_inventory,
        "datasets": dataset_documents,
        "source_programs": source_programs,
        "policy_base_sha256": policy_sha,
        "request_population_sha256": request_measurements[
            "request_population_sha256"
        ],
        "result_population_sha256": {
            name: result_measurements[name]
            for name in (
                "route_plan_sha256",
                "provenance_population_sha256",
                "policy_population_sha256",
                "raw_response_population_sha256",
                "retry_history_population_sha256",
            )
        },
    }
    evidence_state_sha = _sha256_bytes(
        _canonical(evidence_state).encode("utf-8")
    )
    measurement_id = "h3querymeasure-" + evidence_state_sha[:24]
    output = (
        arguments.output.expanduser().resolve()
        if arguments.output
        else artifact_root
        / "receipts/query-pool-measurements"
        / f"{measurement_id}.json"
    )
    integrity_status = "PASS" if ledger.total == 0 else "FAIL"
    sampling_status = result_measurements["sampling_status"]
    receipt = {
        "format": "minimax_h3_gemma_query_pool_measurement/v3",
        "measurement_id": measurement_id,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if integrity_status == "PASS" and sampling_status == "COMPLETE" else "FAIL",
        "integrity_status": integrity_status,
        "sampling_status": sampling_status,
        "integrity_problem_count": ledger.total,
        "integrity_problem_counts_by_code": dict(sorted(ledger.by_code.items())),
        "recorded_integrity_problem_count": len(ledger.problems),
        "omitted_integrity_problem_count": ledger.total - len(ledger.problems),
        "integrity_problems": ledger.problems,
        "campaign_configuration": str(configuration_path),
        "campaign_configuration_sha256": configuration_sha,
        "campaign_manifest": str(manifest_path),
        "pool_receipt": str(pool_path),
        "pool_receipt_id": pool.get("receipt_id"),
        "pool_receipt_sha256": pool_sha,
        "artifact_root": str(artifact_root),
        "source_programs": source_programs,
        "cardinalities": {
            "configured_spans": span_count,
            "queries_per_span": per_span,
            "expected_queries": query_count,
            "physical_result_events": result_measurements[
                "physical_result_event_count"
            ],
            "effective_results": result_measurements["effective_result_count"],
            "retry_history_events": result_measurements[
                "retry_history_event_count"
            ],
        },
        "datasets": dataset_documents,
        "policy": {
            "base": EXPECTED_POLICY_BASE,
            "base_sha256": policy_sha,
            "forbidden_keys": sorted(FORBIDDEN_POLICY_KEYS),
        },
        "request_measurements": request_measurements,
        "result_measurements": result_measurements,
        "evidence_state": evidence_state,
        "evidence_state_sha256": evidence_state_sha,
    }
    durable, published = _publish_receipt(output, receipt)
    print(
        json.dumps(
            {
                "receipt": str(output),
                "measurement_id": durable["measurement_id"],
                "status": durable["status"],
                "integrity_status": durable["integrity_status"],
                "sampling_status": durable["sampling_status"],
                "integrity_problem_count": durable["integrity_problem_count"],
                "published": published,
            },
            indent=2,
        )
    )
    raise SystemExit(0 if durable["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
