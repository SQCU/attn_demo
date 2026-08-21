"""Strict admission of one complete immutable H3 query campaign."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, NamedTuple

import pyarrow.parquet as pq


REPLICA_ROUTE_ABI = "blake2b-64be-null-separated-salt-modulo/v1"
REPLICA_ROUTE_SALT = "17911"


def replica_route_index(span_id: str, replica_count: int) -> int:
    """Route one span through the campaign's literal replica ABI."""

    operand = (REPLICA_ROUTE_SALT + "\0" + span_id).encode("utf-8")
    digest = hashlib.blake2b(operand, digest_size=8).digest()
    return int.from_bytes(digest, "big") % replica_count


class CampaignAdmission(NamedTuple):
    """Admitted source parts and identities consumed by campaign tools."""

    span_paths: tuple[Path, ...]
    request_paths: tuple[Path, ...]
    manifest_path: Path
    manifest_sha256: str
    configuration_sha256: str
    builder_source_sha256: str
    schedule_identity_sha256: str
    schedule_path: Path
    schedule_part_inventory: Mapping[str, Any]
    span_count: int
    query_request_count: int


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


def _inventory_paths(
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
                "campaign manifest part entry has the wrong shape: "
                f"{relative_directory} part {ordinal}"
            )
        expected_relative = relative_directory / f"part-{ordinal:06d}.parquet"
        relative = Path(str(entry["path"]))
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.as_posix() != expected_relative.as_posix()
        ):
            raise RuntimeError(
                "campaign manifest part path mismatch: expected "
                f"{expected_relative.as_posix()}, found {relative.as_posix()}"
            )
        path = artifact_root / relative
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(
                f"campaign manifest part is absent or not regular: {path}"
            )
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
        if set(decoded_manifest_metadata) != {
            "format",
            "phase",
            "logical_row_count",
            "logical_rows_sha256",
        }:
            raise RuntimeError(f"campaign manifest metadata shape mismatch: {path}")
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


def _schedule_path(
    artifact_root: Path,
    entry: object,
    schedule_identity_sha256: str,
    span_count: int,
) -> Path:
    if not isinstance(entry, Mapping) or set(entry) != {
        "path",
        "sha256",
        "bytes",
        "rows",
        "metadata",
        "logical_rows_sha256",
    }:
        raise RuntimeError("campaign schedule inventory has the wrong shape")
    expected_relative = (
        Path("analysis/span-schedules")
        / f"{schedule_identity_sha256}.parquet"
    )
    relative = Path(str(entry["path"]))
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or relative.as_posix() != expected_relative.as_posix()
    ):
        raise RuntimeError("campaign schedule inventory has the wrong path")
    path = artifact_root / relative
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"campaign schedule is absent or not regular: {path}")
    if path.stat().st_size != int(entry["bytes"]):
        raise RuntimeError(f"campaign schedule byte count mismatch: {path}")
    expected_sha256 = str(entry["sha256"])
    if len(expected_sha256) != 64 or _file_sha256(path) != expected_sha256:
        raise RuntimeError(f"campaign schedule file digest mismatch: {path}")
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != int(entry["rows"]):
        raise RuntimeError(f"campaign schedule row count mismatch: {path}")
    if int(entry["rows"]) != span_count:
        raise RuntimeError(f"campaign schedule population mismatch: {path}")
    manifest_metadata = entry["metadata"]
    if not isinstance(manifest_metadata, Mapping):
        raise RuntimeError("campaign schedule metadata is not a mapping")
    decoded_metadata = {
        str(key): str(value) for key, value in manifest_metadata.items()
    }
    if set(decoded_metadata) != {
        "format",
        "schedule_identity_sha256",
        "schedule_identity_json",
        "logical_row_count",
        "logical_rows_sha256",
    }:
        raise RuntimeError("campaign schedule metadata has the wrong shape")
    logical_rows_sha256 = str(entry["logical_rows_sha256"])
    identity_json = decoded_metadata["schedule_identity_json"]
    logical_digest = hashlib.sha256()
    for batch in parquet.iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            logical_digest.update(
                json.dumps(row, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                )
            )
            logical_digest.update(b"\n")
    if (
        _parquet_metadata(path) != decoded_metadata
        or decoded_metadata["format"]
        != "minimax_h3_balanced_span_schedule_v1"
        or decoded_metadata["schedule_identity_sha256"]
        != schedule_identity_sha256
        or hashlib.sha256(identity_json.encode("utf-8")).hexdigest()
        != schedule_identity_sha256
        or decoded_metadata["logical_row_count"] != str(span_count)
        or decoded_metadata["logical_rows_sha256"] != logical_rows_sha256
        or logical_digest.hexdigest() != logical_rows_sha256
    ):
        raise RuntimeError(f"campaign schedule metadata mismatch: {path}")
    return path


def admit_campaign_manifest(
    configuration_path: Path,
    campaign: Mapping[str, Any],
    artifact_root: Path,
) -> CampaignAdmission:
    """Admit the sole complete v3 manifest and its exact Parquet populations."""

    manifest_path = artifact_root / "campaign-manifest.json"
    manifest = json.loads(manifest_path.read_text())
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
    if not isinstance(manifest, Mapping) or set(manifest) != expected_manifest_keys:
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
    builder_source_sha256 = str(manifest["builder_source_sha256"])
    if (
        len(schedule_identity_sha256) != 64
        or any(value not in "0123456789abcdef" for value in schedule_identity_sha256)
    ):
        raise RuntimeError("campaign manifest has an invalid schedule identity")
    if (
        len(builder_source_sha256) != 64
        or any(value not in "0123456789abcdef" for value in builder_source_sha256)
    ):
        raise RuntimeError("campaign manifest has an invalid builder source digest")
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
    schedule_part_inventory = manifest["schedule_part_inventory"]
    schedule_path = _schedule_path(
        artifact_root,
        schedule_part_inventory,
        schedule_identity_sha256,
        span_count,
    )
    inventories = manifest["part_inventories"]
    if not isinstance(inventories, Mapping) or set(inventories) != {
        "spans",
        "queries",
    }:
        raise RuntimeError("campaign manifest part inventories have the wrong shape")
    row_cap = int(campaign["labeler"]["request_shard_rows"])
    span_paths = _inventory_paths(
        artifact_root,
        inventories["spans"],
        relative_directory=Path("spans"),
        expected_format="minimax_h3_reference_spans_v1",
        expected_phase="spans",
        expected_rows=span_count,
        row_cap=row_cap,
    )
    request_paths = _inventory_paths(
        artifact_root,
        inventories["queries"],
        relative_directory=Path("requests/queries"),
        expected_format="minimax_h3_query_requests_v2",
        expected_phase="queries",
        expected_rows=query_count,
        row_cap=row_cap,
    )
    return CampaignAdmission(
        span_paths,
        request_paths,
        manifest_path,
        _file_sha256(manifest_path),
        configuration_sha256,
        builder_source_sha256,
        schedule_identity_sha256,
        schedule_path,
        schedule_part_inventory,
        span_count,
        query_count,
    )


__all__ = [
    "CampaignAdmission",
    "REPLICA_ROUTE_ABI",
    "REPLICA_ROUTE_SALT",
    "admit_campaign_manifest",
    "replica_route_index",
]
