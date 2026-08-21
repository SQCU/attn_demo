#!/usr/bin/env python3
"""Build the finite-anchor, 10,000-span Minimax H3 anime query pool.

Each source file is decoded exactly once at low FPS for accelerator-resident
temporal-Gram statistics.  The resulting 10,000 spans are balanced across the
six configured pulls and their files.  Only three finite still anchors and
compact immutable Parquet rows survive the scan; source videos never enter the
label-serving tree.  Each retained span materializes forty one-pass requests,
each asking Gemma for descriptive and requesting sentence blocks together.
"""

from argparse import ArgumentParser
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, BinaryIO, Mapping, NamedTuple, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.minimax_h3_query_campaign import (
    BalancedSpanSchedule,
    CandidateWindowGrid,
    QueryAxes,
    ReferenceMeasure,
    TemporalWindowMetrics,
    compile_query_requests,
    construct_balanced_span_schedule,
    construct_candidate_window_grid,
    construct_query_axes,
    construct_reference_measure,
    temporal_window_metrics,
)


ANALYSIS_BATCH_FRAMES = 256
METRIC_BATCH_WINDOWS = 2048
REFERENCE_MEASURE_CACHE_FORMAT = "minimax_h3_reference_measure_v1"
ANCHOR_EXTRACTION_RECEIPT_FORMAT = "minimax_h3_anchor_extraction_v1"
ANALYSIS_ALGORITHM = "temporal_window_metrics_v1"
SPAN_SCHEDULE_CACHE_FORMAT = "minimax_h3_balanced_span_schedule_v1"
SOURCE_HASH_RECEIPT_FORMAT = "minimax_h3_source_hash_v1"

REFERENCE_MEASURE_COLUMNS = (
    "start_frame",
    "middle_frame",
    "end_frame",
    "score",
    "covariance_trace",
    "leading_mass",
    "effective_rank",
    "lag_correlation",
    "maximum_step_ratio",
)
REFERENCE_MEASURE_SCHEMA = pa.schema(
    (
        pa.field("start_frame", pa.int64(), nullable=False),
        pa.field("middle_frame", pa.int64(), nullable=False),
        pa.field("end_frame", pa.int64(), nullable=False),
        pa.field("score", pa.float32(), nullable=False),
        pa.field("covariance_trace", pa.float32(), nullable=False),
        pa.field("leading_mass", pa.float32(), nullable=False),
        pa.field("effective_rank", pa.float32(), nullable=False),
        pa.field("lag_correlation", pa.float32(), nullable=False),
        pa.field("maximum_step_ratio", pa.float32(), nullable=False),
    )
)
BALANCED_SPAN_SCHEDULE_SCHEMA = pa.schema(
    tuple(
        pa.field(name, pa.string(), nullable=False)
        for name in (
            "span_id",
            "collection_id",
            "media_id",
            "source_path",
            "relative_path",
        )
    )
    + tuple(
        pa.field(name, pa.float64(), nullable=False)
        for name in ("source_duration_seconds", "source_fps")
    )
    + tuple(
        pa.field(name, pa.int64(), nullable=False)
        for name in (
            "source_width",
            "source_height",
            "source_bytes",
            "candidate_index",
            "start_frame",
            "middle_frame",
            "end_frame",
        )
    )
    + tuple(
        pa.field(name, pa.float64(), nullable=False)
        for name in ("start_seconds", "middle_seconds", "end_seconds")
    )
    + tuple(
        pa.field(name, pa.int64(), nullable=False)
        for name in (
            "stratum_ordinal",
            "stratum_candidate_begin",
            "stratum_candidate_end",
            "eligible_count",
        )
    )
    + tuple(
        pa.field(name, pa.float64(), nullable=False)
        for name in (
            "conditional_inclusion_probability",
            "covariance_score",
            "covariance_trace",
            "leading_mass",
            "effective_rank",
            "lag_correlation",
            "maximum_step_ratio",
        )
    )
)


class MediaProbe(NamedTuple):
    collection_id: str
    media_id: str
    source_path: str
    relative_path: str
    duration_seconds: float
    source_fps: float
    width: int
    height: int
    bytes: int
    source_sha256: str


class AnchorTarget(NamedTuple):
    frame_index: int
    span_id: str
    position: str
    relative_path: str


class CachedReferenceMeasure(NamedTuple):
    measure: ReferenceMeasure
    analysis_identity_sha256: str
    logical_rows_sha256: str
    cache_path: str


def _configuration_path(value: str | Path, base: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _read_configuration(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _logical_rows_sha256(table: pa.Table) -> str:
    digest = hashlib.sha256()
    for row in table.to_pylist():
        digest.update(_canonical_json(row))
        digest.update(b"\n")
    return digest.hexdigest()


def _schema_metadata(table: pa.Table) -> dict[str, str]:
    return {
        key.decode("utf-8"): value.decode("utf-8")
        for key, value in (table.schema.metadata or {}).items()
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while content := stream.read(8 << 20):
            digest.update(content)
    return digest.hexdigest()


def _atomic_parquet(
    destination: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    metadata: Mapping[str, str],
    schema: pa.Schema | None = None,
) -> bool:
    table = pa.Table.from_pylist([dict(row) for row in rows], schema=schema)
    logical_digest = _logical_rows_sha256(table)
    expected_metadata = {
        **{str(key): str(value) for key, value in metadata.items()},
        "logical_row_count": str(table.num_rows),
        "logical_rows_sha256": logical_digest,
    }
    table = table.replace_schema_metadata(
        {
            str(key).encode("utf-8"): str(value).encode("utf-8")
            for key, value in expected_metadata.items()
        }
    )

    def verify_existing() -> None:
        existing = pq.read_table(destination)
        existing_metadata = _schema_metadata(existing)
        if existing.schema.remove_metadata() != table.schema.remove_metadata():
            raise RuntimeError(f"Parquet schema mismatch at {destination}")
        for key, expected in expected_metadata.items():
            if existing_metadata.get(key) != expected:
                raise RuntimeError(
                    f"Parquet metadata mismatch at {destination}: {key}"
                )
        if _logical_rows_sha256(existing) != logical_digest:
            raise RuntimeError(f"Parquet logical rows mismatch at {destination}")

    if destination.exists():
        verify_existing()
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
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
        verify_existing()
        return False
    temporary.unlink()
    directory = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return True


def _atomic_bytes(destination: Path, content: bytes) -> str:
    digest = hashlib.sha256(content).hexdigest()
    if destination.exists():
        existing_digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        if existing_digest != digest:
            raise RuntimeError(
                f"refusing to reuse different bytes at {destination}: "
                f"expected {digest}, found {existing_digest}"
            )
        return existing_digest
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
    except FileExistsError:
        existing_digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        if existing_digest != digest:
            temporary.unlink()
            raise RuntimeError(
                f"concurrent publication produced different bytes at "
                f"{destination}: expected {digest}, found {existing_digest}"
            )
    temporary.unlink()
    directory = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return digest


def _media_paths(
    source_root: Path, collections: Sequence[Mapping[str, Any]]
) -> tuple[tuple[str, tuple[Path, ...]], ...]:
    memberships: dict[Path, str] = {}
    pulls: list[tuple[str, tuple[Path, ...]]] = []
    for collection in collections:
        collection_id = str(collection["collection_id"])
        direct_root = source_root / str(collection["root"])
        patterns = tuple(
            re.compile(str(pattern))
            for pattern in collection["filename_fullmatch"]
        )
        direct = tuple(
            path
            for path in sorted(direct_root.iterdir())
            if path.is_file()
            and any(pattern.fullmatch(path.name) for pattern in patterns)
        )
        exact = tuple(
            source_root / str(relative) for relative in collection["exact_files"]
        )
        paths = tuple(sorted(set((*direct, *exact))))
        for path in paths:
            resolved = path.resolve()
            previous = memberships.setdefault(resolved, collection_id)
            if previous != collection_id:
                raise ValueError(
                    f"source file belongs to both {previous} and {collection_id}: {path}"
                )
        pulls.append((collection_id, paths))
    return tuple(pulls)


def _source_sha256(
    path: Path,
    collection_id: str,
    relative_path: str,
    artifact_root: Path,
) -> str:
    stat = path.stat()
    identity = {
        "format": SOURCE_HASH_RECEIPT_FORMAT,
        "collection_id": collection_id,
        "path": str(path),
        "relative_path": relative_path,
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
        "device": stat.st_dev,
        "inode": stat.st_ino,
    }
    identity_sha256 = hashlib.sha256(_canonical_json(identity)).hexdigest()
    receipt = (
        artifact_root
        / "analysis/source-hashes"
        / collection_id
        / f"{identity_sha256}.json"
    )
    if receipt.exists():
        payload = json.loads(receipt.read_text())
        if payload.get("identity") != identity:
            raise RuntimeError(f"source-hash identity mismatch: {receipt}")
        source_sha256 = str(payload.get("source_sha256", ""))
        if not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
            raise RuntimeError(f"invalid source hash receipt: {receipt}")
        return source_sha256
    source_sha256 = _file_sha256(path)
    _atomic_json(
        receipt,
        {
            "format": SOURCE_HASH_RECEIPT_FORMAT,
            "identity": identity,
            "source_sha256": source_sha256,
        },
    )
    return source_sha256


def _probe(
    collection_id: str,
    path: Path,
    source_root: Path,
    artifact_root: Path,
) -> MediaProbe:
    completed = subprocess.run(
        (
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "format=duration:stream=width,height,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ),
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    stream = payload["streams"][0]
    relative = str(path.relative_to(source_root))
    size = path.stat().st_size
    source_sha256 = _source_sha256(
        path, collection_id, relative, artifact_root
    )
    media_id = hashlib.sha256(
        f"{collection_id}\0{relative}\0{size}\0{source_sha256}".encode("utf-8")
    ).hexdigest()[:24]
    return MediaProbe(
        collection_id=collection_id,
        media_id=media_id,
        source_path=str(path),
        relative_path=relative,
        duration_seconds=float(payload["format"]["duration"]),
        source_fps=float(Fraction(str(stream["avg_frame_rate"]))),
        width=int(stream["width"]),
        height=int(stream["height"]),
        bytes=size,
        source_sha256=source_sha256,
    )


def _read_frame_batch(stream: BinaryIO, byte_count: int) -> bytes:
    return stream.read(byte_count)


def _analysis_filter_graph(sampling: Mapping[str, Any]) -> str:
    width = int(sampling["analysis_width"])
    height = int(sampling["analysis_height"])
    return (
        f"fps={float(sampling['analysis_fps'])},"
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    )


def _analysis_frames(
    media: MediaProbe,
    sampling: Mapping[str, Any],
    device: torch.device,
) -> torch.Tensor:
    width = int(sampling["analysis_width"])
    height = int(sampling["analysis_height"])
    frame_bytes = width * height * 3
    filter_graph = _analysis_filter_graph(sampling)
    process = subprocess.Popen(
        (
            "ffmpeg",
            "-v",
            "error",
            "-i",
            media.source_path,
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            filter_graph,
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if process.stdout is None:
        raise RuntimeError("ffmpeg did not open its RGB output pipe")
    chunks: list[torch.Tensor] = []
    requested = ANALYSIS_BATCH_FRAMES * frame_bytes
    while content := _read_frame_batch(process.stdout, requested):
        usable = len(content) - len(content) % frame_bytes
        if usable:
            host = torch.frombuffer(
                bytearray(content[:usable]), dtype=torch.uint8
            ).reshape(-1, height, width, 3)
            chunks.append(host.to(device=device, non_blocking=True))
        if usable != len(content):
            raise RuntimeError(
                f"partial RGB frame from ffmpeg for {media.source_path}"
            )
    stderr = process.stderr.read().decode("utf-8", errors="replace")
    returncode = process.wait()
    if returncode != 0:
        raise RuntimeError(
            f"ffmpeg RGB scan failed ({returncode}) for {media.source_path}: {stderr}"
        )
    return torch.cat(chunks, dim=0)


def _measure_media(
    media: MediaProbe,
    sampling: Mapping[str, Any],
    device: torch.device,
) -> ReferenceMeasure:
    frames = _analysis_frames(media, sampling, device)
    grid = construct_candidate_window_grid(
        frame_count=int(frames.shape[0]),
        analysis_fps=float(sampling["analysis_fps"]),
        window_seconds=float(sampling["window_seconds"]),
        stride_seconds=float(sampling["candidate_stride_seconds"]),
        device=device,
    )
    metrics = temporal_window_metrics(
        rgb_frames=frames,
        grid=grid,
        batch_size=METRIC_BATCH_WINDOWS,
    )
    return construct_reference_measure(
        collection_id=media.collection_id,
        media_id=media.media_id,
        source_path=media.source_path,
        relative_path=media.relative_path,
        duration_seconds=media.duration_seconds,
        source_fps=media.source_fps,
        source_width=media.width,
        source_height=media.height,
        source_bytes=media.bytes,
        grid=grid,
        metrics=metrics,
    )


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        dict(payload), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _analysis_identity(
    media: MediaProbe,
    sampling: Mapping[str, Any],
    ffmpeg_version: str,
) -> tuple[str, str]:
    source = Path(media.source_path)
    payload = {
        "format": REFERENCE_MEASURE_CACHE_FORMAT,
        "algorithm": ANALYSIS_ALGORITHM,
        "source": {
            **media._asdict(),
            "mtime_ns": source.stat().st_mtime_ns,
        },
        "sampling": {
            "analysis_fps": float(sampling["analysis_fps"]),
            "analysis_width": int(sampling["analysis_width"]),
            "analysis_height": int(sampling["analysis_height"]),
            "window_seconds": float(sampling["window_seconds"]),
            "candidate_stride_seconds": float(
                sampling["candidate_stride_seconds"]
            ),
        },
        "implementation": {
            "codec_source_sha256": hashlib.sha256(
                (ROOT / "codec/minimax_h3_query_campaign.py").read_bytes()
            ).hexdigest(),
            "ffmpeg_version": ffmpeg_version,
            "ffmpeg_version_sha256": hashlib.sha256(
                ffmpeg_version.encode("utf-8")
            ).hexdigest(),
            "decode_abi": {
                "input": "first-video-stream",
                "disabled_streams": ("audio", "subtitles", "data"),
                "filter_graph": _analysis_filter_graph(sampling),
                "pixel_format": "rgb24",
                "container": "rawvideo",
                "transport": "stdout-pipe",
            },
            "analysis_batch_frames": ANALYSIS_BATCH_FRAMES,
            "metric_batch_windows": METRIC_BATCH_WINDOWS,
            "torch_version": torch.__version__,
            "device": str(sampling["analysis_device"]),
        },
    }
    encoded = _canonical_json(payload)
    return hashlib.sha256(encoded).hexdigest(), encoded.decode("utf-8")


def _reference_measure_rows(
    measure: ReferenceMeasure,
) -> tuple[dict[str, Any], ...]:
    grid = measure.grid
    metrics = measure.metrics
    columns = {
        "start_frame": grid.start_frames.detach().to("cpu").tolist(),
        "middle_frame": grid.middle_frames.detach().to("cpu").tolist(),
        "end_frame": grid.end_frames.detach().to("cpu").tolist(),
        **{
            field: getattr(metrics, field).detach().to("cpu").tolist()
            for field in TemporalWindowMetrics._fields
        },
    }
    row_count = len(columns["start_frame"])
    return tuple(
        {name: columns[name][index] for name in REFERENCE_MEASURE_COLUMNS}
        for index in range(row_count)
    )


def _load_reference_measure(
    destination: Path,
    media: MediaProbe,
    identity_sha256: str,
    identity_json: str,
    device: torch.device,
) -> ReferenceMeasure:
    table = pq.read_table(destination)
    metadata = _schema_metadata(table)
    expected_metadata = {
        "format": REFERENCE_MEASURE_CACHE_FORMAT,
        "analysis_identity_sha256": identity_sha256,
        "analysis_identity_json": identity_json,
    }
    for key, expected in expected_metadata.items():
        if metadata.get(key) != expected:
            raise RuntimeError(
                f"analysis cache metadata mismatch for {destination}: {key}"
            )
    if tuple(table.column_names) != REFERENCE_MEASURE_COLUMNS:
        raise RuntimeError(
            f"analysis cache columns mismatch for {destination}: "
            f"{table.column_names}"
        )
    if table.num_rows == 0:
        raise RuntimeError(f"analysis cache has no candidates: {destination}")
    if table.schema.remove_metadata() != REFERENCE_MEASURE_SCHEMA:
        raise RuntimeError(f"analysis cache schema mismatch: {destination}")
    if metadata.get("logical_row_count") != str(table.num_rows):
        raise RuntimeError(f"analysis cache row-count mismatch: {destination}")
    if metadata.get("logical_rows_sha256") != _logical_rows_sha256(table):
        raise RuntimeError(f"analysis cache row digest mismatch: {destination}")
    identity = json.loads(identity_json)
    sampling = identity["sampling"]
    window_frame_count = (
        int(round(sampling["window_seconds"] * sampling["analysis_fps"]))
        + 1
    )
    stride_frame_count = int(
        round(
            sampling["candidate_stride_seconds"]
            * sampling["analysis_fps"]
        )
    )

    def tensor(name: str, dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor(
            table.column(name).to_pylist(), dtype=dtype, device=device
        )

    grid = CandidateWindowGrid(
        start_frames=tensor("start_frame", torch.int64),
        middle_frames=tensor("middle_frame", torch.int64),
        end_frames=tensor("end_frame", torch.int64),
        frame_offsets=torch.arange(
            window_frame_count, dtype=torch.int64, device=device
        ),
        analysis_fps=float(sampling["analysis_fps"]),
        window_frame_count=window_frame_count,
        stride_frame_count=stride_frame_count,
    )
    metrics = TemporalWindowMetrics(
        **{
            field: tensor(field, torch.float32)
            for field in TemporalWindowMetrics._fields
        }
    )
    return construct_reference_measure(
        collection_id=media.collection_id,
        media_id=media.media_id,
        source_path=media.source_path,
        relative_path=media.relative_path,
        duration_seconds=media.duration_seconds,
        source_fps=media.source_fps,
        source_width=media.width,
        source_height=media.height,
        source_bytes=media.bytes,
        grid=grid,
        metrics=metrics,
    )


def _measure_media_cached(
    media: MediaProbe,
    sampling: Mapping[str, Any],
    device: torch.device,
    artifact_root: Path,
    ffmpeg_version: str,
) -> CachedReferenceMeasure:
    identity_sha256, identity_json = _analysis_identity(
        media, sampling, ffmpeg_version
    )
    destination = (
        artifact_root
        / "analysis/reference-measures"
        / f"{media.media_id}-{identity_sha256[:24]}.parquet"
    )
    if destination.exists():
        measure = _load_reference_measure(
            destination,
            media,
            identity_sha256,
            identity_json,
            device,
        )
    else:
        measured = _measure_media(media, sampling, device)
        _atomic_parquet(
            destination,
            _reference_measure_rows(measured),
            metadata={
                "format": REFERENCE_MEASURE_CACHE_FORMAT,
                "analysis_identity_sha256": identity_sha256,
                "analysis_identity_json": identity_json,
            },
            schema=REFERENCE_MEASURE_SCHEMA,
        )
        measure = _load_reference_measure(
            destination,
            media,
            identity_sha256,
            identity_json,
            device,
        )
    metadata = _schema_metadata(pq.read_table(destination))
    return CachedReferenceMeasure(
        measure=measure,
        analysis_identity_sha256=identity_sha256,
        logical_rows_sha256=metadata["logical_rows_sha256"],
        cache_path=str(destination),
    )


def _row(value: object) -> dict[str, Any]:
    if hasattr(value, "_asdict"):
        return dict(value._asdict())
    return dict(value)  # type: ignore[arg-type]


def _span_schedule_identity(
    cached_measures: Sequence[CachedReferenceMeasure],
    sampling: Mapping[str, Any],
    configuration_sha256: str,
) -> tuple[str, str]:
    payload = {
        "format": SPAN_SCHEDULE_CACHE_FORMAT,
        "algorithm": "construct_balanced_span_schedule_v1",
        "campaign_code_sha256": hashlib.sha256(
            (ROOT / "codec/minimax_h3_query_campaign.py").read_bytes()
        ).hexdigest(),
        "configuration_sha256": configuration_sha256,
        "sampling": {
            "span_count": int(sampling["span_count"]),
            "eligible_quantile": float(sampling["eligible_quantile"]),
            "seed": int(sampling["seed"]),
        },
        "ordered_measure_parts": tuple(
            {
                "media_id": cached.measure.media_id,
                "analysis_identity_sha256": cached.analysis_identity_sha256,
                "logical_rows_sha256": cached.logical_rows_sha256,
            }
            for cached in cached_measures
        ),
    }
    encoded = _canonical_json(payload)
    return hashlib.sha256(encoded).hexdigest(), encoded.decode("utf-8")


def _load_span_schedule(
    destination: Path,
    identity_sha256: str,
    identity_json: str,
    span_count: int,
) -> tuple[dict[str, Any], ...]:
    table = pq.read_table(destination)
    metadata = _schema_metadata(table)
    expected_metadata = {
        "format": SPAN_SCHEDULE_CACHE_FORMAT,
        "schedule_identity_sha256": identity_sha256,
        "schedule_identity_json": identity_json,
        "logical_row_count": str(span_count),
    }
    if table.schema.remove_metadata() != BALANCED_SPAN_SCHEDULE_SCHEMA:
        raise RuntimeError(f"span schedule schema mismatch: {destination}")
    for key, expected in expected_metadata.items():
        if metadata.get(key) != expected:
            raise RuntimeError(
                f"span schedule metadata mismatch for {destination}: {key}"
            )
    if table.num_rows != span_count:
        raise RuntimeError(f"span schedule row-count mismatch: {destination}")
    if metadata.get("logical_rows_sha256") != _logical_rows_sha256(table):
        raise RuntimeError(f"span schedule row digest mismatch: {destination}")
    return tuple(dict(row) for row in table.to_pylist())


def _span_schedule_cached(
    cached_measures: Sequence[CachedReferenceMeasure],
    sampling: Mapping[str, Any],
    configuration_sha256: str,
    artifact_root: Path,
) -> tuple[tuple[dict[str, Any], ...], str, Path]:
    identity_sha256, identity_json = _span_schedule_identity(
        cached_measures, sampling, configuration_sha256
    )
    destination = (
        artifact_root
        / "analysis/span-schedules"
        / f"{identity_sha256}.parquet"
    )
    if not destination.exists():
        schedules = construct_balanced_span_schedule(
            measures=tuple(cached.measure for cached in cached_measures),
            target_span_count=int(sampling["span_count"]),
            eligible_quantile=float(sampling["eligible_quantile"]),
            seed=int(sampling["seed"]),
        )
        _atomic_parquet(
            destination,
            tuple(_row(schedule) for schedule in schedules),
            metadata={
                "format": SPAN_SCHEDULE_CACHE_FORMAT,
                "schedule_identity_sha256": identity_sha256,
                "schedule_identity_json": identity_json,
            },
            schema=BALANCED_SPAN_SCHEDULE_SCHEMA,
        )
    return (
        _load_span_schedule(
            destination,
            identity_sha256,
            identity_json,
            int(sampling["span_count"]),
        ),
        identity_sha256,
        destination,
    )


def _anchor_targets(
    spans: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[AnchorTarget, ...]]:
    targets: dict[str, list[AnchorTarget]] = {}
    for span in spans:
        media_targets = targets.setdefault(str(span["source_path"]), [])
        for position in ("start", "middle", "end"):
            relative = str(
                Path("anchors")
                / str(span["collection_id"])
                / str(span["media_id"])
                / f"{span['span_id']}-{position}.jpg"
            )
            media_targets.append(
                AnchorTarget(
                    frame_index=int(span[f"{position}_frame"]),
                    span_id=str(span["span_id"]),
                    position=position,
                    relative_path=relative,
                )
            )
    return {
        media: tuple(
            sorted(
                values,
                key=lambda value: (
                    value.frame_index,
                    value.span_id,
                    value.position,
                    value.relative_path,
                ),
            )
        )
        for media, values in targets.items()
    }


def _ffmpeg_version() -> str:
    completed = subprocess.run(
        ("ffmpeg", "-version"), check=True, capture_output=True, text=True
    )
    return completed.stdout.strip()


def _bounded_chunks(
    values: Sequence[int], size: int
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(values[begin : begin + size])
        for begin in range(0, len(values), size)
    )


def _balanced_selection(frame_indices: Sequence[int]) -> str:
    level = tuple(f"eq(n\\,{frame_index})" for frame_index in frame_indices)
    while len(level) > 1:
        next_level = []
        for begin in range(0, len(level), 2):
            pair = level[begin : begin + 2]
            next_level.append(
                pair[0] if len(pair) == 1 else f"({pair[0]})+({pair[1]})"
            )
        level = tuple(next_level)
    return level[0]


def _anchor_extraction_identity(
    source_path: str,
    source_sha256: str,
    targets: Sequence[AnchorTarget],
    sampling: Mapping[str, Any],
    extraction: Mapping[str, Any],
    ffmpeg_version: str,
) -> tuple[str, dict[str, Any]]:
    source = Path(source_path)
    source_stat = source.stat()
    target_rows = tuple(
        {
            "frame_index": target.frame_index,
            "span_id": target.span_id,
            "position": target.position,
            "relative_path": target.relative_path,
        }
        for target in targets
    )
    payload = {
        "format": ANCHOR_EXTRACTION_RECEIPT_FORMAT,
        "source": {
            "path": str(source),
            "bytes": source_stat.st_size,
            "mtime_ns": source_stat.st_mtime_ns,
            "sha256": source_sha256,
        },
        "analysis_fps": float(sampling["analysis_fps"]),
        "extraction": {
            "anchor_width": int(extraction["anchor_width"]),
            "jpeg_qscale": int(extraction["jpeg_qscale"]),
            "select_chunk_frames": int(
                extraction["select_chunk_frames"]
            ),
            "max_select_chunks_per_decode": int(
                extraction["max_select_chunks_per_decode"]
            ),
        },
        "filter_semantics": "fps,setpts=N,split,bounded-select,scale,image2-frame_pts",
        "ffmpeg_version": ffmpeg_version,
        "ffmpeg_version_sha256": hashlib.sha256(
            ffmpeg_version.encode("utf-8")
        ).hexdigest(),
        "targets": target_rows,
    }
    return hashlib.sha256(_canonical_json(payload)).hexdigest(), payload


def _anchor_receipt_path(
    artifact_root: Path,
    targets: Sequence[AnchorTarget],
    identity_sha256: str,
) -> Path:
    relative = Path(targets[0].relative_path)
    return (
        artifact_root
        / "receipts/anchor-extraction"
        / relative.parts[1]
        / relative.parts[2]
        / f"{identity_sha256}.json"
    )


def _load_anchor_receipt(
    destination: Path,
    artifact_root: Path,
    targets: Sequence[AnchorTarget],
    identity_sha256: str,
) -> dict[tuple[str, str], tuple[str, str]] | None:
    if not destination.exists():
        return None
    payload = json.loads(destination.read_text())
    if payload.get("format") != ANCHOR_EXTRACTION_RECEIPT_FORMAT:
        raise RuntimeError(f"anchor receipt format mismatch: {destination}")
    if payload.get("identity_sha256") != identity_sha256:
        raise RuntimeError(f"anchor receipt identity mismatch: {destination}")
    anchor_rows = payload.get("anchors")
    if not isinstance(anchor_rows, list) or len(anchor_rows) != len(targets):
        raise RuntimeError(f"anchor receipt cardinality mismatch: {destination}")
    by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in anchor_rows:
        key = (str(row["span_id"]), str(row["position"]))
        if key in by_key:
            raise RuntimeError(f"duplicate anchor receipt key {key}: {destination}")
        by_key[key] = row
    published: dict[tuple[str, str], tuple[str, str]] = {}
    for target in targets:
        key = (target.span_id, target.position)
        row = by_key.get(key)
        if row is None:
            raise RuntimeError(f"missing anchor receipt key {key}: {destination}")
        if (
            int(row["frame_index"]) != target.frame_index
            or str(row["relative_path"]) != target.relative_path
        ):
            raise RuntimeError(f"anchor receipt target mismatch {key}: {destination}")
        anchor_path = artifact_root / target.relative_path
        if not anchor_path.is_file():
            raise RuntimeError(f"anchor receipt names absent file: {anchor_path}")
        digest = hashlib.sha256(anchor_path.read_bytes()).hexdigest()
        if digest != str(row["sha256"]):
            raise RuntimeError(f"anchor receipt hash mismatch: {anchor_path}")
        published[key] = (target.relative_path, digest)
    if set(by_key) != set(published):
        raise RuntimeError(f"anchor receipt has unexpected keys: {destination}")
    return published


def _extract_anchor_program(
    source_path: str,
    chunks: Sequence[tuple[int, ...]],
    first_chunk_ordinal: int,
    work_root: Path,
    sampling: Mapping[str, Any],
    extraction: Mapping[str, Any],
) -> dict[int, Path]:
    input_labels = tuple(
        f"anchor_input_{ordinal}"
        for ordinal in range(first_chunk_ordinal, first_chunk_ordinal + len(chunks))
    )
    output_labels = tuple(
        f"anchor_output_{ordinal}"
        for ordinal in range(first_chunk_ordinal, first_chunk_ordinal + len(chunks))
    )
    if len(chunks) == 1:
        graph_parts = [
            f"[0:v:0]fps={float(sampling['analysis_fps'])},setpts=N"
            f"[{input_labels[0]}]"
        ]
    else:
        split_outputs = "".join(f"[{label}]" for label in input_labels)
        graph_parts = [
            f"[0:v:0]fps={float(sampling['analysis_fps'])},setpts=N,"
            f"split={len(chunks)}{split_outputs}"
        ]
    for chunk, input_label, output_label in zip(
        chunks, input_labels, output_labels
    ):
        graph_parts.append(
            f"[{input_label}]select={_balanced_selection(chunk)},"
            f"scale={int(extraction['anchor_width'])}:-2:flags=lanczos"
            f"[{output_label}]"
        )
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        source_path,
        "-filter_complex",
        ";".join(graph_parts),
    ]
    patterns: list[tuple[tuple[int, ...], str, Path]] = []
    for chunk, output_label in zip(chunks, output_labels):
        chunk_ordinal = first_chunk_ordinal + len(patterns)
        prefix = f"chunk-{chunk_ordinal:06d}-"
        pattern = work_root / f"{prefix}%020d.jpg"
        command.extend(
            (
                "-map",
                f"[{output_label}]",
                "-q:v",
                str(int(extraction["jpeg_qscale"])),
                "-fps_mode",
                "passthrough",
                "-f",
                "image2",
                "-vcodec",
                "mjpeg",
                "-frame_pts",
                "1",
                str(pattern),
            )
        )
        patterns.append((chunk, prefix, pattern))
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"ffmpeg bounded anchor extraction failed "
            f"({completed.returncode}) for {source_path}: {completed.stderr}"
        )
    emitted: dict[int, Path] = {}
    for chunk, prefix, pattern in patterns:
        chunk_paths: dict[int, Path] = {}
        for path in sorted(work_root.glob(f"{prefix}*.jpg")):
            frame_text = path.stem[len(prefix) :]
            try:
                frame_index = int(frame_text)
            except ValueError as error:
                raise RuntimeError(
                    f"ffmpeg emitted an unaddressable anchor {path}"
                ) from error
            if frame_index in chunk_paths:
                raise RuntimeError(
                    f"ffmpeg emitted frame {frame_index} twice for {source_path}"
                )
            chunk_paths[frame_index] = path
        if set(chunk_paths) != set(chunk):
            missing = sorted(set(chunk) - set(chunk_paths))
            unexpected = sorted(set(chunk_paths) - set(chunk))
            raise RuntimeError(
                f"ffmpeg anchor address mismatch for {source_path} and "
                f"{pattern}: missing={missing}, unexpected={unexpected}"
            )
        overlap = set(emitted).intersection(chunk_paths)
        if overlap:
            raise RuntimeError(
                f"ffmpeg emitted frames in multiple chunks for {source_path}: "
                f"{sorted(overlap)}"
            )
        emitted.update(chunk_paths)
    return emitted


def _extract_media_anchors(
    source_path: str,
    source_sha256: str,
    targets: Sequence[AnchorTarget],
    artifact_root: Path,
    sampling: Mapping[str, Any],
    extraction: Mapping[str, Any],
    ffmpeg_version: str,
) -> dict[tuple[str, str], tuple[str, str]]:
    identity_sha256, identity = _anchor_extraction_identity(
        source_path,
        source_sha256,
        targets,
        sampling,
        extraction,
        ffmpeg_version,
    )
    receipt_path = _anchor_receipt_path(
        artifact_root, targets, identity_sha256
    )
    resumed = _load_anchor_receipt(
        receipt_path, artifact_root, targets, identity_sha256
    )
    if resumed is not None:
        return resumed
    by_frame: dict[int, list[AnchorTarget]] = {}
    for target in targets:
        by_frame.setdefault(target.frame_index, []).append(target)
    selected_frames = tuple(sorted(by_frame))
    select_chunk_frames = int(extraction["select_chunk_frames"])
    max_chunks_per_decode = int(extraction["max_select_chunks_per_decode"])
    if select_chunk_frames < 1 or max_chunks_per_decode < 1:
        raise ValueError(
            "select_chunk_frames and max_select_chunks_per_decode must be positive"
        )
    chunks = _bounded_chunks(selected_frames, select_chunk_frames)
    programs = tuple(
        chunks[begin : begin + max_chunks_per_decode]
        for begin in range(0, len(chunks), max_chunks_per_decode)
    )
    frame_paths: dict[int, Path] = {}
    with tempfile.TemporaryDirectory(prefix="h3-anchor-extraction-") as temporary:
        work_root = Path(temporary)
        first_chunk_ordinal = 0
        for program in programs:
            emitted = _extract_anchor_program(
                source_path,
                program,
                first_chunk_ordinal,
                work_root,
                sampling,
                extraction,
            )
            overlap = set(frame_paths).intersection(emitted)
            if overlap:
                raise RuntimeError(
                    f"anchor programs emitted duplicate frames for {source_path}: "
                    f"{sorted(overlap)}"
                )
            frame_paths.update(emitted)
            first_chunk_ordinal += len(program)
        if set(frame_paths) != set(selected_frames):
            raise RuntimeError(
                f"anchor program union mismatch for {source_path}: "
                f"expected {len(selected_frames)}, found {len(frame_paths)}"
            )
        published: dict[tuple[str, str], tuple[str, str]] = {}
        anchor_rows: list[dict[str, Any]] = []
        for target in targets:
            digest = _atomic_bytes(
                artifact_root / target.relative_path,
                frame_paths[target.frame_index].read_bytes(),
            )
            key = (target.span_id, target.position)
            if key in published:
                raise RuntimeError(f"duplicate anchor target key: {key}")
            published[key] = (target.relative_path, digest)
            anchor_rows.append(
                {
                    "frame_index": target.frame_index,
                    "span_id": target.span_id,
                    "position": target.position,
                    "relative_path": target.relative_path,
                    "sha256": digest,
                }
            )
    if len(published) != len(targets):
        raise RuntimeError(
            f"anchor publication mismatch for {source_path}: "
            f"expected {len(targets)}, found {len(published)}"
        )
    _atomic_json(
        receipt_path,
        {
            "format": ANCHOR_EXTRACTION_RECEIPT_FORMAT,
            "identity_sha256": identity_sha256,
            "identity": identity,
            "anchors": anchor_rows,
        },
    )
    return published


def _attach_anchors(
    spans: Sequence[Mapping[str, Any]],
    artifact_root: Path,
    sampling: Mapping[str, Any],
    extraction: Mapping[str, Any],
    ffmpeg_version: str,
    source_sha256_by_path: Mapping[str, str],
) -> tuple[dict[str, Any], ...]:
    published: dict[tuple[str, str], tuple[str, str]] = {}
    for source_path, targets in _anchor_targets(spans).items():
        published.update(
            _extract_media_anchors(
                source_path,
                source_sha256_by_path[source_path],
                targets,
                artifact_root,
                sampling,
                extraction,
                ffmpeg_version,
            )
        )
    rows: list[dict[str, Any]] = []
    for span in spans:
        positions = tuple(
            published[(str(span["span_id"]), position)]
            for position in ("start", "middle", "end")
        )
        rows.append(
            {
                **dict(span),
                "anchor_paths": tuple(value[0] for value in positions),
                "anchor_sha256": tuple(value[1] for value in positions),
            }
        )
    return tuple(rows)


def _write_shards(
    rows: Sequence[Mapping[str, Any]],
    directory: Path,
    shard_rows: int,
    artifact_root: Path,
    *,
    format_name: str,
    phase: str,
) -> tuple[dict[str, Any], ...]:
    destinations: list[Path] = []
    for ordinal, start in enumerate(range(0, len(rows), shard_rows)):
        destination = directory / f"part-{ordinal:06d}.parquet"
        _atomic_parquet(
            destination,
            rows[start : start + shard_rows],
            metadata={"format": format_name, "phase": phase},
        )
        destinations.append(destination)
    _reject_unexpected_parts(directory, destinations)
    return tuple(
        _parquet_part_inventory(destination, artifact_root)
        for destination in destinations
    )


def _parquet_part_inventory(
    destination: Path,
    artifact_root: Path,
) -> dict[str, Any]:
    table = pq.read_table(destination)
    metadata = _schema_metadata(table)
    logical_rows_sha256 = _logical_rows_sha256(table)
    if metadata.get("logical_row_count") != str(table.num_rows):
        raise RuntimeError(f"Parquet inventory row-count mismatch: {destination}")
    if metadata.get("logical_rows_sha256") != logical_rows_sha256:
        raise RuntimeError(f"Parquet inventory row digest mismatch: {destination}")
    return {
        "path": destination.relative_to(artifact_root).as_posix(),
        "sha256": _file_sha256(destination),
        "bytes": destination.stat().st_size,
        "rows": table.num_rows,
        "metadata": metadata,
        "logical_rows_sha256": logical_rows_sha256,
    }


def _reject_unexpected_parts(
    directory: Path,
    expected: Sequence[Path],
) -> None:
    expected_names = {path.name for path in expected}
    actual_names = {
        path.name for path in directory.glob("part-*.parquet") if path.is_file()
    }
    if actual_names != expected_names:
        raise RuntimeError(
            f"Parquet part inventory mismatch in {directory}: "
            f"missing={sorted(expected_names - actual_names)}, "
            f"unexpected={sorted(actual_names - expected_names)}"
        )


def _write_query_shards(
    spans: Sequence[Mapping[str, Any]],
    query_axes: QueryAxes,
    campaign_seed: int,
    directory: Path,
    shard_rows: int,
    artifact_root: Path,
) -> tuple[int, tuple[dict[str, Any], ...]]:
    buffered: list[dict[str, Any]] = []
    shard_ordinal = 0
    query_count = 0
    destinations: list[Path] = []
    for span in spans:
        span_requests = compile_query_requests(
            spans=(span,),
            query_axes=query_axes,
            campaign_seed=campaign_seed,
        )
        query_count += len(span_requests)
        buffered.extend(_row(request) for request in span_requests)
        while len(buffered) >= shard_rows:
            destination = directory / f"part-{shard_ordinal:06d}.parquet"
            _atomic_parquet(
                destination,
                buffered[:shard_rows],
                metadata={
                    "format": "minimax_h3_query_requests_v2",
                    "phase": "queries",
                },
            )
            destinations.append(destination)
            del buffered[:shard_rows]
            shard_ordinal += 1
    if buffered:
        destination = directory / f"part-{shard_ordinal:06d}.parquet"
        _atomic_parquet(
            destination,
            buffered,
            metadata={
                "format": "minimax_h3_query_requests_v2",
                "phase": "queries",
            },
        )
        destinations.append(destination)
    _reject_unexpected_parts(directory, destinations)
    return (
        query_count,
        tuple(
            _parquet_part_inventory(destination, artifact_root)
            for destination in destinations
        ),
    )


def _atomic_json(destination: Path, payload: Mapping[str, Any]) -> None:
    encoded = (json.dumps(dict(payload), indent=2) + "\n").encode("utf-8")
    _atomic_bytes(destination, encoded)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    arguments = parser.parse_args()
    campaign_path = arguments.configuration.resolve()
    campaign = _read_configuration(campaign_path)
    builder_source_sha256 = _file_sha256(Path(__file__).resolve())
    source_root = _configuration_path(str(campaign["source_root"]))
    artifact_root = _configuration_path(str(campaign["artifact_root"]))
    sampling = campaign["sampling"]
    device = torch.device(str(sampling["analysis_device"]))
    configuration_sha256 = hashlib.sha256(campaign_path.read_bytes()).hexdigest()
    ffmpeg_version = _ffmpeg_version()

    probes = tuple(
        _probe(collection_id, path, source_root, artifact_root)
        for collection_id, paths in _media_paths(
            source_root, campaign["collections"]
        )
        for path in paths
    )
    cached_measures = tuple(
        _measure_media_cached(
            probe, sampling, device, artifact_root, ffmpeg_version
        )
        for probe in probes
    )
    schedules, schedule_identity_sha256, schedule_path = _span_schedule_cached(
        cached_measures,
        sampling,
        configuration_sha256,
        artifact_root,
    )
    schedule_part_inventory = _parquet_part_inventory(
        schedule_path, artifact_root
    )
    spans = _attach_anchors(
        schedules,
        artifact_root,
        sampling,
        campaign["extraction"],
        ffmpeg_version,
        {probe.source_path: probe.source_sha256 for probe in probes},
    )
    shard_rows = int(campaign["labeler"]["request_shard_rows"])
    span_part_inventory = _write_shards(
        spans,
        artifact_root / "spans",
        shard_rows,
        artifact_root,
        format_name="minimax_h3_reference_spans_v1",
        phase="spans",
    )
    axes = construct_query_axes(campaign["query_design"])
    query_request_count, query_part_inventory = _write_query_shards(
        spans=spans,
        query_axes=axes,
        campaign_seed=int(sampling["seed"]),
        directory=artifact_root / "requests/queries",
        shard_rows=shard_rows,
        artifact_root=artifact_root,
    )
    _atomic_json(
        artifact_root / "campaign-manifest.json",
        {
            "format": "minimax_h3_anime_query_campaign_v3",
            "configuration": str(campaign_path),
            "configuration_sha256": configuration_sha256,
            "builder_source_sha256": builder_source_sha256,
            "schedule_identity_sha256": schedule_identity_sha256,
            "schedule_part_inventory": schedule_part_inventory,
            "media_count": len(probes),
            "span_count": len(spans),
            "query_request_count": query_request_count,
            "part_inventories": {
                "spans": span_part_inventory,
                "queries": query_part_inventory,
            },
        },
    )


if __name__ == "__main__":
    main()
