#!/usr/bin/env python3
"""Build the finite-anchor, 10,000-span Minimax H3 anime query pool.

Each source file is decoded exactly once at low FPS for accelerator-resident
temporal-Gram statistics.  The resulting 10,000 spans are balanced across the
six configured pulls and their files.  Only three finite still anchors and
compact immutable Parquet rows survive the scan; source videos never enter the
label-serving tree.
"""

from argparse import ArgumentParser
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, BinaryIO, Iterable, Mapping, NamedTuple, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.minimax_h3_query_campaign import (
    compile_observation_requests,
    construct_balanced_span_schedule,
    construct_candidate_window_grid,
    construct_query_axes,
    construct_reference_measure,
    temporal_window_metrics,
)


ANALYSIS_BATCH_FRAMES = 256
METRIC_BATCH_WINDOWS = 2048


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


class AnchorTarget(NamedTuple):
    frame_index: int
    span_id: str
    position: str
    relative_path: str


def _configuration_path(value: str | Path, base: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _read_configuration(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _atomic_parquet(
    destination: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    metadata: Mapping[str, str],
) -> bool:
    if destination.exists():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist([dict(row) for row in rows])
    table = table.replace_schema_metadata(
        {
            str(key).encode("utf-8"): str(value).encode("utf-8")
            for key, value in metadata.items()
        }
    )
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


def _atomic_bytes(destination: Path, content: bytes) -> str:
    digest = hashlib.sha256(content).hexdigest()
    if destination.exists():
        return hashlib.sha256(destination.read_bytes()).hexdigest()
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
        pass
    temporary.unlink()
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


def _probe(collection_id: str, path: Path, source_root: Path) -> MediaProbe:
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
    media_id = hashlib.sha256(
        f"{collection_id}\0{relative}\0{size}".encode("utf-8")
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
    )


def _read_frame_batch(stream: BinaryIO, byte_count: int) -> bytes:
    return stream.read(byte_count)


def _analysis_frames(
    media: MediaProbe,
    sampling: Mapping[str, Any],
    device: torch.device,
) -> torch.Tensor:
    width = int(sampling["analysis_width"])
    height = int(sampling["analysis_height"])
    frame_bytes = width * height * 3
    filter_graph = (
        f"fps={float(sampling['analysis_fps'])},"
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    )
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
) -> object:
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


def _row(value: object) -> dict[str, Any]:
    if hasattr(value, "_asdict"):
        return dict(value._asdict())
    return dict(value)  # type: ignore[arg-type]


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
        media: tuple(sorted(values, key=lambda value: value.frame_index))
        for media, values in targets.items()
    }


def _jpeg_frames(stream: BinaryIO) -> Iterable[bytes]:
    buffered = bytearray()
    while chunk := stream.read(1 << 20):
        buffered.extend(chunk)
        while True:
            start = buffered.find(b"\xff\xd8")
            end = buffered.find(b"\xff\xd9", start + 2) if start >= 0 else -1
            if start < 0 or end < 0:
                if start > 0:
                    del buffered[:start]
                break
            yield bytes(buffered[start : end + 2])
            del buffered[: end + 2]


def _extract_media_anchors(
    source_path: str,
    targets: Sequence[AnchorTarget],
    artifact_root: Path,
    sampling: Mapping[str, Any],
    extraction: Mapping[str, Any],
) -> dict[tuple[str, str], tuple[str, str]]:
    by_frame: dict[int, list[AnchorTarget]] = {}
    for target in targets:
        by_frame.setdefault(target.frame_index, []).append(target)
    selected_frames = tuple(sorted(by_frame))
    selection = "+".join(
        f"eq(n\\,{frame_index})" for frame_index in selected_frames
    )
    filter_graph = (
        f"fps={float(sampling['analysis_fps'])},"
        f"select={selection},"
        f"scale={int(extraction['anchor_width'])}:-2:flags=lanczos"
    )
    process = subprocess.Popen(
        (
            "ffmpeg",
            "-v",
            "error",
            "-i",
            source_path,
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            filter_graph,
            "-q:v",
            str(int(extraction["jpeg_qscale"])),
            "-fps_mode",
            "passthrough",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if process.stdout is None:
        raise RuntimeError("ffmpeg did not open its JPEG output pipe")
    published: dict[tuple[str, str], tuple[str, str]] = {}
    for frame_index, jpeg in zip(selected_frames, _jpeg_frames(process.stdout)):
        for target in by_frame[frame_index]:
            digest = _atomic_bytes(artifact_root / target.relative_path, jpeg)
            published[(target.span_id, target.position)] = (
                target.relative_path,
                digest,
            )
    stderr = process.stderr.read().decode("utf-8", errors="replace")
    returncode = process.wait()
    if returncode != 0:
        raise RuntimeError(
            f"ffmpeg anchor extraction failed ({returncode}) for "
            f"{source_path}: {stderr}"
        )
    return published


def _attach_anchors(
    spans: Sequence[Mapping[str, Any]],
    artifact_root: Path,
    sampling: Mapping[str, Any],
    extraction: Mapping[str, Any],
) -> tuple[dict[str, Any], ...]:
    published: dict[tuple[str, str], tuple[str, str]] = {}
    for source_path, targets in _anchor_targets(spans).items():
        published.update(
            _extract_media_anchors(
                source_path,
                targets,
                artifact_root,
                sampling,
                extraction,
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
    *,
    format_name: str,
    phase: str,
) -> None:
    for ordinal, start in enumerate(range(0, len(rows), shard_rows)):
        _atomic_parquet(
            directory / f"part-{ordinal:06d}.parquet",
            rows[start : start + shard_rows],
            metadata={"format": format_name, "phase": phase},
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
    source_root = _configuration_path(str(campaign["source_root"]))
    artifact_root = _configuration_path(str(campaign["artifact_root"]))
    sampling = campaign["sampling"]
    device = torch.device(str(sampling["analysis_device"]))

    probes = tuple(
        _probe(collection_id, path, source_root)
        for collection_id, paths in _media_paths(
            source_root, campaign["collections"]
        )
        for path in paths
    )
    measures = tuple(_measure_media(probe, sampling, device) for probe in probes)
    schedules = construct_balanced_span_schedule(
        measures=measures,
        target_span_count=int(sampling["span_count"]),
        eligible_quantile=float(sampling["eligible_quantile"]),
        seed=int(sampling["seed"]),
    )
    spans = _attach_anchors(
        tuple(_row(schedule) for schedule in schedules),
        artifact_root,
        sampling,
        campaign["extraction"],
    )
    shard_rows = int(campaign["labeler"]["request_shard_rows"])
    _write_shards(
        spans,
        artifact_root / "spans",
        shard_rows,
        format_name="minimax_h3_reference_spans_v1",
        phase="spans",
    )
    axes = construct_query_axes(campaign["query_design"])
    observations = compile_observation_requests(
        spans=spans,
        query_axes=axes,
        campaign_seed=int(sampling["seed"]),
    )
    observation_rows = tuple(_row(request) for request in observations)
    _write_shards(
        observation_rows,
        artifact_root / "requests/observations",
        shard_rows,
        format_name="minimax_h3_query_requests_v1",
        phase="observations",
    )
    _atomic_json(
        artifact_root / "campaign-manifest.json",
        {
            "format": "minimax_h3_anime_query_campaign_v1",
            "configuration": str(campaign_path),
            "configuration_sha256": hashlib.sha256(
                campaign_path.read_bytes()
            ).hexdigest(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "media_count": len(probes),
            "span_count": len(spans),
            "observation_request_count": len(observation_rows),
            "materialized_continuation_request_count": (
                len(spans)
                * int(campaign["query_design"]["materialized_continuations_per_span"])
            ),
        },
    )


if __name__ == "__main__":
    main()
