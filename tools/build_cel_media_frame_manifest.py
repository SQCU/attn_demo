"""Author deterministic timestamped still-frame caches from local media."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
MEDIA_SUFFIXES = frozenset((".mkv", ".mp4", ".mov", ".webm"))


def _probe(path: Path) -> dict[str, object]:
    return json.loads(
        subprocess.run(
            (
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "format=duration:stream=index,width,height,pix_fmt,color_space,color_transfer,color_primaries",
                "-of",
                "json",
                str(path),
            ),
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while values := stream.read(8 * 1024 * 1024):
            digest.update(values)
    return digest.hexdigest()


def _extract(task: tuple[Path, float, Path]) -> str:
    source, timestamp, output = task
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        subprocess.run(
            (
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{timestamp:.9f}",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-frames:v",
                "1",
                "-an",
                "-sn",
                "-threads",
                "1",
                "-c:v",
                "png",
                "-y",
                str(output),
            ),
            check=True,
        )
    return str(output.relative_to(ROOT))


def build(
    *,
    title: str,
    media_root: Path,
    include_pattern: str,
    samples_per_file: int,
    output_root: Path,
    workers: int,
) -> Path:
    include = re.compile(include_pattern)
    media = tuple(
        path
        for path in sorted(media_root.rglob("*"))
        if path.is_file()
        and path.suffix.lower() in MEDIA_SUFFIXES
        and not path.name.endswith(".part")
        and include.search(path.name)
    )
    entries = []
    tasks = []
    frame_records = []
    for media_index, path in enumerate(media):
        probe = _probe(path)
        stream = probe["streams"][0]
        duration = float(probe["format"]["duration"])
        timestamps = tuple(
            duration * (sample_index + 0.5) / samples_per_file
            for sample_index in range(samples_per_file)
        )
        records = []
        for sample_index, timestamp in enumerate(timestamps):
            output = (
                output_root
                / "frames"
                / f"media_{media_index:04d}_sample_{sample_index:04d}.png"
            )
            tasks.append((path, timestamp, output))
            record = {
                "path": str(output.relative_to(ROOT)),
                "requested_timestamp_seconds": timestamp,
                "sample_index": sample_index,
            }
            records.append(record)
            frame_records.append(record)
        entries.append(
            {
                "status": "ok",
                "title": title,
                "media_path": str(path),
                "media_sha256": _sha256(path),
                "media_bytes": path.stat().st_size,
                "duration_seconds": duration,
                "video_stream": stream,
                "frames": records,
            }
        )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tuple(pool.map(_extract, tasks))
    manifest_path = output_root / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "format": "cel_media_frame_manifest_v1",
                "title": title,
                "sampling": {
                    "kind": "uniform_midpoint_per_media_file",
                    "samples_per_file": samples_per_file,
                },
                "media_count": len(entries),
                "frame_count": len(frame_records),
                "entries": entries,
            },
            indent=2,
        )
        + "\n"
    )
    return manifest_path


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--title", required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--include-pattern", default=".*")
    parser.add_argument("--samples-per-file", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    values = parser.parse_args()
    output_root = (
        values.output_root
        if values.output_root.is_absolute()
        else ROOT / values.output_root
    )
    print(
        build(
            title=values.title,
            media_root=values.media_root.expanduser().resolve(),
            include_pattern=values.include_pattern,
            samples_per_file=values.samples_per_file,
            output_root=output_root,
            workers=values.workers,
        )
    )


if __name__ == "__main__":
    main()
