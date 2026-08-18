#!/usr/bin/env python3
"""Author a video population manifest without decoding or caching frames."""

from argparse import ArgumentParser
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess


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
                "format=duration:stream=width,height,nb_frames,avg_frame_rate",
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


def _record(path: Path, root: Path, artifact_id: int) -> dict[str, object]:
    probe = _probe(path)
    stream = probe["streams"][0]
    duration = float(probe["format"]["duration"])
    rate = float(Fraction(str(stream["avg_frame_rate"])))
    declared = str(stream.get("nb_frames", "N/A"))
    frame_count = (
        int(declared) if declared not in ("", "N/A") else max(1, int(duration * rate))
    )
    return {
        "path": str(path.relative_to(root)),
        "artifact_id": artifact_id,
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
        "duration_seconds": duration,
        "frame_count": frame_count,
        "average_fps": rate,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--title", required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--include-pattern", default=".*")
    parser.add_argument("--output", type=Path, required=True)
    values = parser.parse_args()
    include = re.compile(values.include_pattern)
    media = tuple(
        path
        for path in sorted(values.media_root.rglob("*"))
        if path.is_file()
        and path.suffix.lower() in MEDIA_SUFFIXES
        and not path.name.endswith(".part")
        and include.search(path.name)
    )
    values.output.parent.mkdir(parents=True, exist_ok=True)
    values.output.write_text(
        json.dumps(
            {
                "format": "video_population_manifest_v1",
                "title": values.title,
                "media": [
                    _record(path, values.media_root, index)
                    for index, path in enumerate(media)
                ],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
