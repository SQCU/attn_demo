#!/usr/bin/env python3
"""Author a direct-AVC population with the production container parser."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.video_bitstream_aot import (
    AVC_CODEC,
    index_matroska_video,
    load_video_bitstream_artifact,
)


MEDIA_SUFFIXES = frozenset((".mkv",))


def _record(path: Path, root: Path, artifact_id: int) -> dict[str, object]:
    index = index_matroska_video(path)
    if index.codec != AVC_CODEC:
        raise ValueError(f"direct video source admits AVC: {path}")
    return {
        "path": str(path.relative_to(root)),
        "artifact_id": artifact_id,
        "bytes": path.stat().st_size,
        "frame_count": int(index.packet_sizes.numel()),
        "width": index.width,
        "height": index.height,
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--title", required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--include-pattern", default=".*")
    parser.add_argument("--output", type=Path, required=True)
    values = parser.parse_args()
    load_video_bitstream_artifact()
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
