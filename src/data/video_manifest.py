"""Location-independent descriptions of encoded video populations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple


class VideoMediaRecord(NamedTuple):
    path: str
    artifact_id: int
    frame_count: int
    width: int
    height: int


def load_video_population(
    manifest_path: str | Path,
    media_root: str | Path,
) -> tuple[VideoMediaRecord, ...]:
    """Resolve one authored encoded-media relation at source construction."""

    manifest = json.loads(Path(manifest_path).read_text())
    if manifest["format"] != "video_population_manifest_v1":
        raise ValueError("video source requires video_population_manifest_v1")
    root = Path(media_root)
    return tuple(
        VideoMediaRecord(
            path=str(root / str(media["path"])),
            artifact_id=int(media["artifact_id"]),
            frame_count=int(media["frame_count"]),
            width=int(media["width"]),
            height=int(media["height"]),
        )
        for media in manifest["media"]
    )


__all__ = ["VideoMediaRecord", "load_video_population"]
