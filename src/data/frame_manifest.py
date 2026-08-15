"""Manifest parsing for sources that consume externally decoded frames."""

import json
from pathlib import Path


def load_frame_manifest_paths(path: str | Path) -> tuple[str, ...]:
    """Return every successfully authored frame path in stable order."""

    manifest = json.loads(Path(path).read_text())
    return tuple(
        sorted(
            str(frame["path"])
            for entry in manifest["entries"]
            if entry["status"] == "ok"
            for frame in entry["frames"]
        )
    )


__all__ = ["load_frame_manifest_paths"]
