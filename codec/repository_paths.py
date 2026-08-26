"""Repository-relative references for portable retained evidence."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def repository_reference(path: str | Path) -> str:
    return Path(path).expanduser().resolve().relative_to(ROOT).as_posix()


__all__ = ["repository_reference"]
