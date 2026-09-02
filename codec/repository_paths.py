"""Repository-relative references for portable retained evidence."""

from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def repository_reference(path: str | Path) -> str:
    return Path(path).expanduser().resolve().relative_to(ROOT).as_posix()


def repository_revision() -> str:
    """Return the committed revision that owns the executing checkout."""

    return subprocess.check_output(
        ("git", "rev-parse", "HEAD"),
        cwd=ROOT,
        text=True,
    ).strip()


__all__ = ["repository_reference", "repository_revision"]
