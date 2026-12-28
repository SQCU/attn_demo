"""Repository-relative references for portable retained evidence."""

from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def repository_reference(
    path: str | Path,
    *,
    root: Path = ROOT,
    require_relative: bool = False,
) -> str:
    match path:
        case (str() | Path()) as value:
            candidate = Path(value)
        case malformed:
            raise TypeError(f"evidence reference is not text: {malformed!r}")
    match require_relative:
        case True:
            match (candidate.is_absolute(), ".." in candidate.parts, candidate.parts):
                case (False, False, (_first, *_remaining)):
                    return candidate.as_posix()
                case _:
                    raise ValueError(
                        f"evidence reference is not repository-relative: {candidate}"
                    )
        case False:
            return candidate.expanduser().resolve().relative_to(root).as_posix()


def repository_revision() -> str:
    """Return the committed revision that owns the executing checkout."""

    return subprocess.check_output(
        ("git", "rev-parse", "HEAD"),
        cwd=ROOT,
        text=True,
    ).strip()


__all__ = ["ROOT", "repository_reference", "repository_revision"]
