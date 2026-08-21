"""Compile a fixed publication composition from a configured window width.

The publication count is construction-time program structure.  Sample ids,
packet ids, image geometry, rejection operands, and every output arena remain
runtime operands of ``operation``.  Consequently the steady source path calls
one fixed function and contains no Python scheduler over publication batches.
"""

from collections.abc import Callable
import linecache
from typing import NamedTuple


class CompiledVideoSparsePublicationProgram(NamedTuple):
    """One straight-line higher-order publication program."""

    function: Callable[
        [Callable[[int, object | None, object], object], object, object],
        tuple,
    ]
    publication_count: int


def compile_video_sparse_publication_program(
    publication_count: int,
) -> CompiledVideoSparsePublicationProgram:
    """Compile ``publication_count`` calls without a runtime Python loop."""

    if publication_count < 1:
        raise ValueError("a video publication program must contain one batch")
    lines = ["def execute(operation, operands, prior):", "    return ("]
    for publication in range(publication_count):
        lines.append(
            "        operation("
            f"{publication}, None if prior is None else prior[{publication}], "
            "operands"
            "),"
        )
    lines.append("    )")
    source = "\n".join(lines) + "\n"
    filename = f"<attn_demo_video_publications_{publication_count}>"
    linecache.cache[filename] = (
        len(source),
        None,
        source.splitlines(keepends=True),
        filename,
    )
    namespace: dict[str, object] = {"__name__": __name__}
    exec(compile(source, filename, "exec"), namespace)
    return CompiledVideoSparsePublicationProgram(
        function=namespace["execute"],
        publication_count=publication_count,
    )


__all__ = [
    "CompiledVideoSparsePublicationProgram",
    "compile_video_sparse_publication_program",
]
