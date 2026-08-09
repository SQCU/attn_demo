"""Ordinary whole-model compilation for codec modules."""

from torch import nn


def compile_codec_model(
    model: nn.Module,
    configuration: dict[str, object],
) -> None:
    """Apply the configured public ``nn.Module.compile`` boundary once."""

    compiler = configuration["compiler"]
    if not bool(compiler["enabled"]):
        return
    arguments = {
        "backend": str(compiler["backend"]),
        "options": dict(compiler["options"]),
        "fullgraph": bool(compiler["fullgraph"]),
        "dynamic": bool(compiler["dynamic"]),
    }
    model.compile(**arguments)


__all__ = [
    "compile_codec_model",
]
