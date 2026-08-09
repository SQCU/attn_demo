"""Compile repeated DNN modules without tracing task or data control flow."""

from torch.fx.experimental import _config as fx_config

from src.dnn.modules import (
    StochasticRoutedContinuousSpectralImageTokenizer,
)


def configure_codec_symbolic_shapes(
    configuration: dict[str, object],
) -> None:
    """Keep independent ragged ABI axes symbolically independent.

    FlexAttention's forward and reverse block tables can have equal extents on
    one draw and unequal extents on the next.  Dynamo's duck-shape heuristic
    otherwise turns the accidental first-draw equality into a graph guard.
    Disable only that heuristic, and only for dynamic codec compilation.
    """

    compiler = configuration["compiler"]
    if bool(compiler["enabled"]) and bool(compiler["dynamic"]):
        fx_config.use_duck_shape = False


def compile_codec_dnn_scopes(model, configuration: dict[str, object]) -> None:
    """Compile repeated codec DNN scopes without task or data control flow."""

    compiler = configuration["compiler"]
    if not bool(compiler["enabled"]):
        return
    options = dict(compiler["options"])
    if bool(compiler["dynamic"]):
        # Sparse MoE routes legitimately cross 16,383 rows.  Inductor's
        # default stable-sort lowering selects int16 indices below that value
        # and guards the selection, forcing a new graph at the boundary.
        # Decomposed sort uses int32 indices for every live-row extent.
        options.setdefault("triton.decompose_sort_ops", True)
    arguments = {
        "backend": str(compiler["backend"]),
        "options": options,
        "fullgraph": bool(compiler["fullgraph"]),
        "dynamic": bool(compiler["dynamic"]),
    }
    for backbone in (
        model.encoder.backbone,
        model.decoder.backbone,
    ):
        for layer in backbone.layers:
            layer.compile(**arguments)
    model.encoder.latent_projection.compile(**arguments)
    model.decoder.latent_embedding.compile(**arguments)
    epsilon_successor = getattr(model, "epsilon_successor", None)
    if epsilon_successor is not None:
        teacher = getattr(
            epsilon_successor.teacher,
            "head",
            epsilon_successor.teacher,
        )
        teacher.compile(**arguments)
        if epsilon_successor.student is not None:
            student = getattr(
                epsilon_successor.student,
                "head",
                epsilon_successor.student,
            )
            student.compile(**arguments)
    if isinstance(model, StochasticRoutedContinuousSpectralImageTokenizer):
        if model.coefficient_support_router is not None:
            model.coefficient_support_router.head.compile(**arguments)
        if model.latent_emission_router is not None:
            model.latent_emission_router.compile(**arguments)


__all__ = [
    "compile_codec_dnn_scopes",
    "configure_codec_symbolic_shapes",
]
