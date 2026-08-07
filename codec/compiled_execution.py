"""Compile repeated DNN modules without tracing task or data control flow."""

from src.dnn.modules import (
    SparseMultiLODContinuousSpectralImageTokenizer,
    StochasticRoutedContinuousSpectralImageTokenizer,
)


def compile_codec_dnn_scopes(model, configuration: dict[str, object]) -> None:
    """Compile transformer blocks and optional learned auxiliary heads only."""

    compiler = configuration["compiler"]
    if not bool(compiler["enabled"]):
        return
    arguments = {
        "backend": str(compiler["backend"]),
        "options": dict(compiler["options"]),
        "fullgraph": bool(compiler["fullgraph"]),
        "dynamic": bool(compiler["dynamic"]),
    }
    if not isinstance(model, SparseMultiLODContinuousSpectralImageTokenizer):
        for backbone in (
            model.encoder.backbone,
            model.decoder.backbone,
        ):
            for layer in backbone.layers:
                layer.compile(**arguments)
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
    if isinstance(model, SparseMultiLODContinuousSpectralImageTokenizer):
        for estimator in model.epsilon_ztc_estimators:
            estimator.head.compile(**arguments)
        model.route_codec.analysis.compile(**arguments)
        model.route_codec.mask_predictor.compile(**arguments)


__all__ = ["compile_codec_dnn_scopes"]
