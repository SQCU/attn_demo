"""Shared held-out direct coefficient reconstruction reporting."""

from src.data import CoefficientBatch
from src.dnn.modules import coefficient_reconstruction_losses


def coefficient_reconstruction_report(
    reconstruction: CoefficientBatch,
    target: CoefficientBatch,
) -> dict[str, float]:
    """Evaluate direct coefficient MSE on one held-out rate."""

    reconstruction = CoefficientBatch(
        bricks=reconstruction.bricks.float(),
        geometry=reconstruction.geometry,
        source_parameters=reconstruction.source_parameters,
    )
    target = CoefficientBatch(
        bricks=target.bricks.float(),
        geometry=target.geometry,
        source_parameters=target.source_parameters,
    )
    values = coefficient_reconstruction_losses(
        reconstruction,
        target,
        rates=1,
    )
    return {
        "total": float(values.total.item()),
        "coefficient_mse": float(values.coefficient.item()),
    }


__all__ = ["coefficient_reconstruction_report"]
