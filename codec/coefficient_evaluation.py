"""Shared held-out coefficient reconstruction objective reporting."""

from collections.abc import Mapping

from src.data import CoefficientBatch
from src.dnn.modules import coefficient_reconstruction_losses


def coefficient_reconstruction_report(
    reconstruction: CoefficientBatch,
    target: CoefficientBatch,
    loss_configuration: Mapping[str, object],
) -> dict[str, float]:
    """Evaluate the training reconstruction geometry on one held-out rate."""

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
        charbonnier_weight=float(
            loss_configuration["charbonnier_weight"]
        ),
        charbonnier_epsilon=float(
            loss_configuration["charbonnier_epsilon"]
        ),
        document_mean_weight=float(
            loss_configuration["document_mean_weight"]
        ),
        document_rms_weight=float(
            loss_configuration["document_rms_weight"]
        ),
        document_covariance_weight=float(
            loss_configuration["document_covariance_weight"]
        ),
    )
    return {
        "total": float(values.total.item()),
        "charbonnier": float(values.charbonnier.item()),
        "document_mean": float(values.document_mean.item()),
        "document_rms": float(values.document_rms.item()),
        "document_covariance": float(values.document_covariance.item()),
    }


__all__ = ["coefficient_reconstruction_report"]
