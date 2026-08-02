"""Metric-neutral reduction for packed multi-rate reconstruction."""

from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F

from src.data import CoefficientBatch

from .mpsae_support import MPSAESupportPredictions


class PackedReconstructionLosses(NamedTuple):
    """Coefficient-native reconstruction geometry at every token rate."""

    total: torch.Tensor
    charbonnier: torch.Tensor
    document_mean: torch.Tensor
    document_rms: torch.Tensor
    document_covariance: torch.Tensor


class PackedSupportInformationLosses(NamedTuple):
    """Rate-conditioned support likelihood and retained-information gap."""

    total: torch.Tensor
    encoder_nll: torch.Tensor
    decoder_nll: torch.Tensor
    information_projection: torch.Tensor
    excess_nll: torch.Tensor


def packed_document_means(
    block_values: torch.Tensor,
    document_offsets: torch.Tensor,
) -> torch.Tensor:
    """Average all block values within each independently packed document."""

    counts = document_offsets[1:] - document_offsets[:-1]
    document_ids = torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=counts.device,
        ),
        counts,
        output_size=block_values.shape[0],
    )
    document_sums = block_values.new_zeros(counts.shape[0]).scatter_add_(
        0,
        document_ids,
        block_values,
    )
    return (
        document_sums
        / counts.to(dtype=block_values.dtype)
    )


def packed_document_mean(
    block_values: torch.Tensor,
    document_offsets: torch.Tensor,
) -> torch.Tensor:
    """Average document means without weighting by document length."""

    return packed_document_means(
        block_values,
        document_offsets,
    ).mean()


def multi_rate_reconstruction_loss(
    reconstruction: CoefficientBatch,
    target: CoefficientBatch,
    block_metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Reduce any caller-selected per-coefficient-block metric over prefixes."""

    metric_values = block_metric(
        reconstruction.bricks,
        target.bricks,
    )
    block_values = metric_values.reshape(
        metric_values.shape[0],
        -1,
    ).mean(dim=-1)
    return packed_document_mean(
        block_values,
        target.document_offsets,
    )


def multi_rate_reconstruction_losses(
    reconstruction: CoefficientBatch,
    target: CoefficientBatch,
    block_metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    rates: int,
) -> torch.Tensor:
    """Return one named-rate loss from document-major causal outputs."""

    metric_values = block_metric(
        reconstruction.bricks,
        target.bricks,
    )
    block_values = metric_values.reshape(
        metric_values.shape[0],
        -1,
    ).mean(dim=-1)
    return packed_document_means(
        block_values,
        target.document_offsets,
    ).reshape(-1, rates).mean(dim=0)


def _packed_scalar_moments(
    values: torch.Tensor,
    document_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return grouping-invariant scalar first and second moments."""

    counts = document_offsets.diff()
    document_ids = torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=values.device,
        ),
        counts,
        output_size=values.shape[0],
    )
    scalar_counts = counts.to(values.dtype) * values.shape[-1]
    sums = values.new_zeros(counts.shape[0]).index_add_(
        0,
        document_ids,
        values.sum(dim=-1),
    )
    square_sums = values.new_zeros(counts.shape[0]).index_add_(
        0,
        document_ids,
        values.square().sum(dim=-1),
    )
    return sums / scalar_counts, square_sums / scalar_counts


def coefficient_reconstruction_losses(
    reconstruction: CoefficientBatch,
    target: CoefficientBatch,
    *,
    rates: int,
    charbonnier_weight: float,
    charbonnier_epsilon: float,
    document_mean_weight: float,
    document_rms_weight: float,
    document_covariance_weight: float,
) -> PackedReconstructionLosses:
    """Measure value, bulk, energy, and covariance recovery in coefficient space.

    No term interprets coefficient coordinates as pixels or color channels.
    Every document is weighted equally despite its independent resolution and
    aspect ratio, then document-major causal outputs are reduced by token rate.
    """

    predicted = reconstruction.bricks
    expected = target.bricks
    difference = predicted - expected
    offsets = target.document_offsets

    charbonnier_blocks = (
        torch.sqrt(
            difference.square() + charbonnier_epsilon**2
        )
        - charbonnier_epsilon
    ).mean(dim=-1)
    predicted_mean, predicted_square_mean = _packed_scalar_moments(
        predicted,
        offsets,
    )
    expected_mean, expected_square_mean = _packed_scalar_moments(
        expected,
        offsets,
    )
    expected_rms_square = expected_square_mean + charbonnier_epsilon**2
    expected_rms = torch.sqrt(expected_rms_square)
    document_mean = (
        predicted_mean - expected_mean
    ).square() / expected_rms_square

    predicted_rms = torch.sqrt(
        predicted_square_mean + charbonnier_epsilon**2
    )
    document_rms = (
        predicted_rms - expected_rms
    ).square() / expected_rms_square

    predicted_covariance = (
        predicted_square_mean - predicted_mean.square()
    ).clamp_min(0)
    expected_covariance = (
        expected_square_mean - expected_mean.square()
    ).clamp_min(0)
    document_covariance = (
        predicted_covariance - expected_covariance
    ).square() / (
        expected_covariance.square() + charbonnier_epsilon**2
    )

    target_document_rms = expected_rms.repeat_interleave(
        offsets.diff()
    )
    charbonnier = packed_document_means(
        charbonnier_blocks / target_document_rms,
        offsets,
    )

    def by_rate(values: torch.Tensor) -> torch.Tensor:
        return values.reshape(-1, rates).mean(dim=0)

    charbonnier = by_rate(charbonnier)
    document_mean = by_rate(document_mean)
    document_rms = by_rate(document_rms)
    document_covariance = by_rate(document_covariance)
    total = (
        charbonnier_weight * charbonnier
        + document_mean_weight * document_mean
        + document_rms_weight * document_rms
        + document_covariance_weight * document_covariance
    )
    return PackedReconstructionLosses(
        total=total,
        charbonnier=charbonnier,
        document_mean=document_mean,
        document_rms=document_rms,
        document_covariance=document_covariance,
    )


def coefficient_mse_reconstruction_losses(
    reconstruction: CoefficientBatch,
    target: CoefficientBatch,
    *,
    rates: int,
) -> PackedReconstructionLosses:
    """Apply the upstream cumulative reconstruction geometry to signed fields."""

    mse = multi_rate_reconstruction_losses(
        reconstruction,
        target,
        lambda predicted, expected: (predicted - expected).square(),
        rates,
    )
    inactive = torch.zeros_like(mse)
    return PackedReconstructionLosses(
        total=mse,
        charbonnier=mse,
        document_mean=inactive,
        document_rms=inactive,
        document_covariance=inactive,
    )


def epsilon_support_information_losses(
    predictions: MPSAESupportPredictions,
    target: CoefficientBatch,
    *,
    rates: int,
    encoder_nll_weight: float,
    decoder_nll_weight: float,
    information_gap_weight: float,
    normalization_epsilon: float,
) -> PackedSupportInformationLosses:
    """Train both sides of the rate-conditioned Morton support field.

    A coefficient brick is a leaf in the measured Morton successor graph.
    Its document-RMS-normalized maximum magnitude determines leaf liveness at
    every epsilon. Interior successor liveness is the deterministic OR-lift of
    these leaves, so this packed leaf factorization covers the complete graph
    without materializing a second tree-shaped training buffer.

    The encoder head observes the causal coefficient state while the decoder
    head observes the token-conditioned destination state. Their target NLLs
    measure the two conditional entropies. The stop-gradient Bernoulli KL is
    the information projection from the better-informed encoder law into the
    decoder law; it cannot reduce the gap by making the encoder less informed.
    """

    expected = target.bricks.float()
    offsets = target.document_offsets
    _, expected_square_mean = _packed_scalar_moments(
        expected,
        offsets,
    )
    document_rms = torch.sqrt(
        expected_square_mean + normalization_epsilon**2
    )
    row_rms = document_rms.repeat_interleave(offsets.diff())
    normalized_magnitude = (
        expected.abs().amax(dim=-1) / row_rms
    )
    target_live = (
        normalized_magnitude[:, None].log()
        > predictions.encoder.log_epsilon[None, :]
    )

    encoder_logits = predictions.encoder.logits.float()
    decoder_logits = predictions.decoder.logits.float()
    target_probability = target_live.to(encoder_logits.dtype)
    encoder_row_nll = F.binary_cross_entropy_with_logits(
        encoder_logits,
        target_probability,
        reduction="none",
    ).mean(dim=-1)
    decoder_row_nll = F.binary_cross_entropy_with_logits(
        decoder_logits,
        target_probability,
        reduction="none",
    ).mean(dim=-1)

    teacher_logits = encoder_logits.detach()
    teacher_probability = teacher_logits.sigmoid()
    projection_row = (
        teacher_probability
        * (
            F.logsigmoid(teacher_logits)
            - F.logsigmoid(decoder_logits)
        )
        + (1.0 - teacher_probability)
        * (
            F.logsigmoid(-teacher_logits)
            - F.logsigmoid(-decoder_logits)
        )
    ).mean(dim=-1)

    def by_rate(row_values: torch.Tensor) -> torch.Tensor:
        document_values = packed_document_means(
            row_values,
            offsets,
        )
        return document_values.reshape(-1, rates).mean(dim=0)

    encoder_nll = by_rate(encoder_row_nll)
    decoder_nll = by_rate(decoder_row_nll)
    information_projection = by_rate(projection_row)
    excess_nll = decoder_nll - encoder_nll.detach()
    total = (
        encoder_nll_weight * encoder_nll
        + decoder_nll_weight * decoder_nll
        + information_gap_weight * information_projection
    )
    return PackedSupportInformationLosses(
        total=total,
        encoder_nll=encoder_nll,
        decoder_nll=decoder_nll,
        information_projection=information_projection,
        excess_nll=excess_nll,
    )


__all__ = [
    "PackedReconstructionLosses",
    "PackedSupportInformationLosses",
    "coefficient_mse_reconstruction_losses",
    "coefficient_reconstruction_losses",
    "epsilon_support_information_losses",
    "multi_rate_reconstruction_loss",
    "multi_rate_reconstruction_losses",
    "packed_document_mean",
    "packed_document_means",
]
