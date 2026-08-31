"""One prepared operand product shared by every task basis."""

from typing import NamedTuple

from .model_tensor_packets import (
    BasisEncoderTensorPacket,
    PackedBasisAutoencoding,
)


class UniformIntegerCoefficientRowBudgetDistribution(NamedTuple):
    """Inclusive uniform distribution for one scalar budget per document."""

    minimum: int
    maximum: int


class UniformCoefficientRowPDFPreparation(NamedTuple):
    """Configuration-bound uniform PDF/budget law plus replay identity."""

    coefficient_row_budget: (
        int | UniformIntegerCoefficientRowBudgetDistribution
    )
    replay_seed: int


class PreparedTaskBasisAutoencoding(NamedTuple):
    source_reference: object
    target: object
    encoder: BasisEncoderTensorPacket
    selection_preparation: UniformCoefficientRowPDFPreparation


class PreparedTaskBasisSourceGroup(NamedTuple):
    """One vectorized source-analysis result inside a sampled microbatch."""

    member_name: str
    prepared: PreparedTaskBasisAutoencoding


class PreparedTaskBasisMicrobatch(NamedTuple):
    """One packed ragged relation plus its external sampling receipt."""

    autoencoding: PackedBasisAutoencoding
    document_member_names: tuple[str, ...]


__all__ = [
    "PreparedTaskBasisAutoencoding",
    "PreparedTaskBasisMicrobatch",
    "PreparedTaskBasisSourceGroup",
    "UniformCoefficientRowPDFPreparation",
    "UniformIntegerCoefficientRowBudgetDistribution",
]
