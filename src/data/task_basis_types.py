"""One prepared operand product shared by every task basis."""

from typing import NamedTuple

from .basis_rows import (
    CompleteTaskBasisDocuments,
    RealizedTaskBasisSelectionRateReceipt,
    SelectedTaskBasisDocuments,
)
from .model_tensor_packets import (
    BasisEncoderTensorPacket,
    PackedBasisAutoencoding,
)


class UniformIntegerCoefficientRowBudgetDistribution(NamedTuple):
    """Inclusive uniform distribution for one scalar budget per document."""

    minimum: int
    maximum: int


class CoefficientRowSelectionPreparation(NamedTuple):
    """Configuration-bound coefficient-row selection plus replay identity."""

    complete_coefficient_pdf_producer: str
    coefficient_row_budget: (
        int | UniformIntegerCoefficientRowBudgetDistribution
    )
    replay_seed: int


class AnalyzedTaskBasisSource(NamedTuple):
    """One complete coefficient document plus intact source-owned evidence."""

    complete: CompleteTaskBasisDocuments
    source_reference: object


class PreparedTaskBasisAutoencoding(NamedTuple):
    source_reference: object
    target: SelectedTaskBasisDocuments
    selection_rate: RealizedTaskBasisSelectionRateReceipt
    encoder: BasisEncoderTensorPacket


class PreparedTaskBasisSourceGroup(NamedTuple):
    """One vectorized source-analysis result inside a sampled microbatch."""

    member_name: str
    prepared: PreparedTaskBasisAutoencoding


class PreparedTaskBasisMicrobatch(NamedTuple):
    """One packed ragged relation plus its external sampling receipt."""

    autoencoding: PackedBasisAutoencoding
    document_member_names: tuple[str, ...]


__all__ = [
    "AnalyzedTaskBasisSource",
    "PreparedTaskBasisAutoencoding",
    "PreparedTaskBasisMicrobatch",
    "PreparedTaskBasisSourceGroup",
    "CoefficientRowSelectionPreparation",
    "UniformIntegerCoefficientRowBudgetDistribution",
]
