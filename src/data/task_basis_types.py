"""One prepared operand product shared by every task basis."""

from typing import NamedTuple

import torch

from .basis_rows import (
    RealizedTaskBasisSelectionRateReceipt,
)
from .document_lowering import (
    CompleteTaskBasisDocuments,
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
    """Configuration-bound PDF producer and scalar budget law."""

    complete_coefficient_pdf_producer: str
    coefficient_row_budget: (
        int | UniformIntegerCoefficientRowBudgetDistribution
    )


class AnalyzedTaskBasisSource(NamedTuple):
    """Complete documents, evidence, and an optional produced row PDF.

    The produced PDF is a transient source/configuration output consumed when
    the shared selector is constructed.  It is not a third selector operand
    and does not survive in ``PreparedTaskBasisAutoencoding``.
    """

    complete: CompleteTaskBasisDocuments
    source_reference: object
    produced_complete_coefficient_pdf: torch.Tensor | None


class PreparedTaskBasisAutoencoding(NamedTuple):
    source_reference: object
    target: SelectedTaskBasisDocuments
    selection_rate: RealizedTaskBasisSelectionRateReceipt
    encoder: BasisEncoderTensorPacket


class PreparedTaskBasisMicrobatch(NamedTuple):
    """One packed ragged relation plus its external sampling receipt."""

    autoencoding: PackedBasisAutoencoding
    document_member_names: tuple[str, ...]


__all__ = [
    "AnalyzedTaskBasisSource",
    "PreparedTaskBasisAutoencoding",
    "PreparedTaskBasisMicrobatch",
    "CoefficientRowSelectionPreparation",
    "UniformIntegerCoefficientRowBudgetDistribution",
]
