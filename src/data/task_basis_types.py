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


class RealizedTaskBasisSource(NamedTuple):
    """One planned source analysis and PDF reused across budget draws."""

    source_case: object
    source: object
    source_plan: object
    complete: CompleteTaskBasisDocuments
    complete_coefficient_pdf: torch.Tensor


class PreparedTaskBasisAutoencoding(NamedTuple):
    realized: RealizedTaskBasisSource
    target: SelectedTaskBasisDocuments
    selection_rate: RealizedTaskBasisSelectionRateReceipt
    encoder: BasisEncoderTensorPacket


class PreparedTaskBasisMicrobatch(NamedTuple):
    """One packed ragged relation plus its external sampling receipt."""

    prepared_sources: tuple[PreparedTaskBasisAutoencoding, ...]
    encoder: BasisEncoderTensorPacket
    document_member_names: tuple[str, ...]


__all__ = [
    "PreparedTaskBasisAutoencoding",
    "PreparedTaskBasisMicrobatch",
    "RealizedTaskBasisSource",
    "CoefficientRowSelectionPreparation",
    "UniformIntegerCoefficientRowBudgetDistribution",
]
