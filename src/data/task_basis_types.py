"""One prepared operand product shared by every task basis."""

from typing import NamedTuple

import torch

from .basis_rows import (
    RealizedTaskBasisSelectionRateReceipt,
)
from .document_lowering import (
    CompleteTaskBasisCoefficientStatistics,
    CompleteTaskBasisDocuments,
    SelectedTaskBasisDocuments,
)
from .model_tensor_packets import (
    BasisEncoderTensorPacket,
    PackedBasisCompleteRowRoute,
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


class TaskBasisSourceValueAuthority(NamedTuple):
    """Source-owned operands sufficient for arbitrary lazy coefficient reads."""

    source_case: object
    source: object
    source_plan: object


class RealizedTaskBasisSource(NamedTuple):
    """One planned source analysis and PDF reused across budget draws."""

    source_authority: TaskBasisSourceValueAuthority
    complete: CompleteTaskBasisDocuments
    complete_coefficient_pdf: torch.Tensor
    prior_evidence: object


class PreparedTaskBasisAutoencoding(NamedTuple):
    source_authority: TaskBasisSourceValueAuthority
    complete_statistics: CompleteTaskBasisCoefficientStatistics
    target: SelectedTaskBasisDocuments
    selection_rate: RealizedTaskBasisSelectionRateReceipt
    encoder: BasisEncoderTensorPacket
    prior_evidence: object


class PreparedTaskBasisMicrobatch(NamedTuple):
    """One packed ragged relation plus its external sampling receipt."""

    source_authorities: tuple[TaskBasisSourceValueAuthority, ...]
    encoder: BasisEncoderTensorPacket
    complete_row_route: PackedBasisCompleteRowRoute
    document_member_names: tuple[str, ...]


__all__ = [
    "PreparedTaskBasisAutoencoding",
    "PreparedTaskBasisMicrobatch",
    "RealizedTaskBasisSource",
    "TaskBasisSourceValueAuthority",
    "CoefficientRowSelectionPreparation",
    "UniformIntegerCoefficientRowBudgetDistribution",
]
