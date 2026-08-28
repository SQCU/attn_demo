"""One prepared operand product shared by every task basis."""

from typing import NamedTuple
import torch

from .basis_rows import BasisRejectionPolicy
from .model_tensor_packets import BasisEncoderTensorPacket


class PreparedTaskBasisAutoencoding(NamedTuple):
    source_reference: object
    target: object
    encoder: BasisEncoderTensorPacket
    policy: BasisRejectionPolicy
    policy_row_budgets: torch.Tensor


class RetainedTaskBasisDocument(NamedTuple):
    """One logical document prepared once for one optimizer update."""

    document_ordinal: int
    member_ordinal: int
    member_name: str
    lane_ordinal: int
    source_identity: int
    initial_visit_ordinal: int
    source_case: object
    prepared: PreparedTaskBasisAutoencoding
    document_covers: object
    cover_count: int


class TaskBasisRetainedCoverVisit(NamedTuple):
    """One physical cover ordinal joined to retained document authority."""

    document_ordinal: int
    cover_ordinal: int


class PreparedTaskBasisCover(NamedTuple):
    """One independently packed physical document in a model tranche."""

    document_ordinal: int
    member_ordinal: int
    member_name: str
    lane_ordinal: int
    source_identity: int
    cover_ordinal: int
    source_case: object
    full_prepared: PreparedTaskBasisAutoencoding
    cover_targets: object
    encoder: BasisEncoderTensorPacket


class PreparedJointTaskBasisAutoencoding(NamedTuple):
    """Independent physical covers concatenated for one shared model call."""

    covers: tuple[PreparedTaskBasisCover, ...]
    encoder: BasisEncoderTensorPacket
    policy: BasisRejectionPolicy


__all__ = [
    "PreparedTaskBasisAutoencoding",
    "PreparedTaskBasisCover",
    "PreparedJointTaskBasisAutoencoding",
    "RetainedTaskBasisDocument",
    "TaskBasisRetainedCoverVisit",
]
