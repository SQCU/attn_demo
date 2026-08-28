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


class RetainedTaskBasisMicrobatch(NamedTuple):
    """One sampled ragged document prepared once for one microbatch."""

    member_name: str
    source_identity: int
    source_case: object
    prepared: PreparedTaskBasisAutoencoding
    document_covers: object
    cover_count: int


class PreparedTaskBasisMicrobatchCover(NamedTuple):
    """One physical cover inside one sampled document microbatch."""

    member_name: str
    source_identity: int
    cover_ordinal: int
    source_case: object
    full_prepared: PreparedTaskBasisAutoencoding
    cover_targets: object
    encoder: BasisEncoderTensorPacket


__all__ = [
    "PreparedTaskBasisAutoencoding",
    "PreparedTaskBasisMicrobatchCover",
    "RetainedTaskBasisMicrobatch",
]
