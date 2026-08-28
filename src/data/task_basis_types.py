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


__all__ = [
    "PreparedTaskBasisAutoencoding",
    "RetainedTaskBasisMicrobatch",
]
