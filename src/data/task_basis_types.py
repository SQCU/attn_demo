"""One prepared operand product shared by every task basis."""

from typing import NamedTuple
import torch

from .basis_rejection import TaskBasisSelection
from .model_tensor_packets import (
    BasisEncoderTensorPacket,
    PackedBasisAutoencoding,
)


class PreparedTaskBasisAutoencoding(NamedTuple):
    source_reference: object
    target: object
    encoder: BasisEncoderTensorPacket
    policy: TaskBasisSelection
    policy_row_budgets: torch.Tensor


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
]
