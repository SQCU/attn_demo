"""One prepared operand product shared by every task basis."""

from typing import NamedTuple

from .basis_rows import BasisRejectionPolicy
from .model_tensor_packets import BasisEncoderTensorPacket


class PreparedTaskBasisAutoencoding(NamedTuple):
    source_reference: object
    target: object
    encoder: BasisEncoderTensorPacket
    policy: BasisRejectionPolicy


__all__ = [
    "PreparedTaskBasisAutoencoding",
]
