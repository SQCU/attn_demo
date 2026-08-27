"""One prepared operand product shared by every task basis."""

from typing import NamedTuple

from .basis_rows import BasisRejectionPolicy
from .model_tensor_packets import BasisEncoderTensorPacket


class PreparedTaskBasisAutoencoding(NamedTuple):
    source_reference: object
    target: object
    encoder: BasisEncoderTensorPacket
    policy: BasisRejectionPolicy


class PreparedTaskBasisMember(NamedTuple):
    """One source-local operand retained beside the shared packed packet."""

    ordinal: int
    name: str
    source_case: object
    source_identities: tuple[int, ...]
    prepared: PreparedTaskBasisAutoencoding
    cover_targets: object
    document_covers: object


class PreparedJointTaskBasisAutoencoding(NamedTuple):
    """All configured sources concatenated before one shared model execution."""

    members: tuple[PreparedTaskBasisMember, ...]
    encoder: BasisEncoderTensorPacket
    policy: BasisRejectionPolicy


__all__ = [
    "PreparedTaskBasisAutoencoding",
    "PreparedJointTaskBasisAutoencoding",
    "PreparedTaskBasisMember",
]
