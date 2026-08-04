"""Standalone objective functions shared by training protocols."""

from .epsilon_successor import (
    EpsilonSuccessorLosses,
    epsilon_successor_losses,
)
from .packed_reconstruction import (
    PackedReconstructionLosses,
    coefficient_reconstruction_losses,
    multi_rate_reconstruction_loss,
    multi_rate_reconstruction_losses,
    packed_document_mean,
    packed_document_means,
)
from .spectral_support_preserving import (
    SupportPreservingPrefixLosses,
    support_preserving_prefix_losses,
)


__all__ = [
    "EpsilonSuccessorLosses",
    "PackedReconstructionLosses",
    "SupportPreservingPrefixLosses",
    "coefficient_reconstruction_losses",
    "epsilon_successor_losses",
    "multi_rate_reconstruction_loss",
    "multi_rate_reconstruction_losses",
    "packed_document_mean",
    "packed_document_means",
    "support_preserving_prefix_losses",
]
