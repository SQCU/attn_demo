"""Standalone objective functions shared by training protocols."""

from .epsilon_successor import (
    EpsilonSuccessorLosses,
    epsilon_successor_losses,
)
from .epsilon_ztc_field import (
    EpsilonZTCFieldLosses,
    epsilon_ztc_field_losses,
    epsilon_ztc_field_objective,
    epsilon_ztc_log_epsilon_schedule,
    sample_epsilon_ztc_log_epsilon_schedule,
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
    reduce_support_preserving_prefix_terms,
    reduce_support_preserving_statistics,
    support_preserving_prefix_losses,
)


__all__ = [
    "EpsilonSuccessorLosses",
    "PackedReconstructionLosses",
    "SupportPreservingPrefixLosses",
    "coefficient_reconstruction_losses",
    "epsilon_successor_losses",
    "EpsilonZTCFieldLosses",
    "epsilon_ztc_field_losses",
    "epsilon_ztc_field_objective",
    "epsilon_ztc_log_epsilon_schedule",
    "sample_epsilon_ztc_log_epsilon_schedule",
    "multi_rate_reconstruction_loss",
    "multi_rate_reconstruction_losses",
    "packed_document_mean",
    "packed_document_means",
    "reduce_support_preserving_prefix_terms",
    "reduce_support_preserving_statistics",
    "support_preserving_prefix_losses",
]
