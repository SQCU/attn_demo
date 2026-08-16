"""Standalone objective functions shared by training protocols."""

from .epsilon_successor import (
    EpsilonSuccessorLosses,
    epsilon_successor_losses,
)
from .counted_epsilon_successor import (
    CountedEpsilonSuccessorLosses,
    counted_epsilon_successor_losses,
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
from .sparse_multilod import (
    SparseMultiLODLossWorkspace,
    SparseReconstructionTreeStatistics,
    SparseMultiLODLosses,
    allocate_sparse_multilod_loss_workspace,
    sparse_multilod_losses,
    sparse_reconstruction_tree_statistics,
)


__all__ = [
    "EpsilonSuccessorLosses",
    "CountedEpsilonSuccessorLosses",
    "PackedReconstructionLosses",
    "SupportPreservingPrefixLosses",
    "SparseMultiLODLossWorkspace",
    "SparseReconstructionTreeStatistics",
    "SparseMultiLODLosses",
    "coefficient_reconstruction_losses",
    "allocate_sparse_multilod_loss_workspace",
    "epsilon_successor_losses",
    "counted_epsilon_successor_losses",
    "EpsilonZTCFieldLosses",
    "epsilon_ztc_field_losses",
    "epsilon_ztc_field_objective",
    "epsilon_ztc_log_epsilon_schedule",
    "sample_epsilon_ztc_log_epsilon_schedule",
    "multi_rate_reconstruction_loss",
    "multi_rate_reconstruction_losses",
    "packed_document_mean",
    "packed_document_means",
    "sparse_multilod_losses",
    "sparse_reconstruction_tree_statistics",
    "reduce_support_preserving_prefix_terms",
    "reduce_support_preserving_statistics",
    "support_preserving_prefix_losses",
]
