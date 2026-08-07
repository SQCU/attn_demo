"""Standalone objective functions shared by training protocols."""

from .epsilon_successor import (
    EpsilonSuccessorLosses,
    epsilon_successor_losses,
)
from .epsilon_ztc_field import (
    EpsilonZTCFieldLosses,
    epsilon_ztc_field_losses,
    epsilon_ztc_log_epsilon_schedule,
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
from .sparse_multilod import (
    SparseFrontierLosses,
    SparseReconstructionTreeStatistics,
    SparseMultiLODLosses,
    combine_sparse_reconstruction_tree_statistics,
    sparse_frontier_losses,
    sparse_multilod_losses,
    sparse_reconstruction_tree_statistics,
)
from .stochastic_sit_routing import (
    StochasticSITRoutingLosses,
    stochastic_sit_routing_losses,
)


__all__ = [
    "EpsilonSuccessorLosses",
    "PackedReconstructionLosses",
    "SupportPreservingPrefixLosses",
    "StochasticSITRoutingLosses",
    "SparseFrontierLosses",
    "SparseReconstructionTreeStatistics",
    "SparseMultiLODLosses",
    "combine_sparse_reconstruction_tree_statistics",
    "coefficient_reconstruction_losses",
    "epsilon_successor_losses",
    "EpsilonZTCFieldLosses",
    "epsilon_ztc_field_losses",
    "epsilon_ztc_log_epsilon_schedule",
    "multi_rate_reconstruction_loss",
    "multi_rate_reconstruction_losses",
    "packed_document_mean",
    "packed_document_means",
    "sparse_frontier_losses",
    "sparse_multilod_losses",
    "sparse_reconstruction_tree_statistics",
    "support_preserving_prefix_losses",
    "stochastic_sit_routing_losses",
]
