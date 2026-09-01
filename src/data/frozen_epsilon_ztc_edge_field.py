"""Immutable source-neutral contract for frozen epsilon-ZTC edge fields.

The request binds one already-produced field to the exact model, immutable
source intervals, basis functional, and complete structural relation that
authored it.  The response returns only the two scalar field columns.  Graph
topology remains caller-owned: payload row ``e`` corresponds literally to
``complete_topology.index.child_positions[e]``.

This contract carries no coefficient-row PDF, log-epsilon measure, budget,
selector, source kind, or copied graph.  A caller combines the response with
its local topology and separately configured log-epsilon measure before using
the shared field-to-PDF functional.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_rows import PackedBasisGraphField
from .product_refinement import ProductRefinementIndex


FROZEN_EPSILON_ZTC_EDGE_FIELD_PAYLOAD_VERSION = (
    "packed_log_critical_epsilon_positive_precision_e2_v1"
)


class FrozenEpsilonZTCArtifactIdentity(NamedTuple):
    """Content identity of one immutable published field artifact."""

    revision: str
    sha256: str


class FrozenEpsilonZTCModelIdentity(NamedTuple):
    """Exact frozen estimator and coefficient-preconditioning authority."""

    checkpoint_sha256: str
    model_configuration_sha256: str
    coefficient_preconditioning_sha256: str


class ImmutableSourceIntervalIdentity(NamedTuple):
    """One source interval inside one content-addressed dataset revision."""

    dataset_identity: str
    dataset_digest: str
    source_identity: int
    interval_identity: str


class FrozenEpsilonZTCEdgeFieldBinding(NamedTuple):
    """All immutable operands determining complete-edge field identity."""

    model: FrozenEpsilonZTCModelIdentity
    source_intervals: tuple[ImmutableSourceIntervalIdentity, ...]
    basis_functional_configuration_sha256: str
    complete_layout_topology_sha256: str


class FrozenEpsilonZTCEdgeFieldRequest(NamedTuple):
    """Lookup of one exact frozen field, never a request to infer a policy."""

    artifact: FrozenEpsilonZTCArtifactIdentity
    binding: FrozenEpsilonZTCEdgeFieldBinding


class FrozenEpsilonZTCEdgeFieldPayload(NamedTuple):
    """An ``E x 2`` tensor in complete-topology child-position order.

    Column zero is ``log_critical_epsilon`` and column one is
    ``positive_precision``.  ``byte_count`` and ``sha256`` cover the canonical
    tensor payload identified by ``version``; they do not describe a graph or
    a surrounding transport envelope.
    """

    version: str
    values: torch.Tensor
    byte_count: int
    sha256: str


class FrozenEpsilonZTCEdgeFieldResponse(NamedTuple):
    """The requested immutable binding paired with its exact field payload."""

    request: FrozenEpsilonZTCEdgeFieldRequest
    payload: FrozenEpsilonZTCEdgeFieldPayload


def bind_frozen_epsilon_ztc_edge_field(
    response: FrozenEpsilonZTCEdgeFieldResponse,
    index: ProductRefinementIndex,
) -> PackedBasisGraphField:
    """Bind a verified payload to its caller-owned complete topology."""

    return PackedBasisGraphField(
        response.payload.values,
        index,
        index.child_positions,
    )


__all__ = [
    "FROZEN_EPSILON_ZTC_EDGE_FIELD_PAYLOAD_VERSION",
    "FrozenEpsilonZTCArtifactIdentity",
    "FrozenEpsilonZTCEdgeFieldBinding",
    "FrozenEpsilonZTCEdgeFieldPayload",
    "FrozenEpsilonZTCEdgeFieldRequest",
    "FrozenEpsilonZTCEdgeFieldResponse",
    "FrozenEpsilonZTCModelIdentity",
    "ImmutableSourceIntervalIdentity",
    "bind_frozen_epsilon_ztc_edge_field",
]
