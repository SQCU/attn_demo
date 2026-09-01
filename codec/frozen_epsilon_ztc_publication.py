"""Publish full-frontier frozen epsilon-ZTC fields from production B.

This is a local artifact-authority callable.  It is not a remote workload
entry point and is not authorized for remote execution until it participates
in the repository's controller-issued retention contract and Mac-side receipt
closure.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from codec.frozen_epsilon_ztc_online_runtime import (
    FrozenEpsilonZTCOnlineRuntime,
)
from codec.task_basis_source_operations import (
    complete_epsilon_ztc_edge_field_from_full_frontier,
    open_task_basis_source,
    plan_task_basis_source,
    realize_task_basis_source,
)
from src.data.header import (
    CoefficientRowSelectionPreparation,
    FrozenEpsilonZTCDocumentField,
    PublishedFrozenEpsilonZTCCatalog,
    UniformCompleteCoefficientRowPDFProducer,
    basis_graph_field_document_relation,
    frozen_epsilon_ztc_source_document_identities,
    publish_frozen_epsilon_ztc_catalog,
)


def _source_identity_relation(
    source_identities_by_member: Mapping[str, Sequence[int]],
    member_names: tuple[str, ...],
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    supplied_names = tuple(source_identities_by_member)
    match (
        all(type(name) is str for name in supplied_names),
        len(set(member_names)) == len(member_names),
        frozenset(supplied_names) == frozenset(member_names),
    ):
        case True, True, True:
            pass
        case relation:
            raise ValueError(
                "frozen epsilon-ZTC publication must cover every configured "
                "source member by its exact string key: "
                f"declared={member_names!r}, supplied={supplied_names!r}, "
                f"relation={relation!r}"
            )
    relation = tuple(
        (
            member_name,
            tuple(source_identities_by_member[member_name]),
        )
        for member_name in member_names
    )
    for member_name, source_identities in relation:
        match source_identities:
            case ():
                raise ValueError(
                    "frozen epsilon-ZTC publication has no identities for "
                    f"configured member {member_name!r}"
                )
            case _ if not all(
                type(source_identity) is int
                for source_identity in source_identities
            ):
                raise TypeError(
                    "frozen epsilon-ZTC publication identities must be "
                    f"literal integers for {member_name!r}: "
                    f"{source_identities!r}"
                )
            case _ if len(set(source_identities)) != len(source_identities):
                raise ValueError(
                    "frozen epsilon-ZTC publication has duplicate identities "
                    f"for {member_name!r}: {source_identities!r}"
                )
            case _:
                pass
    return relation


def _runtime_device(model) -> torch.device:
    devices = {tensor.device for tensor in model.parameters()}
    devices.update(tensor.device for tensor in model.buffers())
    match tuple(devices):
        case (device,):
            return device
        case malformed:
            raise ValueError(
                "frozen epsilon-ZTC runtime has no singular model device: "
                f"{malformed!r}"
            )


def publish_frozen_epsilon_ztc_catalog_from_online_runtime(
    runtime: FrozenEpsilonZTCOnlineRuntime,
    source_identities_by_member: Mapping[str, Sequence[int]],
    destination: str | Path,
    *,
    dataset_identity: str,
) -> PublishedFrozenEpsilonZTCCatalog:
    """Publish fields from one already-verified immutable model runtime.

    Every source member's identity relation is planned, realized, and evaluated
    as one heterogeneous ragged pack.  The exact all-node complete-layout
    operation preserves connector-only nodes, so the estimator candidate
    relation is the complete present-edge frontier.  Only the final packed CSR
    edge field is split into document payload slices for streaming publication.
    This is only an artifact-production policy; the retained frozen field later
    authors an ordinary complete PDF.
    """

    match runtime:
        case FrozenEpsilonZTCOnlineRuntime(
            authority=model_authority,
            model=model,
            retained_training_contract=Mapping() as configuration,
            retained_source_members=tuple() as members,
        ):
            pass
        case malformed:
            raise TypeError(
                f"unsupported frozen epsilon-ZTC runtime {malformed!r}"
            )
    if model_authority != runtime.artifact.manifest.model:
        raise ValueError(
            "frozen epsilon-ZTC runtime authority differs from its verified "
            "model artifact"
        )
    model_configuration = configuration["model"]
    device = _runtime_device(model)
    member_names = tuple(member.name for member in members)
    identity_relation = _source_identity_relation(
        source_identities_by_member,
        member_names,
    )
    physical_row_capacity = int(
        configuration["execution"]["task_basis_document_continuation"][
            "physical_row_capacity"
        ]
    )

    def published_documents():
        """Yield one device field directly into the incremental writer."""

        with torch.no_grad():
            for member, (_member_name, source_identities) in zip(
                members,
                identity_relation,
                strict=True,
            ):
                source = open_task_basis_source(
                    member.source_case,
                    dataset_configuration=member.dataset_configuration,
                    source_configuration=member.source_configuration,
                    device=device,
                )
                planned = plan_task_basis_source(
                    member.source_case,
                    source,
                    model_configuration,
                    member.source_configuration,
                    device,
                    source_identities,
                )
                realized = realize_task_basis_source(
                    member,
                    source,
                    planned,
                    CoefficientRowSelectionPreparation(
                        UniformCompleteCoefficientRowPDFProducer(),
                        0,
                    ),
                    0,
                    None,
                    device,
                    maximum_rows_per_cover=physical_row_capacity,
                )
                edge_field = complete_epsilon_ztc_edge_field_from_full_frontier(
                    model,
                    realized.source_authority,
                    realized.complete,
                    member.coefficient_preconditioning,
                    device=device,
                    physical_row_capacity=physical_row_capacity,
                )
                identities = frozen_epsilon_ztc_source_document_identities(
                    source_member_name=member.name,
                    source_identities=source_identities,
                    source_member_authority_sha256=(
                        member.source_member_authority_sha256
                    ),
                    complete_layout=realized.complete.layout,
                )
                edge_documents, edge_offsets = (
                    basis_graph_field_document_relation(edge_field)
                )
                match (
                    tuple(edge_offsets.shape),
                    bool(
                        (
                            edge_documents[1:] >= edge_documents[:-1]
                        ).all().item()
                    ),
                    len(identities),
                ):
                    case (offset_count,), True, identity_count if (
                        offset_count == identity_count + 1
                    ):
                        pass
                    case malformed:
                        raise ValueError(
                            "packed frozen epsilon-ZTC publication field is "
                            "not document-contiguous and identity-aligned: "
                            f"{malformed!r}"
                        )
                host_edge_offsets = edge_offsets.to(device="cpu").tolist()
                for identity, edge_begin, edge_end in zip(
                    identities,
                    host_edge_offsets[:-1],
                    host_edge_offsets[1:],
                    strict=True,
                ):
                    yield FrozenEpsilonZTCDocumentField(
                        identity=identity,
                        values=edge_field.values[edge_begin:edge_end],
                    )

    return publish_frozen_epsilon_ztc_catalog(
        destination,
        dataset_identity=dataset_identity,
        model=model_authority,
        documents=published_documents(),
    )


__all__ = ["publish_frozen_epsilon_ztc_catalog_from_online_runtime"]
