"""Source-owned mixture of sparse multi-LOD coefficient event producers."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from importlib import import_module
from typing import cast

import torch

from src.data.configuration import load_data_source_configuration
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.source import (
    CoefficientSampleKey,
    sample_maximum_scale_count,
)
from src.data.sparse_multilod import SparseMultiLODDocument
from src.data.sparse_coefficient_store import (
    SparseCoefficientCursor,
    SparseDocumentCursor,
)

from .mixture import MixtureSourceParameters, _permuted_key


SparseProducer = Callable[
    [tuple[object, ...]], tuple[SparseMultiLODDocument, ...]
]
SparseCursorProducer = Callable[
    [tuple[object, ...]], tuple[SparseCoefficientCursor, ...]
]


@dataclass(frozen=True, slots=True)
class SparseMixtureMember:
    name: str
    weight: int
    producer: SparseProducer
    cursor_producer: SparseCursorProducer | None


@dataclass(frozen=True, slots=True)
class SparseMultiLODSourceMixture:
    members: tuple[SparseMixtureMember, ...]
    total_weight: int
    assignment_seed: int


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
) -> SparseMultiLODSourceMixture:
    values = config if isinstance(config, Mapping) else vars(config)
    members = []
    for member in values["members"]:
        source_configuration = load_data_source_configuration(
            str(member["configuration"])
        )
        reference = str(source_configuration["source"])
        module_name, function_name = reference.rsplit(":", 1)
        module = import_module(module_name)
        state = module.open_source(
            config=source_configuration["config"],
            device=device,
            serialization=serialization,
        )
        members.append(
            SparseMixtureMember(
                name=str(member["name"]),
                weight=int(member["weight"]),
                producer=partial(getattr(module, function_name), state),
                cursor_producer=(
                    partial(getattr(module, "prepare_cursors"), state)
                    if hasattr(module, "prepare_cursors")
                    else None
                ),
            )
        )
    return SparseMultiLODSourceMixture(
        members=tuple(members),
        total_weight=sum(member.weight for member in members),
        assignment_seed=int(values["assignment_seed"]),
    )


def prepare(
    source: SparseMultiLODSourceMixture,
    sample_keys: tuple[object, ...],
) -> tuple[SparseMultiLODDocument, ...]:
    assignments: list[list[tuple[int, CoefficientSampleKey]]] = [
        [] for _ in source.members
    ]
    for output_index, sample_key in enumerate(sample_keys):
        key = _permuted_key(int(sample_key), source.assignment_seed)
        cycle, slot = divmod(key, source.total_weight)
        member_start = 0
        for member_index, member in enumerate(source.members):
            member_stop = member_start + member.weight
            if slot < member_stop:
                assignments[member_index].append(
                    (
                        output_index,
                        CoefficientSampleKey(
                            identity=(
                                cycle * member.weight
                                + slot
                                - member_start
                            ),
                            maximum_scale_count=sample_maximum_scale_count(
                                sample_key
                            ),
                        ),
                    )
                )
                break
            member_start = member_stop

    documents: list[SparseMultiLODDocument | None] = [None] * len(sample_keys)
    for member, assigned in zip(source.members, assignments):
        if not assigned:
            continue
        prepared = member.producer(tuple(key for _, key in assigned))
        for document, (output_index, _) in zip(prepared, assigned):
            documents[output_index] = replace(
                document,
                source_parameters=MixtureSourceParameters(
                    mixture_member=member.name,
                    member_parameters=document.source_parameters,
                ),
            )
    return tuple(
        cast(SparseMultiLODDocument, document) for document in documents
    )


def prepare_cursors(
    source: SparseMultiLODSourceMixture,
    sample_keys: tuple[object, ...],
) -> tuple[SparseCoefficientCursor, ...]:
    """Preserve mixture order while keeping member coefficient trees indexed."""

    assignments: list[list[tuple[int, CoefficientSampleKey]]] = [
        [] for _ in source.members
    ]
    for output_index, sample_key in enumerate(sample_keys):
        key = _permuted_key(int(sample_key), source.assignment_seed)
        cycle, slot = divmod(key, source.total_weight)
        member_start = 0
        for member_index, member in enumerate(source.members):
            member_stop = member_start + member.weight
            if slot < member_stop:
                assignments[member_index].append(
                    (
                        output_index,
                        CoefficientSampleKey(
                            identity=(
                                cycle * member.weight
                                + slot
                                - member_start
                            ),
                            maximum_scale_count=sample_maximum_scale_count(
                                sample_key
                            ),
                        ),
                    )
                )
                break
            member_start = member_stop

    cursors: list[SparseCoefficientCursor | None] = [None] * len(sample_keys)
    for member, assigned in zip(source.members, assignments, strict=True):
        if not assigned:
            continue
        keys = tuple(key for _, key in assigned)
        prepared = (
            member.cursor_producer(keys)
            if member.cursor_producer is not None
            else tuple(
                SparseDocumentCursor(document)
                for document in member.producer(keys)
            )
        )
        for cursor, (output_index, _) in zip(prepared, assigned, strict=True):
            cursor.header = replace(
                cursor.header,
                source_parameters=MixtureSourceParameters(
                    mixture_member=member.name,
                    member_parameters=cursor.header.source_parameters,
                ),
            )
            cursors[output_index] = cursor
    return tuple(cast(SparseCoefficientCursor, cursor) for cursor in cursors)


__all__ = [
    "SparseMixtureMember",
    "SparseMultiLODSourceMixture",
    "open_source",
    "prepare",
    "prepare_cursors",
]
