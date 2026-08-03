"""Source-owned deterministic mixture of coefficient document producers."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from src.data.coefficients import CoefficientBatch, pack_documents
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.source import CoefficientProducer, open_source as open_member


@dataclass(frozen=True, slots=True)
class MixtureMember:
    name: str
    weight: int
    producer: CoefficientProducer


@dataclass(frozen=True, slots=True)
class CoefficientMixtureSource:
    members: tuple[MixtureMember, ...]
    total_weight: int


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization | None = None,
) -> CoefficientMixtureSource:
    values = config if isinstance(config, Mapping) else vars(config)
    members = tuple(
        MixtureMember(
            name=str(member["name"]),
            weight=int(member["weight"]),
            producer=open_member(
                str(member["source"]),
                config=member["config"],
                device=device,
                serialization=serialization,
            ),
        )
        for member in values["members"]
    )
    return CoefficientMixtureSource(
        members=members,
        total_weight=sum(member.weight for member in members),
    )


def prepare(
    source: CoefficientMixtureSource,
    sample_keys: tuple[object, ...],
) -> CoefficientBatch:
    """Route unrelated identities by configured mixture weight and restore order."""

    assignments: list[list[tuple[int, int]]] = [
        [] for _ in source.members
    ]
    for output_index, sample_key in enumerate(sample_keys):
        key = int(sample_key)
        cycle, slot = divmod(key, source.total_weight)
        member_start = 0
        for member_index, member in enumerate(source.members):
            member_stop = member_start + member.weight
            if slot < member_stop:
                local_key = cycle * member.weight + slot - member_start
                assignments[member_index].append((output_index, local_key))
                break
            member_start = member_stop

    documents = [None] * len(sample_keys)
    for member, assigned in zip(source.members, assignments):
        if not assigned:
            continue
        prepared = member.producer(tuple(key for _, key in assigned))
        for local_index, (output_index, _) in enumerate(assigned):
            documents[output_index] = prepared.document(local_index)
    return pack_documents(tuple(documents))


__all__ = [
    "CoefficientMixtureSource",
    "MixtureMember",
    "open_source",
    "prepare",
]
