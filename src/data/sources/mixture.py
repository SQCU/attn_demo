"""Source-owned deterministic mixture of coefficient document producers."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from src.data.coefficients import (
    CoefficientBatch,
    CoefficientDocument,
    pack_documents,
)
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.source import (
    CoefficientProducer,
    CoefficientSampleKey,
    open_source as open_member,
    sample_maximum_scale_count,
)
from src.data.configuration import load_data_source_configuration


@dataclass(frozen=True, slots=True)
class MixtureMember:
    name: str
    weight: int
    producer: CoefficientProducer


@dataclass(frozen=True, slots=True)
class CoefficientMixtureSource:
    members: tuple[MixtureMember, ...]
    total_weight: int
    assignment_seed: int


@dataclass(frozen=True, slots=True)
class MixtureSourceParameters:
    """Opaque source provenance retained only in the training context."""

    mixture_member: str
    member_parameters: object

    def __getattr__(self, name: str) -> object:
        """Preserve source-specific terminal evaluation conveniences."""

        return getattr(self.member_parameters, name)


def _permuted_key(sample_key: int, seed: int) -> int:
    """Bijectively avalanche low-order shard structure over 64-bit keys."""

    mask = (1 << 64) - 1
    value = ((sample_key & mask) ^ (seed & mask))
    value = (value + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return (value ^ (value >> 31)) & mask


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization | None = None,
) -> CoefficientMixtureSource:
    values = config if isinstance(config, Mapping) else vars(config)
    members = []
    for member in values["members"]:
        source_configuration = load_data_source_configuration(
            str(member["configuration"])
        )
        members.append(
            MixtureMember(
                name=str(member["name"]),
                weight=int(member["weight"]),
                producer=open_member(
                    str(source_configuration["source"]),
                    config=source_configuration["config"],
                    device=device,
                    serialization=serialization,
                ),
            )
        )
    return CoefficientMixtureSource(
        members=tuple(members),
        total_weight=sum(member.weight for member in members),
        assignment_seed=int(values["assignment_seed"]),
    )


def prepare(
    source: CoefficientMixtureSource,
    sample_keys: tuple[object, ...],
) -> CoefficientBatch:
    """Route unrelated identities by configured mixture weight and restore order."""

    assignments: list[list[tuple[int, CoefficientSampleKey]]] = [
        [] for _ in source.members
    ]
    for output_index, sample_key in enumerate(sample_keys):
        key = _permuted_key(
            int(sample_key),
            source.assignment_seed,
        )
        cycle, slot = divmod(key, source.total_weight)
        member_start = 0
        for member_index, member in enumerate(source.members):
            member_stop = member_start + member.weight
            if slot < member_stop:
                local_key = cycle * member.weight + slot - member_start
                assignments[member_index].append(
                    (
                        output_index,
                        CoefficientSampleKey(
                            identity=local_key,
                            maximum_scale_count=sample_maximum_scale_count(
                                sample_key
                            ),
                        ),
                    )
                )
                break
            member_start = member_stop

    documents = [None] * len(sample_keys)
    for member, assigned in zip(source.members, assignments):
        if not assigned:
            continue
        prepared = member.producer(tuple(key for _, key in assigned))
        for local_index, (output_index, _) in enumerate(assigned):
            document = prepared.document(local_index)
            documents[output_index] = CoefficientDocument(
                bricks=document.bricks,
                layout=document.layout,
                source_parameters=MixtureSourceParameters(
                    mixture_member=member.name,
                    member_parameters=document.source_parameters,
                ),
            )
    return pack_documents(tuple(documents))


__all__ = [
    "CoefficientMixtureSource",
    "MixtureMember",
    "MixtureSourceParameters",
    "open_source",
    "prepare",
]
