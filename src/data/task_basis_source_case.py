"""Pure-data cases selecting one task-basis source at configuration time."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple, TypeAlias

from .audio_chirplet_types import (
    AudioChirpletConfig,
    audio_chirplet_config_from_mapping,
)
from .coefficient_population_preconditioning import (
    CoefficientPopulationPreconditioning,
    coefficient_population_preconditioning_from_mapping,
)
from .header import (
    HaarTaskBasisConfig,
    haar_task_basis_config_from_mapping,
)
from .motion_chirplet_source_documents import (
    MotionChirpletConfig,
    motion_chirplet_config_from_mapping,
)
from .pulse_echo_source_documents import (
    PulseEchoConfig,
    pulse_echo_config_from_mapping,
)
from .immutable_artifact_identity import (
    immutable_source_member_authority_sha256,
)
from .task_basis_types import namedtuple_from_exact_mapping


TaskBasisSourceCase: TypeAlias = (
    AudioChirpletConfig
    | HaarTaskBasisConfig
    | MotionChirpletConfig
    | PulseEchoConfig
)


class TaskBasisSourceMember(NamedTuple):
    """One configuration-selected source outside the shared model."""

    name: str
    source_case: TaskBasisSourceCase
    dataset_configuration: Mapping[str, object]
    source_configuration: Mapping[str, object]
    coefficient_preconditioning: CoefficientPopulationPreconditioning
    source_member_authority_sha256: str


def task_basis_source_case_from_mapping(
    values: Mapping[str, object],
) -> TaskBasisSourceCase:
    """Construct the declared source case without retaining a behavior bundle."""

    match values:
        case {
            "name": "source_assigned_complex_audio_chirplet_frame_v2",
            "audio_chirplet": Mapping() as configuration,
            **remaining,
        } if not remaining:
            return audio_chirplet_config_from_mapping(configuration)
        case {
            "name": "orthonormal_haar_2d_v1",
            "haar": Mapping() as configuration,
            **remaining,
        } if not remaining:
            return haar_task_basis_config_from_mapping(configuration)
        case {
            "name": "finite_product_motion_chirplet_r3_t1_v1",
            "motion_chirplet": Mapping() as configuration,
            **remaining,
        } if not remaining:
            return motion_chirplet_config_from_mapping(configuration)
        case {
            "name": "finite_product_pulse_echo_chirplet_v1",
            "pulse_echo": Mapping() as configuration,
            **remaining,
        } if not remaining:
            return pulse_echo_config_from_mapping(configuration)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def task_basis_source_members_from_mapping(
    configuration: Mapping[str, object],
) -> tuple[TaskBasisSourceMember, ...]:
    """Resolve named imported members without copying their source semantics."""

    match configuration:
        case {"task_basis_source_members": Mapping() as member_values}:
            return tuple(
                _task_basis_source_member(str(name), values)
                for name, values in member_values.items()
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis source population {unsupported!r}"
            )


def task_basis_source_case_name(source_case: TaskBasisSourceCase) -> str:
    """Return the literal configuration discriminator for reporting only."""

    match source_case:
        case AudioChirpletConfig():
            return "source_assigned_complex_audio_chirplet_frame_v2"
        case HaarTaskBasisConfig():
            return "orthonormal_haar_2d_v1"
        case MotionChirpletConfig():
            return "finite_product_motion_chirplet_r3_t1_v1"
        case PulseEchoConfig():
            return "finite_product_pulse_echo_chirplet_v1"


class _TaskBasisSourceMemberMapping(NamedTuple):
    task_basis_source: TaskBasisSourceCase
    dataset: Mapping[str, object]
    source: Mapping[str, object]
    coefficient_preconditioning: CoefficientPopulationPreconditioning


def _task_basis_source_member(
    name: str,
    values: object,
) -> TaskBasisSourceMember:
    def _mapping(raw: object) -> Mapping[str, object]:
        if not isinstance(raw, Mapping):
            raise TypeError(f"unsupported task-basis source member {name!r}: {values!r}")
        return raw

    raw_member = namedtuple_from_exact_mapping(
        _TaskBasisSourceMemberMapping,
        values,
        validators={
            "task_basis_source": lambda raw: task_basis_source_case_from_mapping(_mapping(raw)),
            "dataset": _mapping,
            "source": _mapping,
            "coefficient_preconditioning": lambda raw: coefficient_population_preconditioning_from_mapping(_mapping(raw)),
        },
        scope=f"task-basis source member {name!r}",
    )
    return TaskBasisSourceMember(
        name,
        *raw_member,
        immutable_source_member_authority_sha256(values),
    )


def task_basis_source_member_by_name(
    members: tuple[TaskBasisSourceMember, ...],
    name: str,
) -> TaskBasisSourceMember:
    selected = []
    for member in members:
        match member.name == name:
            case True:
                selected.append(member)
            case False:
                pass
    match tuple(selected):
        case (member,):
            return member
        case ():
            raise KeyError(f"unknown task-basis source member {name!r}")
        case duplicates:
            raise ValueError(
                f"duplicate task-basis source member {name!r}: {duplicates!r}"
            )


__all__ = [
    "TaskBasisSourceCase",
    "TaskBasisSourceMember",
    "task_basis_source_case_from_mapping",
    "task_basis_source_case_name",
    "task_basis_source_member_by_name",
    "task_basis_source_members_from_mapping",
]
