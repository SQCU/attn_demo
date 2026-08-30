"""The ONE pure-data task-basis source case.

A document is a declaration: ``R`` ordered support axes of which the leading
``T`` are temporal, plus declared operands.  There are no document kinds in
code — the four production members (audio, image, motion, pulse-echo) are
configuration ROWS of this one case, differing only in ``(T, R)``, declared
temporal operands, sampler reference, and optional donor rate witness.  The
per-axis basis family is selected ONLY by the declared temporal axis count:
chirp-modulated orthonormal Fourier on temporal axes, wavelets on atemporal
axes (``declared_documents``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple, TypeAlias

from .coefficient_population_preconditioning import (
    CoefficientPopulationPreconditioning,
    coefficient_population_preconditioning_from_mapping,
)


DECLARED_DOCUMENT_SOURCE_CASE = "declared_finite_product_document_v1"


class DeclaredDocumentConfig(NamedTuple):
    """One declared ``(T, R)`` document family plus temporal operands."""

    temporal_axis_count: int
    total_axis_count: int
    window_extents: tuple[int, ...]
    temporal_root_extents: tuple[int, ...]
    chirp_rates_cycles_per_window: tuple[float, ...]
    boundary_law: str
    support_rms_law: str


TaskBasisSourceCase: TypeAlias = DeclaredDocumentConfig


class TaskBasisSourceMember(NamedTuple):
    """One configuration-selected source row outside the shared model."""

    name: str
    source_case: TaskBasisSourceCase
    dataset_configuration: Mapping[str, object]
    source_configuration: Mapping[str, object]
    coefficient_preconditioning: CoefficientPopulationPreconditioning
    selection: Mapping[str, object] | None


def task_basis_source_case_from_mapping(
    values: Mapping[str, object],
) -> TaskBasisSourceCase:
    """Construct the one declared source case from literal operands."""

    match values:
        case {
            "case": "declared_finite_product_document_v1",
            "temporal_axis_count": int() as temporal_axis_count,
            "total_axis_count": int() as total_axis_count,
            "operands": {
                "window_extents": list() as window_extents,
                "temporal_root_extents": list() as temporal_root_extents,
                "chirp_rates_cycles_per_window": list() as chirp_rates,
                "boundary_law": "zero_extension_v1" as boundary_law,
                "support_rms_law": (
                    "document_coefficient_row_l2_rms_v1" as support_rms_law
                ),
                **remaining,
            },
        }:
            match tuple(remaining):
                case ():
                    pass
                case unsupported:
                    raise TypeError(
                        "unsupported declared-document operands "
                        f"{unsupported!r}"
                    )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")
    selected_windows = tuple(int(value) for value in window_extents)
    selected_roots = tuple(int(value) for value in temporal_root_extents)
    selected_rates = tuple(float(value) for value in chirp_rates)
    match (
        0 <= temporal_axis_count <= total_axis_count,
        len(selected_windows) == temporal_axis_count,
        len(selected_roots) == temporal_axis_count,
    ):
        case (True, True, True):
            pass
        case shape:
            raise TypeError(
                "declared-document temporal operands disagree with "
                f"(T={temporal_axis_count}, R={total_axis_count}): {shape!r}"
            )
    return DeclaredDocumentConfig(
        temporal_axis_count=temporal_axis_count,
        total_axis_count=total_axis_count,
        window_extents=selected_windows,
        temporal_root_extents=selected_roots,
        chirp_rates_cycles_per_window=selected_rates,
        boundary_law=boundary_law,
        support_rms_law=support_rms_law,
    )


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
        case DeclaredDocumentConfig():
            return DECLARED_DOCUMENT_SOURCE_CASE
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def _task_basis_source_member(
    name: str,
    values: object,
) -> TaskBasisSourceMember:
    match values:
        case {
            "task_basis_source": Mapping() as source_case,
            "dataset": Mapping() as dataset,
            "source": Mapping() as source,
            "coefficient_preconditioning": Mapping() as preconditioning,
        }:
            match values:
                case {"selection": Mapping() as selection}:
                    pass
                case _:
                    selection = None
            return TaskBasisSourceMember(
                name,
                task_basis_source_case_from_mapping(source_case),
                dataset,
                source,
                coefficient_population_preconditioning_from_mapping(
                    preconditioning
                ),
                selection,
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis source member {name!r}: {unsupported!r}"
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
    "DECLARED_DOCUMENT_SOURCE_CASE",
    "DeclaredDocumentConfig",
    "TaskBasisSourceCase",
    "TaskBasisSourceMember",
    "task_basis_source_case_from_mapping",
    "task_basis_source_case_name",
    "task_basis_source_member_by_name",
    "task_basis_source_members_from_mapping",
]
