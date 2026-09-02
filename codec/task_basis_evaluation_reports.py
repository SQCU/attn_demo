"""One typed parser and binder for retained task-basis evaluation reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from codec.literal_numeric import (
    FieldReduction,
    literal_boolean,
    literal_integer,
    literal_string,
    reduce_typed_mapping,
)
from codec.task_basis_formats import TASK_BASIS_EVALUATION_FORMAT
from codec.task_basis_training_contract import task_basis_training_contract_sha256
from src.literal_json import literal_json_loads


class QualityTableReport(NamedTuple):
    name: str
    axes: tuple[str, ...]
    population_retained: bool
    population_row_count: int
    coordinates: tuple[object, ...]
    column_names: tuple[str, ...]
    distribution_names: tuple[str, ...]


class QualityRelationReport(NamedTuple):
    basis: str
    retained_population_tables: tuple[str, ...]
    tables: tuple[QualityTableReport, ...]


class EvaluationAggregateReport(NamedTuple):
    values: Mapping[str, object]
    checkpoint: str
    training_contract_sha256: str
    training_state: Mapping[str, object]
    resolved_training_contract: Mapping[str, object]
    evaluation_scope: str
    member_names: tuple[str, ...]
    member_reports: tuple[tuple[str, str], ...]


class EvaluationMemberReport(NamedTuple):
    values: Mapping[str, object]
    checkpoint: str
    training_contract_sha256: str
    training_state: Mapping[str, object]
    source_member: str
    source_contract: Mapping[str, object]
    basis: str
    outputs: tuple[Mapping[str, object], ...]


def _retain(value: object, _scope: str) -> object:
    return value


def _literal_mapping(value: object, scope: str) -> Mapping[str, object]:
    match value:
        case Mapping() as mapping:
            return mapping
        case malformed:
            raise TypeError(f"{scope} is not a mapping: {malformed!r}")


def _literal_list(value: object, scope: str) -> list[object]:
    match value:
        case list() as items:
            return items
        case malformed:
            raise TypeError(f"{scope} is not a list: {malformed!r}")


_AGGREGATE_FIELDS: dict[str, FieldReduction] = {
    "format": literal_string,
    "checkpoint_format": _retain,
    "checkpoint": literal_string,
    "checkpoint_configuration_reference": _retain,
    "training_contract_sha256": literal_string,
    "training_state": _literal_mapping,
    "basis_execution": _retain,
    "basis": _retain,
    "evaluation_scope": literal_string,
    "source_member_names": _literal_list,
    "source_member_count": literal_integer,
    "model_contract": _retain,
    "training_contract": _retain,
    "resolved_training_contract": _literal_mapping,
    "checkpoint_model_state_finiteness": _retain,
    "member_reports": _literal_mapping,
}

_MEMBER_FIELDS: dict[str, FieldReduction] = {
    "format": literal_string,
    "checkpoint_format": _retain,
    "checkpoint": literal_string,
    "checkpoint_configuration_reference": _retain,
    "training_contract_sha256": literal_string,
    "training_state": _literal_mapping,
    "basis_execution": _retain,
    "source_member": literal_string,
    "basis": literal_string,
    "source_contract": _literal_mapping,
    "interpretation": _retain,
    "source_identities": _retain,
    "outputs": _literal_list,
}


def _literal_strings(values: Sequence[object], scope: str) -> tuple[str, ...]:
    retained = []
    for value in values:
        match value:
            case str() as text:
                retained.append(text)
            case malformed:
                raise TypeError(f"{scope} contains non-text {malformed!r}")
    return tuple(retained)


def quality_relation_report(
    relation: object,
    *,
    optional: bool,
    scope: str,
) -> QualityRelationReport | None:
    match relation, optional:
        case None, True:
            return None
        case {
            "basis": str() as basis,
            "retained_population_tables": list() as retained_tables,
            "tables": list() as tables,
            **remaining,
        }, _ if not remaining:
            pass
        case malformed, _:
            raise TypeError(f"{scope} is malformed: {malformed!r}")
    retained = []
    for table in tables:
        match table:
            case {
                "name": str() as name,
                "axes": list() as axes,
                "population_retained": population_retained_value,
                "population_row_count": population_row_count_value,
                "coordinates": list() as coordinates,
                "columns": Mapping() as columns,
                "distributions": Mapping() as distributions,
                **remaining,
            } if not remaining:
                retained.append(
                    QualityTableReport(
                        name,
                        _literal_strings(axes, f"{scope} axes"),
                        literal_boolean(
                            population_retained_value,
                            f"{scope} population retention",
                        ),
                        literal_integer(
                            population_row_count_value,
                            f"{scope} population row count",
                        ),
                        tuple(coordinates),
                        _literal_strings(tuple(columns), f"{scope} columns"),
                        _literal_strings(
                            tuple(distributions),
                            f"{scope} distributions",
                        ),
                    )
                )
            case malformed:
                raise TypeError(f"{scope} table is malformed: {malformed!r}")
    return QualityRelationReport(
        basis,
        _literal_strings(retained_tables, f"{scope} retained tables"),
        tuple(retained),
    )


def evaluation_aggregate_report(values: object) -> EvaluationAggregateReport:
    retained = reduce_typed_mapping(
        values, _AGGREGATE_FIELDS, "aggregate evaluation report"
    )
    member_names = _literal_strings(
        retained["source_member_names"], "aggregate member names"
    )
    member_reports_value = retained["member_reports"]
    contract = retained["resolved_training_contract"]
    match (
        retained["format"] == TASK_BASIS_EVALUATION_FORMAT,
        retained["source_member_count"],
        tuple(member_reports_value),
        all(type(reference) is str for reference in member_reports_value.values()),
        task_basis_training_contract_sha256(contract)
        == retained["training_contract_sha256"],
    ):
        case True, count, names, True, True if (
            count == len(member_names) and names == member_names
        ):
            product = {
                name: retained[name]
                for name in (
                    "checkpoint",
                    "training_contract_sha256",
                    "training_state",
                    "resolved_training_contract",
                    "evaluation_scope",
                )
            }
            return EvaluationAggregateReport(
                values=values,
                **product,
                member_names=member_names,
                member_reports=tuple(
                    (name, member_reports_value[name]) for name in member_names
                ),
            )
        case binding:
            raise ValueError(f"aggregate evaluation binding is invalid: {binding!r}")


def evaluation_member_report(
    values: object,
    aggregate: EvaluationAggregateReport,
    member_name: str,
) -> EvaluationMemberReport:
    match aggregate.resolved_training_contract:
        case {"task_basis_source_members": Mapping() as source_members}:
            pass
        case malformed:
            raise TypeError(
                "aggregate resolved training contract has no literal source-member "
                f"mapping: {malformed!r}"
            )
    retained = reduce_typed_mapping(
        values, _MEMBER_FIELDS, "member evaluation report"
    )
    match (
        retained["format"] == TASK_BASIS_EVALUATION_FORMAT,
        retained["checkpoint"] == aggregate.checkpoint,
        retained["training_contract_sha256"] == aggregate.training_contract_sha256,
        retained["training_state"] == aggregate.training_state,
        retained["source_member"] == member_name,
        retained["source_contract"] == source_members[member_name],
        all(isinstance(output, Mapping) for output in retained["outputs"]),
    ):
        case True, True, True, True, True, True, True:
            product = {
                name: retained[name]
                for name in (
                    "checkpoint",
                    "training_contract_sha256",
                    "training_state",
                    "source_member",
                    "source_contract",
                    "basis",
                )
            }
            return EvaluationMemberReport(
                values=values,
                **product,
                outputs=tuple(retained["outputs"]),
            )
        case binding:
            raise ValueError(
                f"member evaluation {member_name!r} binding is invalid: {binding!r}"
            )


def load_evaluation_aggregate_report(path: Path) -> EvaluationAggregateReport:
    return evaluation_aggregate_report(literal_json_loads(path.read_text()))


def load_evaluation_member_report(
    path: Path,
    aggregate: EvaluationAggregateReport,
    member_name: str,
) -> EvaluationMemberReport:
    return evaluation_member_report(
        literal_json_loads(path.read_text()),
        aggregate,
        member_name,
    )


def bind_evaluation_aggregate_reports(
    reports: Sequence[EvaluationAggregateReport],
) -> tuple[EvaluationAggregateReport, ...]:
    match tuple(reports):
        case ():
            raise ValueError("training trajectory requires evaluation reports")
        case (first, *remaining):
            identity = (
                first.training_contract_sha256,
                first.resolved_training_contract,
                first.member_names,
            )
            match all(
                (
                    report.training_contract_sha256,
                    report.resolved_training_contract,
                    report.member_names,
                ) == identity
                for report in remaining
            ):
                case True:
                    return tuple(reports)
                case False:
                    raise ValueError(
                        "evaluation trajectory mixes training/source contracts"
                    )


__all__ = [
    "EvaluationAggregateReport",
    "EvaluationMemberReport",
    "QualityRelationReport",
    "QualityTableReport",
    "bind_evaluation_aggregate_reports",
    "evaluation_aggregate_report",
    "evaluation_member_report",
    "load_evaluation_aggregate_report",
    "load_evaluation_member_report",
    "quality_relation_report",
]
