"""One typed parser and binder for retained task-basis evaluation reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from codec.literal_numeric import (
    literal_boolean,
    literal_integer,
    literal_mapping,
    literal_real,
    literal_string,
)
from codec.task_basis_formats import TASK_BASIS_EVALUATION_FORMAT
from codec.task_basis_selection_serialization import (
    coefficient_row_budget_from_mapping,
    coefficient_row_budget_mapping,
    complete_coefficient_row_pdf_producer_from_value,
)
from src.data.header import (
    CompleteCoefficientRowPDFProducer,
    UniformIntegerCoefficientRowBudgetDistribution,
)
from src.literal_json import literal_json_loads
from src.data.header import canonical_json_sha256


EVALUATION_SERIES_CHECKPOINT_NAMES = ("initial", "middle", "final")


class QualityDistributionReport(NamedTuple):
    name: str
    mean: float | None
    variance: float | None


class QualityTableReport(NamedTuple):
    name: str
    axes: tuple[str, ...]
    population_retained: bool
    population_row_count: int
    coordinates: tuple[object, ...]
    column_names: tuple[str, ...]
    distributions: tuple[QualityDistributionReport, ...]


class QualityRelationReport(NamedTuple):
    basis: str
    retained_population_tables: tuple[str, ...]
    tables: tuple[QualityTableReport, ...]


class RepresentativeArtifactPublicationReport(NamedTuple):
    status: str
    requested_source_identities: tuple[int, ...]
    published_source_identities: tuple[int, ...]
    source_form_artifact_cases: tuple[str, ...]


class EvaluationSelectionReport(NamedTuple):
    complete_coefficient_pdf: CompleteCoefficientRowPDFProducer
    coefficient_row_budget: (
        int | UniformIntegerCoefficientRowBudgetDistribution
    )
    selection_replay_seed: int
    task_relation: QualityRelationReport
    secondary_synthesis_relation: QualityRelationReport | None
    representative_artifact_publication: RepresentativeArtifactPublicationReport
    artifacts: tuple[object, ...]


class EvaluationCheckpointBinding(NamedTuple):
    checkpoint_format: str
    checkpoint: str
    training_contract_sha256: str
    training_state: Mapping[str, object]


class EvaluationAggregateReport(NamedTuple):
    path: Path
    checkpoint_binding: EvaluationCheckpointBinding
    resolved_training_contract: Mapping[str, object]
    evaluation_scope: str
    member_names: tuple[str, ...]
    member_reports: tuple[tuple[str, str], ...]


class EvaluationMemberReport(NamedTuple):
    checkpoint_binding: EvaluationCheckpointBinding
    basis: str
    outputs: tuple[EvaluationSelectionReport, ...]


_AGGREGATE_FIELDS = tuple(
    """format checkpoint_format checkpoint checkpoint_configuration_reference
    training_contract_sha256 training_state basis_execution basis evaluation_scope
    source_member_names source_member_count model_contract training_contract
    resolved_training_contract checkpoint_model_state_finiteness
    member_reports""".split()
)

_MEMBER_FIELDS = tuple(
    """format checkpoint_format checkpoint checkpoint_configuration_reference
    training_contract_sha256 training_state basis_execution source_member basis
    source_contract interpretation source_identities outputs""".split()
)


def _exact_mapping(
    value: object,
    fields: tuple[str, ...],
    scope: str,
) -> Mapping[str, object]:
    mapping = literal_mapping(value, scope)
    missing = tuple(field for field in fields if field not in mapping)
    extra = tuple(field for field in mapping if field not in fields)
    if missing or extra:
        raise TypeError(
            f"{scope} has missing fields {missing!r} and extra fields {extra!r}"
        )
    return mapping


def _literal_strings(values: Sequence[object], scope: str) -> tuple[str, ...]:
    return tuple(literal_string(value, scope) for value in values)


def _literal_integers(values: Sequence[object], scope: str) -> tuple[int, ...]:
    return tuple(literal_integer(value, scope) for value in values)


def _quality_distribution_report(
    name: str,
    distribution: object,
    scope: str,
) -> QualityDistributionReport:
    match distribution:
        case {"count": 0}:
            return QualityDistributionReport(name, None, None)
        case {"mean": mean_value, "variance": variance_value}:
            return QualityDistributionReport(
                name,
                literal_real(mean_value, f"{scope} mean"),
                literal_real(variance_value, f"{scope} variance"),
            )
        case malformed:
            raise TypeError(f"{scope} is malformed: {malformed!r}")


def _quality_relation_report(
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
                        tuple(
                            _quality_distribution_report(
                                literal_string(
                                    distribution_name,
                                    f"{scope} distribution name",
                                ),
                                distribution,
                                f"{scope} distribution {distribution_name!r}",
                            )
                            for distribution_name, distribution in distributions.items()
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


def quality_relation_schema(report: QualityRelationReport | None) -> object:
    """Project stable metric structure without re-reading serialized mappings."""

    if report is None:
        return None
    return (
        report.basis,
        report.retained_population_tables,
        tuple(
            (
                *table[:4],
                table.column_names,
                tuple(item.name for item in table.distributions),
            )
            for table in report.tables
        ),
    )


def _artifact_publication_report(
    publication: object,
) -> RepresentativeArtifactPublicationReport:
    match publication:
        case {
            "status": "complete" as status,
            "requested_source_identities": list() as requested,
            "published_source_identities": list() as published,
            "source_form_artifact_cases": list() as artifact_cases,
            **remaining,
        } if not remaining:
            pass
        case {
            "status": "disabled_by_evaluation_call" as status,
            "requested_source_identities": list() as requested,
            "published_source_identities": list() as published,
            **remaining,
        } if not remaining:
            artifact_cases = []
        case malformed:
            raise TypeError(
                f"representative artifact publication is malformed: {malformed!r}"
            )
    return RepresentativeArtifactPublicationReport(
        status,
        _literal_integers(requested, "requested representative source identity"),
        _literal_integers(published, "published representative source identity"),
        _literal_strings(artifact_cases, "source-form artifact cases"),
    )


def _evaluation_selection_report(value: object) -> EvaluationSelectionReport:
    match value:
        case {
            "complete_coefficient_pdf": complete_pdf_value,
            "selection_replay_seed": selection_replay_seed_value,
            "task_relation": task_relation_value,
            "secondary_synthesis_relation": secondary_relation_value,
            "representative_artifact_publication": publication_value,
            "artifacts": list() as artifacts,
            **remaining,
        }:
            pass
        case malformed:
            raise TypeError(f"member evaluation output is malformed: {malformed!r}")
    coefficient_row_budget = coefficient_row_budget_from_mapping(
        remaining,
        "evaluation",
    )
    match dict(remaining) == coefficient_row_budget_mapping(coefficient_row_budget):
        case True:
            pass
        case False:
            raise TypeError(
                f"member evaluation output has undeclared fields: {remaining!r}"
            )
    task_relation = _quality_relation_report(
        task_relation_value,
        optional=False,
        scope="ordinary checkpoint task relation",
    )
    match task_relation:
        case QualityRelationReport() as required_relation:
            pass
        case None:
            raise TypeError("ordinary checkpoint task relation is absent")
    return EvaluationSelectionReport(
        complete_coefficient_row_pdf_producer_from_value(
            complete_pdf_value,
            "evaluation",
        ),
        coefficient_row_budget,
        literal_integer(
            selection_replay_seed_value,
            "evaluation selection replay seed",
        ),
        required_relation,
        _quality_relation_report(
            secondary_relation_value,
            optional=True,
            scope="ordinary checkpoint secondary synthesis relation",
        ),
        _artifact_publication_report(publication_value),
        tuple(artifacts),
    )


def _evaluation_aggregate_report(
    path: Path,
    values: object,
) -> EvaluationAggregateReport:
    retained = _exact_mapping(
        values,
        _AGGREGATE_FIELDS,
        "aggregate evaluation report",
    )
    match retained["source_member_names"]:
        case list() as source_member_names:
            pass
        case malformed:
            raise TypeError(f"aggregate member names is not a list: {malformed!r}")
    member_names = _literal_strings(
        source_member_names,
        "aggregate member names",
    )
    member_reports_value = literal_mapping(
        retained["member_reports"], "aggregate member reports"
    )
    contract = literal_mapping(
        retained["resolved_training_contract"],
        "aggregate resolved training contract",
    )
    binding = EvaluationCheckpointBinding(
        literal_string(
            retained["checkpoint_format"], "aggregate checkpoint format"
        ),
        literal_string(retained["checkpoint"], "aggregate checkpoint"),
        literal_string(
            retained["training_contract_sha256"],
            "aggregate training contract sha256",
        ),
        literal_mapping(retained["training_state"], "aggregate training state"),
    )
    match (
        literal_string(retained["format"], "aggregate format")
        == TASK_BASIS_EVALUATION_FORMAT,
        literal_integer(retained["source_member_count"], "aggregate member count"),
        tuple(member_reports_value),
        all(type(reference) is str for reference in member_reports_value.values()),
        canonical_json_sha256(contract)
        == binding.training_contract_sha256,
    ):
        case True, count, names, True, True if (
            count == len(member_names) and names == member_names
        ):
            return EvaluationAggregateReport(
                path,
                binding,
                contract,
                literal_string(
                    retained["evaluation_scope"], "aggregate evaluation scope"
                ),
                member_names,
                tuple(
                    (name, member_reports_value[name]) for name in member_names
                ),
            )
        case binding:
            raise ValueError(f"aggregate evaluation binding is invalid: {binding!r}")


def _evaluation_member_report(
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
    retained = _exact_mapping(
        values,
        _MEMBER_FIELDS,
        "member evaluation report",
    )
    match retained["outputs"]:
        case list() as outputs:
            pass
        case malformed:
            raise TypeError(f"member evaluation outputs is not a list: {malformed!r}")
    match (
        literal_string(retained["format"], "member format")
        == TASK_BASIS_EVALUATION_FORMAT,
        literal_string(
            retained["checkpoint_format"], "member checkpoint format"
        )
        == aggregate.checkpoint_binding.checkpoint_format,
        literal_string(retained["checkpoint"], "member checkpoint")
        == aggregate.checkpoint_binding.checkpoint,
        literal_string(
            retained["training_contract_sha256"],
            "member training contract sha256",
        )
        == aggregate.checkpoint_binding.training_contract_sha256,
        literal_mapping(retained["training_state"], "member training state")
        == aggregate.checkpoint_binding.training_state,
        literal_string(retained["source_member"], "member source member")
        == member_name,
        literal_mapping(retained["source_contract"], "member source contract")
        == source_members[member_name],
    ):
        case True, True, True, True, True, True, True:
            return EvaluationMemberReport(
                aggregate.checkpoint_binding,
                literal_string(retained["basis"], "member basis"),
                tuple(_evaluation_selection_report(output) for output in outputs),
            )
        case binding:
            raise ValueError(
                f"member evaluation {member_name!r} binding is invalid: {binding!r}"
            )


def load_evaluation_aggregate_report(path: Path) -> EvaluationAggregateReport:
    return _evaluation_aggregate_report(path, literal_json_loads(path.read_text()))


def load_evaluation_member_report(
    path: Path,
    aggregate: EvaluationAggregateReport,
    member_name: str,
) -> EvaluationMemberReport:
    return _evaluation_member_report(
        literal_json_loads(path.read_text()), aggregate, member_name
    )


def bind_evaluation_aggregate_reports(
    reports: Sequence[EvaluationAggregateReport],
) -> tuple[EvaluationAggregateReport, ...]:
    match tuple(reports):
        case ():
            raise ValueError("training trajectory requires evaluation reports")
        case (first, *remaining):
            identity = (
                first.checkpoint_binding.checkpoint_format,
                first.checkpoint_binding.training_contract_sha256,
                first.resolved_training_contract,
                first.member_names,
            )
            match all(
                (
                    report.checkpoint_binding.checkpoint_format,
                    report.checkpoint_binding.training_contract_sha256,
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
    "EvaluationCheckpointBinding",
    "EVALUATION_SERIES_CHECKPOINT_NAMES",
    "EvaluationMemberReport",
    "EvaluationSelectionReport",
    "QualityDistributionReport",
    "QualityRelationReport",
    "QualityTableReport",
    "RepresentativeArtifactPublicationReport",
    "bind_evaluation_aggregate_reports",
    "load_evaluation_aggregate_report",
    "load_evaluation_member_report",
    "quality_relation_schema",
]
