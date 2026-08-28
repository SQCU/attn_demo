"""Static per-source comparison against declared standalone run evidence."""

from __future__ import annotations

from collections.abc import Collection, Mapping
import json
from pathlib import Path
from typing import NamedTuple

from codec import task_basis_formats as formats
from codec.metric_figure_rendering import (
    MetricComparisonSeries,
    MetricFigureLayout,
    metric_figure_layout_from_mapping,
    write_metric_comparison_grid,
)
from codec.repository_paths import repository_reference
from codec.task_basis_training_contract import (
    task_basis_training_contract,
    task_basis_training_contract_sha256,
)


ROOT = Path(__file__).resolve().parents[1]
EVALUATION_SERIES_CHECKPOINT_NAMES = ("initial", "middle", "final")
MATCHED_WALLCLOCK_TASK_DOCUMENT_METRICS = (
    "conditioning_reconstruction_coefficient_mse",
    "total_coefficient_mse",
    "population_normalized_total_coefficient_mse",
    "reconstruction_coefficient_rows",
    "support_recall",
    "support_precision",
)
MATCHED_WALLCLOCK_AUTOEMBEDDING_DOCUMENT_METRICS = (
    "selected_autoembedding_normalized_coefficient_mse_before_c_out",
)
MATCHED_WALLCLOCK_HISTOGRAM_METRIC = "coefficient_histogram_kl"


class StandaloneEvaluationSeries(NamedTuple):
    configuration_path: Path
    series_path: Path
    declared_training_seconds: float
    bindings: tuple[
        tuple[Path, Mapping[str, object], str, str, frozenset[str]],
        ...,
    ]
    member_reports: tuple[tuple[Path, Mapping[str, object]], ...]
    training_contract: Mapping[str, object]


class MatchedWallclockOperands(NamedTuple):
    required_source_cases: frozenset[str]
    configurations: Mapping[str, object]
    references: Mapping[str, object]


def _reference_path(reference: str | Path) -> Path:
    path = Path(reference)
    match path.is_absolute():
        case True:
            return path
        case False:
            return ROOT / path


def _read_mapping(reference: str | Path) -> Mapping[str, object]:
    path = _reference_path(reference)
    match json.loads(path.read_text()):
        case Mapping() as values:
            return values
        case malformed:
            raise TypeError(f"unsupported retained relation at {path}: {malformed!r}")


def _evaluation_scope(source_member_names: Collection[str]) -> str:
    match len(source_member_names):
        case 1:
            return "single_source"
        case 0:
            raise ValueError("evaluation report has no checkpoint-bound sources")
        case _:
            return "joint_source"


def _bound_aggregate_report(
    report_reference: str | Path,
    checkpoint_reference: str | Path,
) -> tuple[
    Path,
    Mapping[str, object],
    str,
    str,
    frozenset[str],
]:
    path = _reference_path(report_reference)
    report = _read_mapping(path)
    match report:
        case {
            "format": formats.TASK_BASIS_EVALUATION_FORMAT,
            "checkpoint": str() as retained_checkpoint,
            "training_contract_sha256": str() as retained_digest,
            "resolved_training_contract": Mapping() as retained_contract,
            "evaluation_scope": str() as retained_scope,
            "source_member_names": list() as retained_member_names,
            "source_member_count": int() as retained_member_count,
            "member_reports": Mapping() as retained_member_reports,
        }:
            pass
        case malformed:
            raise TypeError(
                f"unsupported aggregate evaluation report {path}: {malformed!r}"
            )
    match task_basis_training_contract_sha256(retained_contract) == retained_digest:
        case True:
            pass
        case False:
            raise ValueError(
                f"aggregate evaluation report {path} training contract does "
                f"not match its retained digest {retained_digest!r}"
            )
    match retained_contract:
        case {
            "task_basis_source_members": Mapping() as retained_source_members,
        }:
            source_member_names = frozenset(
                str(name) for name in retained_source_members
            )
        case malformed:
            raise TypeError(
                f"aggregate evaluation report {path} has no checkpoint-bound "
                f"source membership: {malformed!r}"
            )
    derived_scope = _evaluation_scope(source_member_names)
    report_member_names = frozenset(
        str(name) for name in retained_member_names
    )
    member_report_names = frozenset(
        str(name) for name in retained_member_reports
    )
    match (
        _reference_path(retained_checkpoint).resolve()
        == _reference_path(checkpoint_reference).resolve(),
        report_member_names == source_member_names,
        retained_member_count == len(source_member_names),
        member_report_names == source_member_names,
        retained_scope == derived_scope,
    ):
        case True, True, True, True, True:
            return (
                path,
                report,
                derived_scope,
                retained_digest,
                source_member_names,
            )
        case binding:
            raise ValueError(
                f"aggregate evaluation report {path} does not match its "
                f"checkpoint-bound identity: {binding!r}; "
                f"checkpoint={checkpoint_reference!r}, "
                f"members={source_member_names!r}, scope={derived_scope!r}"
            )


def _evaluation_series_bindings(
    checkpoint_directory_reference: object,
    checkpoint_references: object,
    report_references: object,
) -> tuple[
    tuple[
        Path,
        Mapping[str, object],
        str,
        str,
        frozenset[str],
    ],
    ...,
]:
    match (
        checkpoint_directory_reference,
        checkpoint_references,
        report_references,
    ):
        case (
            str() as checkpoint_directory_name,
            Mapping() as checkpoints,
            Mapping() as reports,
        ):
            checkpoint_directory = _reference_path(
                checkpoint_directory_name
            ).resolve()
        case malformed:
            raise TypeError(
                f"unsupported evaluation-series references {malformed!r}"
            )
    expected_names = tuple(sorted(EVALUATION_SERIES_CHECKPOINT_NAMES))
    checkpoint_names = tuple(sorted(str(name) for name in checkpoints))
    report_names = tuple(sorted(str(name) for name in reports))
    match (checkpoint_names == expected_names, report_names == expected_names):
        case True, True:
            pass
        case membership:
            raise ValueError(
                "evaluation series must declare exact initial/middle/final "
                f"checkpoint and report references: {membership!r}; "
                f"checkpoints={checkpoint_names!r}, reports={report_names!r}"
            )
    match (checkpoints, reports):
        case (
            {
                "initial": str() as initial_checkpoint,
                "middle": str() as middle_checkpoint,
                "final": str() as final_checkpoint,
            },
            {
                "initial": str() as initial_report,
                "middle": str() as middle_report,
                "final": str() as final_report,
            },
        ):
            reference_pairs = (
                ("initial", initial_checkpoint, initial_report),
                ("middle", middle_checkpoint, middle_report),
                ("final", final_checkpoint, final_report),
            )
        case malformed:
            raise TypeError(
                "unsupported evaluation-series checkpoint/report references "
                f"{malformed!r}"
            )
    expected_checkpoint_paths = tuple(
        checkpoint_directory / f"{name}.pt"
        for name in EVALUATION_SERIES_CHECKPOINT_NAMES
    )
    retained_checkpoint_paths = tuple(
        _reference_path(checkpoint_reference).resolve()
        for _name, checkpoint_reference, _report_reference in reference_pairs
    )
    retained_report_paths = tuple(
        _reference_path(report_reference).resolve()
        for _name, _checkpoint_reference, report_reference in reference_pairs
    )
    match (
        retained_checkpoint_paths == expected_checkpoint_paths,
        len(set(retained_report_paths)) == len(EVALUATION_SERIES_CHECKPOINT_NAMES),
    ):
        case True, True:
            pass
        case binding:
            raise ValueError(
                "evaluation series does not bind one distinct report to each "
                f"declared initial/middle/final checkpoint: {binding!r}; "
                f"expected={expected_checkpoint_paths!r}, "
                f"checkpoints={retained_checkpoint_paths!r}, "
                f"reports={retained_report_paths!r}"
            )
    bound = tuple(
        _bound_aggregate_report(report_reference, checkpoint_reference)
        for _name, checkpoint_reference, report_reference in reference_pairs
    )
    scopes = tuple(item[2] for item in bound)
    digests = tuple(item[3] for item in bound)
    source_memberships = tuple(item[4] for item in bound)
    match (
        scopes,
        len(set(digests)),
        len(set(source_memberships)),
    ):
        case (("single_source", "single_source", "single_source"), 1, 1):
            return bound
        case (("joint_source", "joint_source", "joint_source"), 1, 1):
            return bound
        case identity:
            raise ValueError(
                "initial/middle/final aggregate reports do not share one "
                f"checkpoint-bound training identity: {identity!r}"
            )


def task_basis_evaluation_series_scope(
    checkpoint_directory_reference: object,
    checkpoint_references: object,
    report_references: object,
) -> str:
    return _evaluation_series_bindings(
        checkpoint_directory_reference,
        checkpoint_references,
        report_references,
    )[0][2]


def tombstone_task_basis_matched_wallclock_relation(
    output_directory: str | Path,
) -> Path:
    path = Path(output_directory) / "matched_wallclock_relation.json"
    path.write_text(
        json.dumps(
            {
                "format": formats.TASK_BASIS_MATCHED_WALLCLOCK_RELATION_FORMAT,
                "status": "incomplete",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return path


def _training_seconds(report: Mapping[str, object]) -> float:
    return float(report["training_state"]["training_seconds"])


def _member_report(
    aggregate: Mapping[str, object],
    member_name: str,
) -> tuple[Path, Mapping[str, object]]:
    match aggregate:
        case {
            "format": formats.TASK_BASIS_EVALUATION_FORMAT,
            "checkpoint": str() as aggregate_checkpoint,
            "training_contract_sha256": str() as aggregate_digest,
            "training_state": Mapping() as aggregate_training_state,
            "resolved_training_contract": {
                "task_basis_source_members": Mapping() as source_members,
            } as aggregate_contract,
            "member_reports": Mapping() as member_reports,
        }:
            source_contract = source_members[member_name]
        case malformed:
            raise TypeError(f"unsupported aggregate evaluation report {malformed!r}")
    match task_basis_training_contract_sha256(aggregate_contract) == aggregate_digest:
        case True:
            path = _reference_path(str(member_reports[member_name]))
            report = _read_mapping(path)
        case False:
            raise ValueError(
                "aggregate evaluation training contract does not match its "
                f"retained digest {aggregate_digest!r}"
            )
    match report:
        case {
            "format": formats.TASK_BASIS_EVALUATION_FORMAT,
            "checkpoint": str() as member_checkpoint,
            "training_contract_sha256": str() as member_digest,
            "training_state": Mapping() as member_training_state,
            "source_member": str() as retained_member_name,
            "basis": str(),
            "source_contract": Mapping() as retained_source_contract,
            "source_identities": list(),
            "outputs": list(),
        }:
            pass
        case malformed:
            raise TypeError(
                f"unsupported member evaluation report {path}: {malformed!r}"
            )
    match (
        retained_member_name == member_name,
        member_checkpoint == aggregate_checkpoint,
        member_digest == aggregate_digest,
        dict(member_training_state) == dict(aggregate_training_state),
        dict(retained_source_contract) == dict(source_contract),
    ):
        case True, True, True, True, True:
            return path, report
        case provenance:
            raise ValueError(
                f"member report {path} does not share aggregate identity: "
                f"{provenance!r}; member={retained_member_name!r}, "
                f"expected={member_name!r}"
            )


def _policy_key(output: Mapping[str, object]) -> tuple[str, float, float]:
    return (
        str(output["policy"]),
        float(output["critical_epsilon"]),
        float(output["child_logit_tail_mass"]),
    )


def _policy_keys(report: Mapping[str, object]) -> tuple[tuple[str, float, float], ...]:
    return tuple(sorted(_policy_key(output) for output in report["outputs"]))


def _output_for_policy(
    report: Mapping[str, object],
    key: tuple[str, float, float],
) -> Mapping[str, object]:
    selected = []
    for output in report["outputs"]:
        match _policy_key(output) == key:
            case True:
                selected.append(output)
            case False:
                pass
    match tuple(selected):
        case (output,):
            return output
        case malformed:
            raise KeyError(f"policy coordinates are not unique: {key!r}: {malformed!r}")


def _table(
    output: Mapping[str, object],
    relation_name: str,
    table_name: str,
) -> Mapping[str, object]:
    selected = []
    for table in output[relation_name]["tables"]:
        match table["name"] == table_name:
            case True:
                selected.append(table)
            case False:
                pass
    match tuple(selected):
        case (table,):
            return table
        case malformed:
            raise KeyError(
                f"metric table is not unique: {relation_name}.{table_name}: "
                f"{malformed!r}"
            )


def _member_report_series(
    bindings: tuple[
        tuple[Path, Mapping[str, object], str, str, frozenset[str]],
        ...,
    ],
    member_name: str,
) -> tuple[tuple[Path, Mapping[str, object]], ...]:
    return tuple(
        _member_report(aggregate, member_name)
        for _path, aggregate, _scope, _digest, _members in bindings
    )


def _metric_distribution(
    report: Mapping[str, object],
    policy: tuple[str, float, float],
    relation_name: str,
    table_name: str,
    metric: str,
) -> Mapping[str, object]:
    output = _output_for_policy(report, policy)
    table = _table(output, relation_name, table_name)
    match table["distributions"][metric]:
        case {
            "count": int() as count,
            "undefined_count": int(),
            "mean": float() | int(),
            "variance": float() | int(),
            "minimum": float() | int(),
            "maximum": float() | int(),
            "values_retained": bool(),
            "values": list(),
        } as distribution:
            match count > 0:
                case True:
                    return distribution
                case False:
                    raise ValueError(
                        f"iso-wallclock metric {relation_name}.{table_name}."
                        f"{metric} has no finite population for {policy!r}"
                    )
        case malformed:
            raise TypeError(
                f"unsupported iso-wallclock distribution for "
                f"{relation_name}.{table_name}.{metric}: {malformed!r}"
            )


def _distribution_summary(
    distribution: Mapping[str, object],
) -> dict[str, object]:
    summary = {}
    for name, value in distribution.items():
        match str(name):
            case "values":
                pass
            case retained_name:
                summary[retained_name] = value
    return summary


def _distribution_schema_names(
    distribution: Mapping[str, object],
) -> tuple[str, ...]:
    names = []
    for name in distribution:
        match str(name):
            case "values":
                pass
            case retained_name:
                names.append(retained_name)
    return tuple(names)


def _matched_report_schema(
    report: Mapping[str, object],
) -> tuple[object, ...]:
    schema = []
    for policy in _policy_keys(report):
        output = _output_for_policy(report, policy)
        for relation_name, table_name, metric in _matched_metric_coordinates():
            relation = output[relation_name]
            table = _table(output, relation_name, table_name)
            distribution = _metric_distribution(
                report,
                policy,
                relation_name,
                table_name,
                metric,
            )
            schema.append(
                (
                    policy,
                    relation_name,
                    str(relation["basis"]),
                    table_name,
                    tuple(str(axis) for axis in table["axes"]),
                    bool(table["population_retained"]),
                    metric,
                    _distribution_schema_names(distribution),
                )
            )
    return tuple(schema)


def _validated_member_series_times(
    reports: tuple[tuple[Path, Mapping[str, object]], ...],
    member_name: str,
) -> tuple[float, float, float]:
    match reports:
        case ((_initial_path, initial), (_middle_path, middle), (_final_path, final)):
            times = (
                _training_seconds(initial),
                _training_seconds(middle),
                _training_seconds(final),
            )
            bases = (
                str(initial["basis"]),
                str(middle["basis"]),
                str(final["basis"]),
            )
            identities = (
                tuple(initial["source_identities"]),
                tuple(middle["source_identities"]),
                tuple(final["source_identities"]),
            )
            policies = (
                _policy_keys(initial),
                _policy_keys(middle),
                _policy_keys(final),
            )
            schemas = (
                _matched_report_schema(initial),
                _matched_report_schema(middle),
                _matched_report_schema(final),
            )
        case malformed:
            raise ValueError(
                f"iso-wallclock evidence for {member_name!r} is not an "
                f"initial/middle/final series: {malformed!r}"
            )
    match (
        times[0] >= 0.0,
        times[1] > times[0],
        times[2] > times[1],
        len(set(bases)) == 1,
        len(set(identities)) == 1,
        len(set(policies)) == 1,
        len(set(schemas)) == 1,
    ):
        case True, True, True, True, True, True, True:
            return times
        case malformed:
            raise ValueError(
                f"iso-wallclock series for {member_name!r} does not preserve "
                f"ordered time, basis, identities, and policies: {malformed!r}; "
                f"times={times!r}, bases={bases!r}"
            )


def _matched_metric_coordinates() -> tuple[tuple[str, str, str], ...]:
    return (
        *(
            ("task_relation", "document", metric)
            for metric in MATCHED_WALLCLOCK_TASK_DOCUMENT_METRICS
        ),
        (
            "task_relation",
            "coefficient_component_histogram",
            MATCHED_WALLCLOCK_HISTOGRAM_METRIC,
        ),
        *(
            ("coefficient_autoembedding_relation", "document", metric)
            for metric in MATCHED_WALLCLOCK_AUTOEMBEDDING_DOCUMENT_METRICS
        ),
    )


def _metric_mean(
    report: Mapping[str, object],
    policy: tuple[str, float, float],
    relation_name: str,
    table_name: str,
    metric: str,
) -> float:
    match _metric_distribution(
        report,
        policy,
        relation_name,
        table_name,
        metric,
    ):
        case {"mean": float() | int() as mean}:
            return float(mean)
        case malformed:
            raise TypeError(
                f"iso-wallclock metric {relation_name}.{table_name}.{metric} "
                f"has no scalar mean: {malformed!r}"
            )


def _piecewise_linear_value(
    times: tuple[float, float, float],
    values: tuple[float, float, float],
    coordinate: float,
) -> float:
    match coordinate <= times[1]:
        case True:
            left_time, right_time = times[0], times[1]
            left_value, right_value = values[0], values[1]
        case False:
            left_time, right_time = times[1], times[2]
            left_value, right_value = values[1], values[2]
    match right_time > left_time:
        case True:
            fraction = (coordinate - left_time) / (right_time - left_time)
            return left_value + fraction * (right_value - left_value)
        case False:
            return right_value


def _iso_wallclock_comparison_rows(
    joint_reports: tuple[tuple[Path, Mapping[str, object]], ...],
    standalone_reports: tuple[tuple[Path, Mapping[str, object]], ...],
    member_name: str,
) -> tuple[float, float, list[dict[str, object]]]:
    joint_times = _validated_member_series_times(joint_reports, member_name)
    standalone_times = _validated_member_series_times(
        standalone_reports,
        member_name,
    )
    match (
        _matched_report_schema(joint_reports[0][1])
        == _matched_report_schema(standalone_reports[0][1])
    ):
        case True:
            pass
        case False:
            raise ValueError(
                f"joint and standalone metric schemas differ for "
                f"{member_name!r}"
            )
    common_start = max(joint_times[0], standalone_times[0])
    common_end = min(joint_times[2], standalone_times[2])
    match common_end > common_start:
        case True:
            pass
        case False:
            raise ValueError(
                f"iso-wallclock trajectories for {member_name!r} have no "
                f"positive common interval: joint={joint_times!r}, "
                f"standalone={standalone_times!r}"
            )
    common_coordinates = tuple(
        sorted(
            set(
                max(common_start, min(common_end, coordinate))
                for coordinate in (
                    common_start,
                    *joint_times,
                    *standalone_times,
                    common_end,
                )
            )
        )
    )
    joint_mappings = tuple(report for _path, report in joint_reports)
    standalone_mappings = tuple(report for _path, report in standalone_reports)
    rows = []
    for policy in _policy_keys(joint_mappings[0]):
        for relation_name, table_name, metric in _matched_metric_coordinates():
            relation_bases = (
                str(
                    _output_for_policy(joint_mappings[0], policy)[
                        relation_name
                    ]["basis"]
                ),
                str(
                    _output_for_policy(standalone_mappings[0], policy)[
                        relation_name
                    ]["basis"]
                ),
            )
            match relation_bases[0] == relation_bases[1]:
                case True:
                    pass
                case False:
                    raise ValueError(
                        f"iso-wallclock {relation_name} basis differs for "
                        f"{member_name!r}: {relation_bases!r}"
                    )
            joint_values = tuple(
                _metric_mean(
                    report,
                    policy,
                    relation_name,
                    table_name,
                    metric,
                )
                for report in joint_mappings
            )
            standalone_values = tuple(
                _metric_mean(
                    report,
                    policy,
                    relation_name,
                    table_name,
                    metric,
                )
                for report in standalone_mappings
            )
            joint_distributions = tuple(
                _distribution_summary(
                    _metric_distribution(
                        report,
                        policy,
                        relation_name,
                        table_name,
                        metric,
                    )
                )
                for report in joint_mappings
            )
            standalone_distributions = tuple(
                _distribution_summary(
                    _metric_distribution(
                        report,
                        policy,
                        relation_name,
                        table_name,
                        metric,
                    )
                )
                for report in standalone_mappings
            )
            joint_common = tuple(
                _piecewise_linear_value(joint_times, joint_values, coordinate)
                for coordinate in common_coordinates
            )
            standalone_common = tuple(
                _piecewise_linear_value(
                    standalone_times,
                    standalone_values,
                    coordinate,
                )
                for coordinate in common_coordinates
            )
            rows.append(
                {
                    "policy": policy[0],
                    "critical_epsilon": policy[1],
                    "child_logit_tail_mass": policy[2],
                    "relation": relation_name,
                    "table": table_name,
                    "metric": metric,
                    "joint_observed_training_seconds": list(joint_times),
                    "joint_observed_mean": list(joint_values),
                    "joint_observed_distribution": list(
                        joint_distributions
                    ),
                    "standalone_observed_training_seconds": list(
                        standalone_times
                    ),
                    "standalone_observed_mean": list(standalone_values),
                    "standalone_observed_distribution": list(
                        standalone_distributions
                    ),
                    "common_training_seconds": list(common_coordinates),
                    "joint_interpolated_mean": list(joint_common),
                    "standalone_interpolated_mean": list(standalone_common),
                    "joint_minus_standalone_mean": [
                        joint_value - standalone_value
                        for joint_value, standalone_value in zip(
                            joint_common,
                            standalone_common,
                            strict=True,
                        )
                    ],
                }
            )
    return common_start, common_end, rows


def _iso_wallclock_training_contract(
    contract: Mapping[str, object],
) -> Mapping[str, object]:
    match contract:
        case {
            "maximum_training_seconds": float() | int(),
            **shared_contract,
        }:
            return shared_contract
        case malformed:
            raise TypeError(
                f"matched-wallclock training contract has no declared "
                f"duration: {malformed!r}"
            )


def _training_contract_duration(
    contract: Mapping[str, object],
) -> float:
    match contract:
        case {
            "training": {
                "maximum_training_seconds": float() | int() as seconds,
            }
        }:
            return float(seconds)
        case malformed:
            raise TypeError(
                f"training contract has no declared wallclock budget: "
                f"{malformed!r}"
            )


def _member_training_population(
    contract: Mapping[str, object],
    member_name: str,
) -> tuple[str, Mapping[str, object]]:
    match contract:
        case {
            "population": {
                "case": str() as population_case,
                "members": Mapping() as members,
            }
        }:
            match members[member_name]:
                case Mapping() as member:
                    return population_case, member
                case malformed:
                    raise TypeError(
                        f"training population for {member_name!r} is "
                        f"malformed: {malformed!r}"
                    )
        case malformed:
            raise TypeError(
                f"training contract has no member population: {malformed!r}"
            )


def _matched_member_contracts(
    joint_contract: Mapping[str, object],
    standalone_contract: Mapping[str, object],
    member_name: str,
) -> None:
    match joint_contract, standalone_contract:
        case (
            {
                "model": Mapping() as joint_model,
                "training": Mapping() as joint_training,
                "execution": Mapping() as joint_execution,
                "task_basis_source_members": Mapping() as joint_sources,
            },
            {
                "model": Mapping() as standalone_model,
                "training": Mapping() as standalone_training,
                "execution": Mapping() as standalone_execution,
                "task_basis_source_members": Mapping() as standalone_sources,
            },
        ):
            joint_population = _member_training_population(
                joint_contract,
                member_name,
            )
            standalone_population = _member_training_population(
                standalone_contract,
                member_name,
            )
        case malformed:
            raise TypeError(
                f"unsupported iso-wallclock contract pair for "
                f"{member_name!r}: {malformed!r}"
            )
    match (
        joint_model == standalone_model,
        _iso_wallclock_training_contract(joint_training)
        == _iso_wallclock_training_contract(standalone_training),
        joint_execution == standalone_execution,
        joint_sources[member_name] == standalone_sources[member_name],
        standalone_population == joint_population,
        tuple(str(name) for name in standalone_sources) == (member_name,),
    ):
        case True, True, True, True, True, True:
            return
        case compatibility:
            raise ValueError(
                f"standalone evidence for {member_name!r} is not an "
                f"iso-wallclock operand of the joint run: {compatibility!r}; "
                "model, training algebra, execution, selected source, and "
                "selected training population must agree"
            )


def _planned_evaluation_member(
    configuration: Mapping[str, object],
    member_name: str,
) -> tuple[tuple[int, ...], tuple[tuple[str, float, float], ...]]:
    match configuration:
        case {
            "population": {
                "evaluation": {"members": Mapping() as population_members},
            },
            "evaluation": {"members": Mapping() as evaluation_members},
        }:
            population = population_members[member_name]
            evaluation = evaluation_members[member_name]
        case malformed:
            raise TypeError(
                f"joint configuration has no evaluation operands for "
                f"{member_name!r}: {malformed!r}"
            )
    match population, evaluation:
        case (
            {"source_identities": list() as source_identities},
            {"policies": list() as policies},
        ):
            return (
                tuple(int(identity) for identity in source_identities),
                tuple(sorted(_policy_key(policy) for policy in policies)),
            )
        case malformed:
            raise TypeError(
                f"unsupported evaluation operands for {member_name!r}: "
                f"{malformed!r}"
            )


def _match_planned_member_evaluation(
    configuration: Mapping[str, object],
    evidence: StandaloneEvaluationSeries,
    member_name: str,
) -> None:
    planned_identities, planned_policies = _planned_evaluation_member(
        configuration,
        member_name,
    )
    retained = evidence.member_reports[0][1]
    match (
        tuple(int(value) for value in retained["source_identities"])
        == planned_identities,
        _policy_keys(retained) == planned_policies,
    ):
        case True, True:
            return
        case compatibility:
            raise ValueError(
                f"standalone evaluation population for {member_name!r} "
                f"differs from the planned joint evaluation: "
                f"{compatibility!r}"
            )


def _standalone_evaluation_series(
    member_name: str,
    planned_configuration: object,
    reference: object,
) -> StandaloneEvaluationSeries:
    match planned_configuration, reference:
        case str() as configuration_reference, str() as series_reference:
            configuration_path = _reference_path(
                configuration_reference
            ).resolve()
            series_path = _reference_path(series_reference)
            series = _read_mapping(series_path)
        case malformed:
            raise TypeError(
                f"unsupported standalone comparison operands for "
                f"{member_name!r}: {malformed!r}"
            )
    match series:
        case {
            "format": formats.TASK_BASIS_EVALUATION_SERIES_FORMAT,
            "status": "complete",
            "configuration": str() as retained_configuration,
            "checkpoint_directory": str() as checkpoint_directory,
            "maximum_training_seconds": float() | int() as declared_seconds,
            "evaluation_scope": "single_source",
            "checkpoints": Mapping() as checkpoints,
            "reports": Mapping() as reports,
        }:
            pass
        case malformed:
            raise TypeError(
                f"unsupported standalone evaluation series {series_path}: "
                f"{malformed!r}"
            )
    match _reference_path(retained_configuration).resolve() == configuration_path:
        case True:
            pass
        case False:
            raise ValueError(
                f"standalone series for {member_name!r} used configuration "
                f"{retained_configuration!r}, expected "
                f"{configuration_reference!r}"
            )
    bindings = _evaluation_series_bindings(
        checkpoint_directory,
        checkpoints,
        reports,
    )
    member_reports = _member_report_series(bindings, member_name)
    _validated_member_series_times(member_reports, member_name)
    match bindings[2][1]:
        case {"resolved_training_contract": Mapping() as training_contract}:
            pass
        case malformed:
            raise TypeError(
                f"standalone series for {member_name!r} has no retained "
                f"training contract: {malformed!r}"
            )
    match (
        float(declared_seconds)
        == _training_contract_duration(training_contract)
    ):
        case True:
            pass
        case False:
            raise ValueError(
                f"standalone evaluation manifest for {member_name!r} "
                "misstates its own configured wallclock budget"
            )
    match bindings[2]:
        case (
            _aggregate_path,
            _aggregate,
            "single_source",
            _digest,
            frozenset() as retained_members,
        ):
            pass
        case malformed:
            raise ValueError(
                f"standalone series for {member_name!r} is not bound to one "
                f"source member: {malformed!r}"
            )
    match retained_members == frozenset((member_name,)):
        case True:
            return StandaloneEvaluationSeries(
                configuration_path=configuration_path,
                series_path=series_path,
                declared_training_seconds=float(declared_seconds),
                bindings=bindings,
                member_reports=member_reports,
                training_contract=training_contract,
            )
        case False:
            raise ValueError(
                f"standalone series for {member_name!r} contains "
                f"{retained_members!r}"
            )


def _matched_wallclock_operands(
    evaluation: Mapping[str, object],
) -> MatchedWallclockOperands:
    match evaluation:
        case {
            "matched_wallclock": {
                "required_source_cases": Mapping() as required_cases,
                "standalone_configurations": Mapping() as configurations,
                "standalone_evaluation_series": Mapping() as references,
            }
        }:
            required_source_cases = frozenset(
                str(name) for name in required_cases
            )
        case malformed:
            raise TypeError(
                f"unsupported matched-wallclock configuration {malformed!r}"
            )
    match (
        len(required_source_cases),
        all(value is True for value in required_cases.values()),
        frozenset(str(name) for name in configurations)
        == required_source_cases,
        frozenset(str(name) for name in references).issubset(
            required_source_cases
        ),
    ):
        case 4, True, True, True:
            return MatchedWallclockOperands(
                required_source_cases,
                configurations,
                references,
            )
        case malformed:
            raise ValueError(
                "matched-wallclock operands do not declare four required "
                "source cases, one configuration per case, and only optional "
                f"references for those cases: {malformed!r}; "
                f"required={required_source_cases!r}, "
                f"configurations={tuple(configurations)!r}, "
                f"references={tuple(references)!r}"
            )


def _available_standalone_reference_members(
    operands: MatchedWallclockOperands,
) -> tuple[str, ...]:
    available = []
    for member_name in sorted(str(name) for name in operands.references):
        match operands.references[member_name]:
            case str():
                available.append(member_name)
            case malformed:
                raise TypeError(
                    f"standalone evaluation-series reference for "
                    f"{member_name!r} must be a repository path; absence is "
                    "represented by omitting the member: "
                    f"{malformed!r}"
                )
    return tuple(available)


def preflight_task_basis_matched_wallclock_configuration(
    configuration: Mapping[str, object],
) -> None:
    """Resolve every supplied comparison before loading a joint checkpoint."""

    match configuration:
        case {
            "task_basis_source_members": Mapping() as source_members,
            "evaluation": Mapping() as evaluation,
        }:
            member_names = frozenset(str(name) for name in source_members)
        case malformed:
            raise TypeError(
                f"unsupported task-basis evaluation configuration {malformed!r}"
            )
    match _evaluation_scope(member_names):
        case "single_source":
            return
        case "joint_source":
            operands = _matched_wallclock_operands(evaluation)
    match member_names == operands.required_source_cases:
        case True:
            pass
        case False:
            raise ValueError(
                "joint evaluation members differ from matched-wallclock "
                f"operands: members={member_names!r}, "
                f"operands={operands.required_source_cases!r}"
            )
    joint_contract = task_basis_training_contract(configuration)
    for member_name in _available_standalone_reference_members(operands):
        evidence = _standalone_evaluation_series(
            member_name,
            operands.configurations[member_name],
            operands.references[member_name],
        )
        _matched_member_contracts(
            joint_contract,
            evidence.training_contract,
            member_name,
        )
        _match_planned_member_evaluation(
            configuration,
            evidence,
            member_name,
        )


def _compare_member(
    member_name: str,
    joint_bindings: tuple[
        tuple[Path, Mapping[str, object], str, str, frozenset[str]],
        ...,
    ],
    planned_configuration: object,
    reference: object,
    joint_declared_training_seconds: float,
) -> dict[str, object]:
    joint_reports = _member_report_series(joint_bindings, member_name)
    match joint_bindings, joint_reports:
        case (
            (_initial_binding, _middle_binding, final_binding),
            (_initial_report, _middle_report, (_joint_path, joint)),
        ):
            joint_aggregate = final_binding[1]
        case malformed:
            raise ValueError(
                f"joint iso-wallclock evidence for {member_name!r} is not an "
                f"initial/middle/final series: {malformed!r}"
            )
    standalone_evidence = _standalone_evaluation_series(
        member_name,
        planned_configuration,
        reference,
    )
    standalone_bindings = standalone_evidence.bindings
    (
        _standalone_aggregate_path,
        standalone_aggregate,
        standalone_scope,
        _standalone_digest,
        standalone_source_members,
    ) = standalone_bindings[2]
    standalone_member_reports = standalone_evidence.member_reports
    match standalone_member_reports:
        case (
            _initial_standalone_report,
            _middle_standalone_report,
            (_standalone_path, standalone),
        ):
            pass
        case malformed:
            raise ValueError(
                f"standalone iso-wallclock evidence for {member_name!r} is "
                f"not an initial/middle/final series: {malformed!r}"
            )
    match standalone_aggregate:
        case {
            "evaluation_scope": "single_source",
            "source_member_names": [str() as standalone_member_name],
            "resolved_training_contract": Mapping() as standalone_contract,
        }:
            pass
        case malformed:
            raise ValueError(
                f"standalone evidence for {member_name!r} is not a one-source "
                f"aggregate: {malformed!r}"
            )
    match joint_aggregate:
        case {"resolved_training_contract": Mapping() as joint_contract}:
            _matched_member_contracts(
                joint_contract,
                standalone_contract,
                member_name,
            )
        case malformed:
            raise TypeError(
                f"joint evidence has no training contract: {malformed!r}"
            )
    match (
        standalone_scope == "single_source",
        standalone_member_name == member_name,
        standalone_source_members == (member_name,),
        joint_aggregate["checkpoint"] == standalone_aggregate["checkpoint"],
        joint_aggregate["training_contract_sha256"]
        == standalone_aggregate["training_contract_sha256"],
    ):
        case True, True, True, False, False:
            pass
        case provenance:
            raise ValueError(
                f"standalone evidence for {member_name!r} is not independent "
                f"of the joint checkpoint: {provenance!r}"
            )
    match (joint["basis"], standalone["basis"]):
        case (str() as joint_basis, str() as standalone_basis):
            match joint_basis == standalone_basis:
                case True:
                    pass
                case False:
                    raise ValueError(
                        f"standalone basis for {member_name!r} is "
                        f"{standalone_basis!r}, joint basis is {joint_basis!r}"
                    )
        case malformed:
            raise TypeError(
                f"unsupported basis pair for {member_name!r}: {malformed!r}"
            )
    match joint["source_contract"] == standalone["source_contract"]:
        case True:
            pass
        case False:
            raise ValueError(
                f"standalone source contract for {member_name!r} does not "
                "match the joint source contract"
            )
    match tuple(joint["source_identities"]) == tuple(
        standalone["source_identities"]
    ):
        case True:
            pass
        case False:
            raise ValueError(
                f"standalone identities for {member_name!r} do not match the "
                "joint evaluation population"
            )
    match _policy_keys(joint) == _policy_keys(standalone):
        case True:
            pass
        case False:
            raise ValueError(
                f"standalone policies for {member_name!r} do not match the "
                "joint evaluation coordinates"
            )
    common_start, common_end, comparisons = _iso_wallclock_comparison_rows(
        joint_reports,
        standalone_member_reports,
        member_name,
    )
    return {
        "status": "compared",
        "comparison_domain": "intersection_of_realized_training_time",
        "interpolation": (
            "piecewise_linear_between_initial_middle_final_evaluation_means"
        ),
        "common_training_seconds": {
            "start": common_start,
            "end": common_end,
        },
        "joint_reports": [
            repository_reference(path) for path, _report in joint_reports
        ],
        "standalone_configuration": repository_reference(
            standalone_evidence.configuration_path
        ),
        "standalone_evaluation_series": repository_reference(
            standalone_evidence.series_path
        ),
        "standalone_reports": [
            repository_reference(path)
            for path, _report in standalone_member_reports
        ],
        "joint_declared_training_seconds": joint_declared_training_seconds,
        "standalone_declared_training_seconds": (
            standalone_evidence.declared_training_seconds
        ),
        "joint_realized_training_seconds": _training_seconds(joint),
        "standalone_realized_training_seconds": _training_seconds(standalone),
        "source_identities": list(joint["source_identities"]),
        "comparisons": comparisons,
    }


def _member_trajectory_policy(
    presentation: Mapping[str, object],
    member_name: str,
) -> tuple[str, float, float]:
    match presentation:
        case {"members": Mapping() as members}:
            member = members[member_name]
        case malformed:
            raise TypeError(
                f"presentation has no member policies: {malformed!r}"
            )
    match member:
        case {"training_trajectory_policy": Mapping() as policy}:
            return _policy_key(policy)
        case malformed:
            raise TypeError(
                f"presentation for {member_name!r} has no trajectory "
                f"policy: {malformed!r}"
            )


def _observations_in_common_time(
    times: object,
    values: object,
    common_start: float,
    common_end: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    retained_times = []
    retained_values = []
    for time_value, metric_value in zip(times, values, strict=True):
        coordinate = float(time_value)
        match common_start <= coordinate <= common_end:
            case True:
                retained_times.append(coordinate)
                retained_values.append(float(metric_value))
            case False:
                pass
    return tuple(retained_times), tuple(retained_values)


def _matched_wallclock_figure_series(
    member_name: str,
    member_relation: Mapping[str, object],
    presentation: Mapping[str, object],
) -> tuple[MetricComparisonSeries, ...]:
    policy = _member_trajectory_policy(presentation, member_name)
    selected = []
    for comparison in member_relation["comparisons"]:
        match (
            str(comparison["policy"]),
            float(comparison["critical_epsilon"]),
            float(comparison["child_logit_tail_mass"]),
        ) == policy:
            case True:
                common_times = tuple(
                    float(value)
                    for value in comparison["common_training_seconds"]
                )
                common_start = common_times[0]
                common_end = common_times[-1]
                joint_observed = _observations_in_common_time(
                    comparison["joint_observed_training_seconds"],
                    comparison["joint_observed_mean"],
                    common_start,
                    common_end,
                )
                standalone_observed = _observations_in_common_time(
                    comparison["standalone_observed_training_seconds"],
                    comparison["standalone_observed_mean"],
                    common_start,
                    common_end,
                )
                selected.append(
                    MetricComparisonSeries(
                        title=(
                            f"{comparison['table']} | "
                            f"{comparison['metric']}"
                        ),
                        x_label="shared training seconds",
                        x_values=common_times,
                        primary_values=tuple(
                            float(value)
                            for value in comparison[
                                "joint_interpolated_mean"
                            ]
                        ),
                        reference_values=tuple(
                            float(value)
                            for value in comparison[
                                "standalone_interpolated_mean"
                            ]
                        ),
                        primary_observed_x=joint_observed[0],
                        primary_observed_values=joint_observed[1],
                        reference_observed_x=standalone_observed[0],
                        reference_observed_values=standalone_observed[1],
                        primary_label="joint",
                        reference_label="single-source",
                    )
                )
            case False:
                pass
    match tuple(selected):
        case ():
            raise ValueError(
                f"no matched-wallclock comparisons use the presentation "
                f"policy for {member_name!r}: {policy!r}"
            )
        case retained:
            return retained


def _write_matched_wallclock_figure(
    output_directory: str | Path,
    member_name: str,
    member_relation: Mapping[str, object],
    presentation: Mapping[str, object],
) -> Path:
    match presentation:
        case {"metric_figures": Mapping() as layout_values}:
            base_layout = metric_figure_layout_from_mapping(layout_values)
        case malformed:
            raise TypeError(
                f"presentation has no metric-figure layout: {malformed!r}"
            )
    panels = _matched_wallclock_figure_series(
        member_name,
        member_relation,
        presentation,
    )
    layout = MetricFigureLayout(
        columns=base_layout.columns,
        rows=(len(panels) + base_layout.columns - 1) // base_layout.columns,
        panel_width=base_layout.panel_width,
        panel_height=base_layout.panel_height,
    )
    return write_metric_comparison_grid(
        Path(output_directory) / f"matched_wallclock_{member_name}.png",
        panels,
        layout,
        heading=(
            f"{member_name} joint vs single-source | "
            "observed knots and shared-time transport"
        ),
    )


def write_task_basis_matched_wallclock_relation(
    joint_checkpoint_directory: str | Path,
    joint_checkpoint_references: Mapping[str, object],
    joint_report_references: Mapping[str, object],
    output_directory: str | Path,
    evaluation: Mapping[str, object],
    presentation: Mapping[str, object],
    declared_training_seconds: float,
) -> Path | None:
    """Retain complete comparisons, or no relation while evidence is absent."""

    operands = _matched_wallclock_operands(evaluation)
    available_reference_members = frozenset(
        _available_standalone_reference_members(operands)
    )
    match available_reference_members == operands.required_source_cases:
        case True:
            pass
        case False:
            return None
    path = tombstone_task_basis_matched_wallclock_relation(output_directory)
    joint_bindings = _evaluation_series_bindings(
        str(joint_checkpoint_directory),
        joint_checkpoint_references,
        joint_report_references,
    )
    required_source_cases = operands.required_source_cases
    configurations = operands.configurations
    references = operands.references
    (
        joint_aggregate_path,
        joint_aggregate,
        joint_scope,
        _joint_digest,
        joint_source_members,
    ) = joint_bindings[2]
    match joint_scope:
        case "joint_source":
            pass
        case malformed:
            raise ValueError(
                f"matched-wallclock comparison requires a joint series, got "
                f"{malformed!r}"
            )
    match joint_source_members == required_source_cases:
        case True:
            pass
        case False:
            raise ValueError(
                "checkpoint-bound joint source membership does not equal the "
                f"required four members: checkpoint={joint_source_members!r}, "
                f"required={required_source_cases!r}"
            )
    match joint_aggregate:
        case {
            "evaluation_scope": "joint_source",
            "source_member_names": list() as aggregate_member_names,
            "resolved_training_contract": {
                "task_basis_source_members": Mapping() as retained_sources,
            } as joint_contract,
            "member_reports": Mapping() as member_reports,
        }:
            pass
        case malformed:
            raise TypeError(
                f"matched-wallclock comparison requires a joint report: {malformed!r}"
            )
    declared_members = frozenset(str(name) for name in member_reports)
    aggregate_members = frozenset(
        str(name) for name in aggregate_member_names
    )
    retained_source_members = frozenset(
        str(name) for name in retained_sources
    )
    match (
        declared_members == required_source_cases,
        aggregate_members == required_source_cases,
        retained_source_members == required_source_cases,
    ):
        case True, True, True:
            pass
        case membership:
            raise ValueError(
                "matched-wallclock member declarations do not equal the "
                f"required joint source membership: {membership!r}; "
                f"required={required_source_cases!r}, "
                f"reports={declared_members!r}, "
                f"aggregate={aggregate_members!r}, "
                f"checkpoint={retained_source_members!r}"
            )
    match (
        float(declared_training_seconds)
        == _training_contract_duration(joint_contract)
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "joint evaluation writer argument misstates the configured "
                "wallclock budget retained by the checkpoint series"
            )
    compared_members = {}
    matched_figures = []
    for member_name in member_reports:
        name = str(member_name)
        compared = _compare_member(
            name,
            joint_bindings,
            configurations[member_name],
            references[member_name],
            declared_training_seconds,
        )
        figure = _write_matched_wallclock_figure(
            output_directory,
            name,
            compared,
            presentation,
        )
        compared_members[name] = compared | {
            "figure": repository_reference(figure),
        }
        matched_figures.append(repository_reference(figure))
    relation = {
        "format": formats.TASK_BASIS_MATCHED_WALLCLOCK_RELATION_FORMAT,
        "status": "complete",
        "joint_final_aggregate_report": repository_reference(
            joint_aggregate_path
        ),
        "joint_declared_training_seconds": declared_training_seconds,
        "iso_wallclock_semantics": (
            "pairwise_intersection_of_realized_training_time_trajectories"
        ),
        "aggregation": (
            "per_source_population_mean_trajectory_transport_without_"
            "cross_source_reduction"
        ),
        "primary_metric_tables": {
            "task_relation.document": list(
                MATCHED_WALLCLOCK_TASK_DOCUMENT_METRICS
            ),
            "task_relation.coefficient_component_histogram": [
                MATCHED_WALLCLOCK_HISTOGRAM_METRIC
            ],
            "coefficient_autoembedding_relation.document": list(
                MATCHED_WALLCLOCK_AUTOEMBEDDING_DOCUMENT_METRICS
            ),
        },
        "figures": matched_figures,
        "members": compared_members,
    }
    pending = path.with_name(f"{path.name}.pending")
    pending.write_text(json.dumps(relation, indent=2, sort_keys=True) + "\n")
    pending.replace(path)
    return path


__all__ = [
    "EVALUATION_SERIES_CHECKPOINT_NAMES",
    "MATCHED_WALLCLOCK_AUTOEMBEDDING_DOCUMENT_METRICS",
    "MATCHED_WALLCLOCK_HISTOGRAM_METRIC",
    "MATCHED_WALLCLOCK_TASK_DOCUMENT_METRICS",
    "preflight_task_basis_matched_wallclock_configuration",
    "task_basis_evaluation_series_scope",
    "tombstone_task_basis_matched_wallclock_relation",
    "write_task_basis_matched_wallclock_relation",
]
