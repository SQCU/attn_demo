"""Static per-source comparison against declared standalone run evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

from codec.repository_paths import repository_reference
from codec import task_basis_formats as formats
from codec.task_basis_experiment import task_basis_training_contract_sha256


ROOT = Path(__file__).resolve().parents[1]
MATCHED_WALLCLOCK_DOCUMENT_METRICS = (
    "selected_autoencoding_coefficient_mse",
    "total_coefficient_mse",
    "reconstruction_coefficient_rows",
    "support_recall",
    "support_precision",
)
MATCHED_WALLCLOCK_HISTOGRAM_METRIC = "coefficient_histogram_kl"
MATCHED_WALLCLOCK_RELATIONS = (
    "task_relation",
    "coefficient_autoembedding_relation",
)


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


def _training_seconds(report: Mapping[str, object]) -> float:
    return float(report["training_state"]["training_seconds"])


def _report_pair_training_seconds(
    item: tuple[Path, Mapping[str, object]],
) -> float:
    return _training_seconds(item[1])


def _final_aggregate_report(
    references: Sequence[str | Path],
) -> tuple[Path, Mapping[str, object]]:
    reports = tuple(
        (_reference_path(reference), _read_mapping(reference))
        for reference in references
    )
    match reports:
        case ():
            raise ValueError("matched-wallclock comparison requires retained reports")
        case _:
            return max(reports, key=_report_pair_training_seconds)


def _member_report(
    aggregate: Mapping[str, object],
    member_name: str,
) -> tuple[Path, Mapping[str, object]]:
    match aggregate:
        case {
            "format": formats.TASK_BASIS_EVALUATION_FORMAT,
            "checkpoint": str() as aggregate_checkpoint,
            "training_contract_sha256": str() as aggregate_digest,
            "resolved_training_contract": Mapping() as aggregate_contract,
            "member_reports": Mapping() as member_reports,
        }:
            pass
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
            "source_member": str() as retained_member_name,
            "basis": str(),
            "source_contract": Mapping(),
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
    ):
        case True, True, True:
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


def _matched_relation_rows(
    key: tuple[str, float, float],
    relation_name: str,
    joint_output: Mapping[str, object],
    standalone_output: Mapping[str, object],
) -> list[dict[str, object]]:
    rows = []
    match (
        joint_output[relation_name]["basis"],
        standalone_output[relation_name]["basis"],
    ):
        case (str() as joint_basis, str() as standalone_basis):
            match joint_basis == standalone_basis:
                case True:
                    pass
                case False:
                    raise ValueError(
                        f"standalone {relation_name} {standalone_basis!r} "
                        f"does not match joint relation {joint_basis!r}"
                    )
        case malformed:
            raise TypeError(
                f"unsupported {relation_name} basis pair {malformed!r}"
            )
    joint_table = _table(joint_output, relation_name, "document")
    standalone_table = _table(
        standalone_output,
        relation_name,
        "document",
    )
    for metric in MATCHED_WALLCLOCK_DOCUMENT_METRICS:
        rows.append(
            _comparison_row(
                key,
                relation_name,
                "document",
                metric,
                joint_table,
                standalone_table,
            )
        )
    joint_histogram = _table(
        joint_output,
        relation_name,
        "coefficient_component_histogram",
    )
    standalone_histogram = _table(
        standalone_output,
        relation_name,
        "coefficient_component_histogram",
    )
    rows.append(
        _comparison_row(
            key,
            relation_name,
            "coefficient_component_histogram",
            MATCHED_WALLCLOCK_HISTOGRAM_METRIC,
            joint_histogram,
            standalone_histogram,
        )
    )
    return rows


def _matched_policy_rows(
    joint: Mapping[str, object],
    standalone: Mapping[str, object],
) -> list[dict[str, object]]:
    rows = []
    for key in _policy_keys(joint):
        joint_output = _output_for_policy(joint, key)
        standalone_output = _output_for_policy(standalone, key)
        for relation_name in MATCHED_WALLCLOCK_RELATIONS:
            rows.extend(
                _matched_relation_rows(
                    key,
                    relation_name,
                    joint_output,
                    standalone_output,
                )
            )
    return rows


def _comparison_row(
    key: tuple[str, float, float],
    relation_name: str,
    table_name: str,
    metric: str,
    joint_table: Mapping[str, object],
    standalone_table: Mapping[str, object],
) -> dict[str, object]:
    joint_distribution = joint_table["distributions"][metric]
    standalone_distribution = standalone_table["distributions"][metric]
    return {
        "policy": key[0],
        "critical_epsilon": key[1],
        "child_logit_tail_mass": key[2],
        "relation": relation_name,
        "table": table_name,
        "metric": metric,
        "joint": joint_distribution,
        "standalone": standalone_distribution,
        "joint_minus_standalone_mean": (
            float(joint_distribution["mean"])
            - float(standalone_distribution["mean"])
        ),
    }


def _compare_member(
    member_name: str,
    joint_aggregate: Mapping[str, object],
    planned_configuration: object,
    reference: object,
    declared_training_seconds: float,
) -> dict[str, object]:
    joint_path, joint = _member_report(joint_aggregate, member_name)
    match planned_configuration:
        case str() as configuration_reference:
            configuration_path = _reference_path(configuration_reference).resolve()
        case malformed:
            raise TypeError(
                f"unsupported standalone configuration for {member_name!r}: "
                f"{malformed!r}"
            )
    match reference:
        case str() as series_reference:
            series_path = _reference_path(series_reference)
            series = _read_mapping(series_path)
        case malformed:
            raise TypeError(
                f"unsupported standalone reference for {member_name!r}: "
                f"{malformed!r}"
            )
    match series:
        case {
            "format": formats.TASK_BASIS_EVALUATION_SERIES_FORMAT,
            "status": "complete",
            "configuration": str() as retained_configuration,
            "maximum_training_seconds": float() | int() as standalone_budget,
            "reports": list() as standalone_reports,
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
    match float(standalone_budget) == declared_training_seconds:
        case True:
            pass
        case False:
            raise ValueError(
                f"standalone wallclock budget for {member_name!r} is "
                f"{standalone_budget}, joint budget is {declared_training_seconds}"
            )
    standalone_aggregate_path, standalone_aggregate = _final_aggregate_report(
        tuple(str(reference) for reference in standalone_reports)
    )
    match standalone_aggregate:
        case {
            "evaluation_scope": "single_source",
            "source_member_names": [str() as standalone_member_name],
            "resolved_training_contract": {
                "execution": Mapping() as standalone_execution,
            },
        }:
            pass
        case malformed:
            raise ValueError(
                f"standalone evidence for {member_name!r} is not a one-source "
                f"aggregate: {malformed!r}"
            )
    match (
        standalone_member_name == member_name,
        joint_aggregate["checkpoint"] == standalone_aggregate["checkpoint"],
        joint_aggregate["training_contract_sha256"]
        == standalone_aggregate["training_contract_sha256"],
    ):
        case True, False, False:
            pass
        case provenance:
            raise ValueError(
                f"standalone evidence for {member_name!r} is not independent "
                f"of the joint checkpoint: {provenance!r}"
            )
    match (
        joint_aggregate["model_contract"],
        standalone_aggregate["model_contract"],
    ):
        case (Mapping() as joint_model, Mapping() as standalone_model):
            match joint_model == standalone_model:
                case True:
                    pass
                case False:
                    raise ValueError(
                        f"standalone model contract for {member_name!r} does "
                        "not match the joint model contract"
                    )
        case malformed:
            raise TypeError(
                f"unsupported model contract pair for {member_name!r}: "
                f"{malformed!r}"
            )
    match (
        joint_aggregate["training_contract"],
        standalone_aggregate["training_contract"],
    ):
        case (Mapping() as joint_training, Mapping() as standalone_training):
            match joint_training == standalone_training:
                case True:
                    pass
                case False:
                    raise ValueError(
                        f"standalone training contract for {member_name!r} "
                        "does not match the joint training contract"
                    )
        case malformed:
            raise TypeError(
                f"unsupported training contract pair for {member_name!r}: "
                f"{malformed!r}"
            )
    match joint_aggregate["resolved_training_contract"]:
        case {"execution": Mapping() as joint_execution}:
            pass
        case malformed:
            raise TypeError(
                f"unsupported joint execution contract {malformed!r}"
            )
    match joint_execution == standalone_execution:
        case True:
            pass
        case False:
            raise ValueError(
                f"standalone execution contract for {member_name!r} does not "
                "match the joint execution contract"
            )
    standalone_path, standalone = _member_report(
        standalone_aggregate,
        member_name,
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
    return {
        "status": "compared",
        "joint_final_report": repository_reference(joint_path),
        "standalone_configuration": repository_reference(configuration_path),
        "standalone_evaluation_series": repository_reference(series_path),
        "standalone_final_aggregate_report": repository_reference(
            standalone_aggregate_path
        ),
        "standalone_final_report": repository_reference(standalone_path),
        "declared_training_seconds": declared_training_seconds,
        "joint_training_seconds": _training_seconds(joint),
        "standalone_training_seconds": _training_seconds(standalone),
        "realized_training_seconds_difference": (
            _training_seconds(joint) - _training_seconds(standalone)
        ),
        "source_identities": list(joint["source_identities"]),
        "comparisons": _matched_policy_rows(joint, standalone),
    }


def write_task_basis_matched_wallclock_relation(
    joint_report_paths: Sequence[str | Path],
    output_directory: str | Path,
    evaluation: Mapping[str, object],
    declared_training_seconds: float,
) -> Path:
    """Retain honest per-source comparisons without entering the objective."""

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
    match evaluation:
        case {
            "matched_wallclock": {
                "required_joint_members": list() as required_joint_members,
                "standalone_configurations": Mapping() as configurations,
                "standalone_evaluation_series": Mapping() as references,
            }
        }:
            pass
        case malformed:
            raise TypeError(
                f"unsupported matched-wallclock configuration {malformed!r}"
            )
    joint_aggregate_path, joint_aggregate = _final_aggregate_report(
        joint_report_paths
    )
    match joint_aggregate:
        case {
            "evaluation_scope": "joint_source",
            "source_member_names": list() as aggregate_member_names,
            "resolved_training_contract": {
                "task_basis_source_members": Mapping() as retained_sources,
            },
            "member_reports": Mapping() as member_reports,
        }:
            pass
        case malformed:
            raise TypeError(
                f"matched-wallclock comparison requires a joint report: {malformed!r}"
            )
    required_members = tuple(sorted(str(name) for name in required_joint_members))
    declared_members = tuple(sorted(str(name) for name in member_reports))
    aggregate_members = tuple(sorted(str(name) for name in aggregate_member_names))
    retained_source_members = tuple(sorted(str(name) for name in retained_sources))
    configuration_members = tuple(sorted(str(name) for name in configurations))
    reference_members = tuple(sorted(str(name) for name in references))
    match (
        declared_members == required_members,
        aggregate_members == required_members,
        retained_source_members == required_members,
        configuration_members == required_members,
        reference_members == required_members,
    ):
        case True, True, True, True, True:
            pass
        case membership:
            raise ValueError(
                "matched-wallclock member declarations do not equal the "
                f"required joint source membership: {membership!r}; "
                f"required={required_members!r}, reports={declared_members!r}, "
                f"aggregate={aggregate_members!r}, "
                f"checkpoint={retained_source_members!r}, "
                f"configurations={configuration_members!r}, "
                f"references={reference_members!r}"
            )
    missing_reference_names = []
    for member_name in declared_members:
        match references[member_name]:
            case None:
                missing_reference_names.append(member_name)
            case str():
                pass
            case malformed:
                raise TypeError(
                    f"unsupported standalone evaluation reference for "
                    f"{member_name!r}: {malformed!r}"
                )
    match tuple(missing_reference_names):
        case ():
            pass
        case missing:
            raise ValueError(
                "matched-wallclock acceptance is incomplete; run and retain "
                f"the standalone evaluation series for {missing!r} before "
                "publishing the joint evaluation series"
            )
    relation = {
        "format": formats.TASK_BASIS_MATCHED_WALLCLOCK_RELATION_FORMAT,
        "status": "complete",
        "joint_final_aggregate_report": repository_reference(
            joint_aggregate_path
        ),
        "declared_training_seconds": declared_training_seconds,
        "aggregation": "none_per_source_raw_task_relation",
        "primary_metric_tables": {
            "task_relation.document": list(
                MATCHED_WALLCLOCK_DOCUMENT_METRICS
            ),
            "task_relation.coefficient_component_histogram": [
                MATCHED_WALLCLOCK_HISTOGRAM_METRIC
            ],
            "coefficient_autoembedding_relation.document": list(
                MATCHED_WALLCLOCK_DOCUMENT_METRICS
            ),
            (
                "coefficient_autoembedding_relation."
                "coefficient_component_histogram"
            ): [MATCHED_WALLCLOCK_HISTOGRAM_METRIC],
        },
        "members": {
            str(member_name): _compare_member(
                str(member_name),
                joint_aggregate,
                configurations[member_name],
                references[member_name],
                declared_training_seconds,
            )
            for member_name in member_reports
        },
    }
    pending = path.with_name(f"{path.name}.pending")
    pending.write_text(json.dumps(relation, indent=2, sort_keys=True) + "\n")
    pending.replace(path)
    return path


__all__ = [
    "MATCHED_WALLCLOCK_DOCUMENT_METRICS",
    "MATCHED_WALLCLOCK_HISTOGRAM_METRIC",
    "MATCHED_WALLCLOCK_RELATIONS",
    "write_task_basis_matched_wallclock_relation",
]
