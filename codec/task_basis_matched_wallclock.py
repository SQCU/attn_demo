"""Static per-source comparison against declared standalone run evidence."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path

from codec.repository_paths import repository_reference
from codec import task_basis_formats as formats
from codec.task_basis_experiment import task_basis_training_contract_sha256


ROOT = Path(__file__).resolve().parents[1]
EVALUATION_SERIES_CHECKPOINT_NAMES = ("initial", "middle", "final")
MATCHED_WALLCLOCK_TASK_DOCUMENT_METRICS = (
    "conditioning_reconstruction_coefficient_mse",
    "total_coefficient_mse",
    "reconstruction_coefficient_rows",
    "support_recall",
    "support_precision",
)
MATCHED_WALLCLOCK_AUTOEMBEDDING_DOCUMENT_METRICS = (
    "selected_autoembedding_coefficient_mse",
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


def _evaluation_scope(source_member_names: tuple[str, ...]) -> str:
    match source_member_names:
        case (_single_member,):
            return "single_source"
        case (_first_member, _second_member, *_remaining_members):
            return "joint_source"
        case ():
            raise ValueError("evaluation report has no checkpoint-bound sources")


def _bound_aggregate_report(
    report_reference: str | Path,
    checkpoint_reference: str | Path,
) -> tuple[
    Path,
    Mapping[str, object],
    str,
    str,
    tuple[str, ...],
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
            source_member_names = tuple(
                str(name) for name in retained_source_members
            )
        case malformed:
            raise TypeError(
                f"aggregate evaluation report {path} has no checkpoint-bound "
                f"source membership: {malformed!r}"
            )
    derived_scope = _evaluation_scope(source_member_names)
    report_member_names = tuple(str(name) for name in retained_member_names)
    member_report_names = tuple(str(name) for name in retained_member_reports)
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
        tuple[str, ...],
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
    match relation_name:
        case "task_relation":
            document_metrics = MATCHED_WALLCLOCK_TASK_DOCUMENT_METRICS
        case "coefficient_autoembedding_relation":
            document_metrics = (
                MATCHED_WALLCLOCK_AUTOEMBEDDING_DOCUMENT_METRICS
            )
        case unsupported:
            raise TypeError(
                f"unsupported matched-wallclock relation {unsupported!r}"
            )
    for metric in document_metrics:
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
    match relation_name:
        case "task_relation":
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
        case "coefficient_autoembedding_relation":
            pass
        case unsupported:
            raise TypeError(
                f"unsupported matched-wallclock relation {unsupported!r}"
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
            "checkpoint_directory": str() as standalone_checkpoint_directory,
            "maximum_training_seconds": float() | int() as standalone_budget,
            "evaluation_scope": str() as retained_series_scope,
            "checkpoints": Mapping() as standalone_checkpoints,
            "reports": Mapping() as standalone_reports,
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
    standalone_bindings = _evaluation_series_bindings(
        standalone_checkpoint_directory,
        standalone_checkpoints,
        standalone_reports,
    )
    (
        standalone_aggregate_path,
        standalone_aggregate,
        standalone_scope,
        _standalone_digest,
        standalone_source_members,
    ) = standalone_bindings[2]
    match standalone_aggregate:
        case {
            "evaluation_scope": "single_source",
            "source_member_names": [str() as standalone_member_name],
            "resolved_training_contract": {
                "execution": Mapping() as standalone_execution,
                "task_basis_source_members": Mapping(),
            },
        }:
            pass
        case malformed:
            raise ValueError(
                f"standalone evidence for {member_name!r} is not a one-source "
                f"aggregate: {malformed!r}"
            )
    match (
        retained_series_scope == standalone_scope,
        standalone_scope == "single_source",
        standalone_member_name == member_name,
        standalone_source_members == (member_name,),
        joint_aggregate["checkpoint"] == standalone_aggregate["checkpoint"],
        joint_aggregate["training_contract_sha256"]
        == standalone_aggregate["training_contract_sha256"],
    ):
        case True, True, True, True, False, False:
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
    joint_checkpoint_directory: str | Path,
    joint_checkpoint_references: Mapping[str, object],
    joint_report_references: Mapping[str, object],
    output_directory: str | Path,
    evaluation: Mapping[str, object],
    declared_training_seconds: float,
) -> Path:
    """Retain honest per-source comparisons without entering the objective."""

    path = tombstone_task_basis_matched_wallclock_relation(output_directory)
    joint_bindings = _evaluation_series_bindings(
        str(joint_checkpoint_directory),
        joint_checkpoint_references,
        joint_report_references,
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
    match required_joint_members:
        case [
            str() as first_required_member,
            str() as second_required_member,
            str() as third_required_member,
            str() as fourth_required_member,
        ]:
            required_members = (
                first_required_member,
                second_required_member,
                third_required_member,
                fourth_required_member,
            )
        case malformed:
            raise ValueError(
                "matched-wallclock acceptance requires exactly four declared "
                f"joint source members, got {malformed!r}"
            )
    match tuple(bool(name) for name in required_members):
        case True, True, True, True:
            pass
        case emptiness:
            raise ValueError(
                "matched-wallclock acceptance requires four nonempty source "
                f"member names, got {emptiness!r}"
            )
    match joint_source_members == required_members:
        case True:
            pass
        case False:
            raise ValueError(
                "checkpoint-bound joint source membership does not equal the "
                f"required four members: checkpoint={joint_source_members!r}, "
                f"required={required_members!r}"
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
    declared_members = tuple(str(name) for name in member_reports)
    aggregate_members = tuple(str(name) for name in aggregate_member_names)
    retained_source_members = tuple(str(name) for name in retained_sources)
    configuration_members = tuple(str(name) for name in configurations)
    reference_members = tuple(str(name) for name in references)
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
                MATCHED_WALLCLOCK_TASK_DOCUMENT_METRICS
            ),
            "task_relation.coefficient_component_histogram": [
                MATCHED_WALLCLOCK_HISTOGRAM_METRIC
            ],
            "coefficient_autoembedding_relation.document": list(
                MATCHED_WALLCLOCK_AUTOEMBEDDING_DOCUMENT_METRICS
            ),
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
    "EVALUATION_SERIES_CHECKPOINT_NAMES",
    "MATCHED_WALLCLOCK_AUTOEMBEDDING_DOCUMENT_METRICS",
    "MATCHED_WALLCLOCK_HISTOGRAM_METRIC",
    "MATCHED_WALLCLOCK_RELATIONS",
    "MATCHED_WALLCLOCK_TASK_DOCUMENT_METRICS",
    "task_basis_evaluation_series_scope",
    "tombstone_task_basis_matched_wallclock_relation",
    "write_task_basis_matched_wallclock_relation",
]
