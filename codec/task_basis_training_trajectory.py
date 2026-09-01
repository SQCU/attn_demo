"""Training evidence from retained evaluation and optimizer relations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Literal, NamedTuple

from codec.literal_numeric import literal_integer
from codec.task_basis_quality import quality_metric_case
from codec.metric_figure_rendering import (
    MetricSeries,
    metric_figure_layout_from_mapping,
    write_metric_grid,
)
from codec.task_basis_formats import (
    TASK_BASIS_EVALUATION_FORMAT,
    TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
    TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT,
    TASK_BASIS_TRAINING_TRAJECTORY_FORMAT,
)
from codec.task_basis_presentation import (
    coefficient_row_selection_preparation,
    task_basis_member_presentation,
)
from codec.task_basis_selection_serialization import (
    complete_coefficient_row_pdf_producer_from_value,
    complete_coefficient_row_pdf_producer_mapping,
    coefficient_row_budget_from_mapping,
    coefficient_row_budget_mapping,
)
from codec.task_basis_training_contract import (
    task_basis_training_contract_sha256,
)
from codec.repository_paths import repository_reference
from src.data.header import (
    CompleteCoefficientRowPDFProducer,
    UniformIntegerCoefficientRowBudgetDistribution,
)
from codec.artifact_publication import write_json_atomic


ROOT = Path(__file__).resolve().parents[1]


class TrainingMetricSeries(NamedTuple):
    relation: str
    table: str
    complete_coefficient_pdf: CompleteCoefficientRowPDFProducer
    coefficient_row_budget: (
        int | UniformIntegerCoefficientRowBudgetDistribution
    )
    selection_replay_seed: int
    metric: str
    training_seconds: tuple[float, ...]
    mean: tuple[float, ...]
    variance: tuple[float, ...]


class TelemetryMetricSeries(NamedTuple):
    name: str
    training_seconds: tuple[float, ...]
    mean: tuple[float, ...]
    variance: tuple[float, ...] | None


def _distribution_moments(
    distribution: Mapping[str, object],
) -> tuple[float, float]:
    match distribution:
        case {
            "mean": float() | int() as mean,
            "variance": float() | int() as variance,
        }:
            return float(mean), float(variance)
        case {"count": 0}:
            return math.nan, math.nan
        case malformed:
            raise TypeError(f"unsupported metric distribution {malformed!r}")


def _telemetry_panel(series: TelemetryMetricSeries) -> MetricSeries:
    match series.variance:
        case None:
            lower = None
            upper = None
        case tuple() as variances:
            deviations = tuple(math.sqrt(max(value, 0.0)) for value in variances)
            lower = tuple(
                mean - deviation
                for mean, deviation in zip(
                    series.mean,
                    deviations,
                    strict=True,
                )
            )
            upper = tuple(
                mean + deviation
                for mean, deviation in zip(
                    series.mean,
                    deviations,
                    strict=True,
                )
            )
    return MetricSeries(
        title=series.name,
        x_label="training seconds",
        x_values=series.training_seconds,
        center_values=series.mean,
        lower_values=lower,
        upper_values=upper,
    )


def _append_evaluation_series(
    retained: list[TrainingMetricSeries],
    reports: tuple[Mapping[str, object], ...],
    *,
    output_index: int,
    relation_key: str,
    relation_name: str,
    table_index: int,
    metric: str,
) -> None:
    first = reports[0]["outputs"][output_index]
    distributions = tuple(
        report["outputs"][output_index][relation_key]["tables"][table_index][
            "distributions"
        ][metric]
        for report in reports
    )
    moments = tuple(_distribution_moments(item) for item in distributions)
    retained.append(
        TrainingMetricSeries(
            relation=relation_name,
            table=first[relation_key]["tables"][table_index]["name"],
            complete_coefficient_pdf=(
                complete_coefficient_row_pdf_producer_from_value(
                    first["complete_coefficient_pdf"],
                    "evaluation",
                )
            ),
            coefficient_row_budget=coefficient_row_budget_from_mapping(
                first,
                "evaluation",
            ),
            selection_replay_seed=literal_integer(
                first["selection_replay_seed"],
                "evaluation selection replay seed",
            ),
            metric=metric,
            training_seconds=tuple(
                float(report["training_state"]["training_seconds"])
                for report in reports
            ),
            mean=tuple(mean for mean, _ in moments),
            variance=tuple(variance for _, variance in moments),
        )
    )


def _trajectory_output_index(
    outputs: Sequence[Mapping[str, object]],
    complete_coefficient_pdf: CompleteCoefficientRowPDFProducer,
    coefficient_row_budget: (
        int | UniformIntegerCoefficientRowBudgetDistribution
    ),
    selection_replay_seed: int,
) -> int:
    selected = []
    for index, output in enumerate(outputs):
        match output:
            case {
                "complete_coefficient_pdf": candidate_pdf_value,
                "selection_replay_seed": candidate_replay_seed_value,
            } as retained_output:
                candidate_pdf = complete_coefficient_row_pdf_producer_from_value(
                    candidate_pdf_value,
                    "evaluation",
                )
                candidate_budget = coefficient_row_budget_from_mapping(
                    retained_output,
                    "evaluation",
                )
                candidate_replay_seed = literal_integer(
                    candidate_replay_seed_value,
                    "evaluation selection replay seed",
                )
                if (
                    candidate_pdf == complete_coefficient_pdf
                    and candidate_budget == coefficient_row_budget
                    and candidate_replay_seed == selection_replay_seed
                ):
                    selected.append(index)
            case malformed:
                raise TypeError(f"unsupported evaluation output {malformed!r}")
    match tuple(selected):
        case (output_index,):
            return output_index
        case malformed:
            raise KeyError(
                "trajectory coefficient selection is not unique for "
                f"{complete_coefficient_pdf!r}, {coefficient_row_budget}, "
                f"replay {selection_replay_seed}: "
                f"{malformed!r}"
            )


def _append_quality_relation_series(
    retained: list[TrainingMetricSeries],
    reports: tuple[Mapping[str, object], ...],
    *,
    output_index: int,
    relation_key: str,
    relation_name: str,
) -> None:
    first = reports[0]["outputs"][output_index]
    match first[relation_key]:
        case {"tables": list() as tables}:
            for table_index, table in enumerate(tables):
                match table:
                    case {
                        "name": str(),
                        "distributions": Mapping() as distributions,
                    }:
                        for metric in distributions:
                            _append_evaluation_series(
                                retained,
                                reports,
                                output_index=output_index,
                                relation_key=relation_key,
                                relation_name=relation_name,
                                table_index=table_index,
                                metric=str(metric),
                            )
                    case malformed:
                        raise TypeError(
                            f"unsupported retained metric table {malformed!r}"
                        )
        case malformed:
            raise TypeError(
                f"unsupported retained metric relation {relation_key}: "
                f"{malformed!r}"
            )


def _append_optional_quality_relation_series(
    retained: list[TrainingMetricSeries],
    reports: tuple[Mapping[str, object], ...],
    *,
    output_index: int,
    relation_key: str,
    relation_name: str,
) -> None:
    first = reports[0]["outputs"][output_index]
    match first[relation_key]:
        case None:
            pass
        case {"tables": list()}:
            _append_quality_relation_series(
                retained,
                reports,
                output_index=output_index,
                relation_key=relation_key,
                relation_name=relation_name,
            )
        case malformed:
            raise TypeError(
                f"unsupported retained secondary relation {relation_key}: "
                f"{malformed!r}"
            )


def _evaluation_series(
    reports: tuple[Mapping[str, object], ...],
    trajectory: Mapping[str, object],
) -> tuple[TrainingMetricSeries, ...]:
    match trajectory:
        case {
            "training_trajectory_selection": Mapping() as selection_values,
            "training_trajectory_replay_seed": replay_seed_value,
        }:
            selection_replay_seed = literal_integer(
                replay_seed_value,
                "training trajectory replay seed",
            )
            selection = coefficient_row_selection_preparation(
                selection_values,
            )
            complete_pdf = selection.complete_coefficient_pdf_producer
            coefficient_row_budget = selection.coefficient_row_budget
        case malformed:
            raise TypeError(
                f"unsupported training trajectory configuration {malformed!r}"
            )
    output_index = _trajectory_output_index(
        reports[0]["outputs"],
        complete_pdf,
        coefficient_row_budget,
        selection_replay_seed,
    )
    retained = []
    _append_quality_relation_series(
        retained,
        reports,
        output_index=output_index,
        relation_key="task_relation",
        relation_name="task_autoencoder",
    )
    _append_optional_quality_relation_series(
        retained,
        reports,
        output_index=output_index,
        relation_key="secondary_synthesis_relation",
        relation_name="secondary_synthesis",
    )
    return tuple(retained)


def _member_report_collections(
    reports: tuple[Mapping[str, object], ...],
) -> tuple[tuple[str, tuple[Mapping[str, object], ...]], ...]:
    match reports[0]:
        case {"member_reports": Mapping() as member_reports}:
            collections = []
            for member_name in member_reports:
                name = str(member_name)
                retained = tuple(
                    _validated_member_report(
                        json.loads(
                            (
                                ROOT
                                / str(report["member_reports"][member_name])
                            ).read_text()
                        ),
                        report,
                        name,
                    )
                    for report in reports
                )
                schemas = tuple(
                    _member_evaluation_schema(report) for report in retained
                )
                match schemas:
                    case (first_schema, *remaining_schemas):
                        match all(
                            schema == first_schema
                            for schema in remaining_schemas
                        ):
                            case True:
                                collections.append((name, retained))
                            case False:
                                raise ValueError(
                                    f"member {name!r} evaluation table schema "
                                    "changed across trajectory checkpoints"
                                )
                    case ():
                        raise ValueError(
                            f"member {name!r} has no trajectory reports"
                        )
            return tuple(collections)
        case malformed:
            raise TypeError(f"unsupported evaluation report {malformed!r}")


def _serialized_metric_relation_schema(
    relation: object,
) -> object:
    match relation:
        case None:
            return None
        case {
            "basis": str() as basis,
            "retained_population_tables": list() as retained_tables,
            "tables": list() as tables,
        }:
            return (
                basis,
                tuple(str(name) for name in retained_tables),
                tuple(
                    (
                        str(table["name"]),
                        tuple(str(axis) for axis in table["axes"]),
                        bool(table["population_retained"]),
                        tuple(str(name) for name in table["distributions"]),
                    )
                    for table in tables
                ),
            )
        case malformed:
            raise TypeError(
                f"unsupported serialized metric relation {malformed!r}"
            )


def _member_evaluation_schema(
    report: Mapping[str, object],
) -> tuple[object, ...]:
    return tuple(
        (
            complete_coefficient_row_pdf_producer_from_value(
                output["complete_coefficient_pdf"],
                "evaluation",
            ),
            coefficient_row_budget_from_mapping(
                output,
                "evaluation",
            ),
            literal_integer(
                output["selection_replay_seed"],
                "evaluation selection replay seed",
            ),
            _serialized_metric_relation_schema(output["task_relation"]),
            _serialized_metric_relation_schema(
                output["secondary_synthesis_relation"]
            ),
        )
        for output in report["outputs"]
    )


def _validated_member_report(
    report: object,
    aggregate: Mapping[str, object],
    member_name: str,
) -> Mapping[str, object]:
    match aggregate:
        case {
            "checkpoint": str() as aggregate_checkpoint,
            "training_contract_sha256": str() as aggregate_digest,
            "training_state": Mapping() as aggregate_training_state,
            "resolved_training_contract": {
                "task_basis_source_members": Mapping() as source_members,
            },
        }:
            source_contract = source_members[member_name]
        case malformed:
            raise TypeError(
                f"unsupported aggregate evaluation report {malformed!r}"
            )
    match report:
        case {
            "format": str() as report_format,
            "checkpoint": str() as checkpoint,
            "training_contract_sha256": str() as digest,
            "training_state": Mapping() as training_state,
            "source_member": str() as retained_member,
            "source_contract": Mapping() as retained_source_contract,
            "outputs": list(),
        } as retained:
            match (
                report_format == TASK_BASIS_EVALUATION_FORMAT,
                checkpoint == aggregate_checkpoint,
                digest == aggregate_digest,
                training_state == aggregate_training_state,
                retained_member == member_name,
                retained_source_contract == source_contract,
            ):
                case (True, True, True, True, True, True):
                    return retained
                case binding:
                    raise ValueError(
                        f"member report {member_name!r} is not bound to its "
                        f"aggregate/source contract: {binding!r}"
                    )
        case malformed:
            raise TypeError(
                f"unsupported member evaluation report {malformed!r}"
            )


def _validated_aggregate_reports(
    reports: tuple[object, ...],
) -> tuple[Mapping[str, object], ...]:
    match reports:
        case ():
            raise ValueError("training trajectory requires evaluation reports")
        case _:
            pass
    identities = []
    retained = []
    for report in reports:
        match report:
            case {
                "format": str() as report_format,
                "training_contract_sha256": str() as digest,
                "resolved_training_contract": Mapping() as contract,
                "source_member_names": list() as member_names,
                "member_reports": Mapping() as member_reports,
            } as aggregate:
                computed_digest = task_basis_training_contract_sha256(contract)
                match (
                    report_format == TASK_BASIS_EVALUATION_FORMAT,
                    digest == computed_digest,
                    tuple(str(name) for name in member_names)
                    == tuple(str(name) for name in member_reports),
                ):
                    case (True, True, True):
                        identities.append(
                            (
                                digest,
                                contract,
                                tuple(str(name) for name in member_names),
                            )
                        )
                        retained.append(aggregate)
                    case binding:
                        raise ValueError(
                            "evaluation aggregate format/contract/member "
                            f"binding is invalid: {binding!r}"
                        )
            case malformed:
                raise TypeError(
                    f"unsupported aggregate evaluation report {malformed!r}"
                )
    match tuple(identities):
        case (first_identity, *remaining_identities):
            match all(
                identity == first_identity
                for identity in remaining_identities
            ):
                case True:
                    return tuple(retained)
                case False:
                    raise ValueError(
                        "evaluation trajectory mixes training/source/"
                        "normalization contracts"
                    )
        case ():
            raise ValueError("training trajectory has no validated reports")


def _telemetry_records(
    path: str | Path,
    incomplete_tail: Literal["reject", "ignore"] = "reject",
) -> tuple[Mapping[str, object], ...]:
    records = []
    lines = Path(path).read_text().splitlines(keepends=True)
    for index, line in enumerate(lines):
        match (
            line.endswith("\n"),
            index == len(lines) - 1,
            incomplete_tail,
        ):
            case (False, True, "ignore"):
                pass
            case _:
                match line.strip():
                    case "":
                        pass
                    case content:
                        record = json.loads(content)
                        match record:
                            case {"format": str() as record_format}:
                                match (
                                    record_format
                                    == TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT
                                ):
                                    case True:
                                        records.append(record)
                                    case False:
                                        raise ValueError(
                                            "unsupported training telemetry "
                                            f"record format {record_format!r}"
                                        )
                            case malformed:
                                raise TypeError(
                                    "training telemetry record has no format "
                                    f"authority: {malformed!r}"
                                )
    return tuple(records)


def _telemetry_series(
    records: tuple[Mapping[str, object], ...],
    names: Sequence[str],
) -> tuple[TelemetryMetricSeries, ...]:
    retained = []
    for declared_name in names:
        match str(declared_name):
            case (
                "documents_per_second"
                | "loss"
                | "d_loss_d_second"
            ) as metric_name:
                times = tuple(
                    float(record["training_seconds"]) for record in records
                )
                values = tuple(
                    float(record[metric_name]) for record in records
                )
            case unsupported:
                raise ValueError(
                    f"training overview requested a disallowed metric {unsupported!r}"
                )
        retained.append(
            TelemetryMetricSeries(
                name=str(declared_name),
                training_seconds=times,
                mean=values,
                variance=None,
            )
        )
    return tuple(retained)


def _training_series_mapping(series: TrainingMetricSeries) -> dict[str, object]:
    """Serialize one trajectory product at its sole JSON boundary."""

    match series:
        case TrainingMetricSeries(
            relation,
            table,
            complete_coefficient_pdf,
            coefficient_row_budget,
            selection_replay_seed,
            metric,
            training_seconds,
            mean,
            variance,
        ):
            return {
                "relation": relation,
                "table": table,
                "complete_coefficient_pdf": (
                    complete_coefficient_row_pdf_producer_mapping(
                        complete_coefficient_pdf
                    )
                ),
                **coefficient_row_budget_mapping(coefficient_row_budget),
                "selection_replay_seed": selection_replay_seed,
                "metric": metric,
                "training_seconds": training_seconds,
                "mean": mean,
                "variance": variance,
            }


def _telemetry_series_mapping(
    series: TelemetryMetricSeries,
) -> dict[str, object]:
    """Serialize one telemetry product at its sole JSON boundary."""

    match series:
        case TelemetryMetricSeries(
            name,
            training_seconds,
            mean,
            variance,
        ):
            return {
                "name": name,
                "training_seconds": training_seconds,
                "mean": mean,
                "variance": variance,
            }


def _quality_metric_panel(series: TrainingMetricSeries) -> MetricSeries:
    deviations = tuple(
        math.sqrt(max(variance, 0.0)) for variance in series.variance
    )
    return MetricSeries(
        title=f"{series.relation} | {series.table} | {series.metric}",
        x_label="training seconds",
        x_values=series.training_seconds,
        center_values=series.mean,
        lower_values=tuple(
            mean - deviation
            for mean, deviation in zip(
                series.mean,
                deviations,
                strict=True,
            )
        ),
        upper_values=tuple(
            mean + deviation
            for mean, deviation in zip(
                series.mean,
                deviations,
                strict=True,
            )
        ),
    )


def _write_training_overview(
    telemetry_path: str | Path,
    output_directory: str | Path,
    presentation: Mapping[str, object],
    *,
    status: Literal["in_progress", "complete"],
    incomplete_tail: Literal["reject", "ignore"],
    invocation_sha256: str | None,
) -> Path:
    match presentation:
        case {
            "metric_figures": Mapping() as layout_values,
            "training_overview_columns": list() as overview_names,
        }:
            layout = metric_figure_layout_from_mapping(layout_values)
        case malformed:
            raise TypeError(f"unsupported training presentation {malformed!r}")
    telemetry_records = _telemetry_records(
        telemetry_path,
        incomplete_tail,
    )
    match telemetry_records:
        case ():
            raise ValueError(f"training telemetry is empty at {telemetry_path}")
        case _:
            pass
    telemetry = _telemetry_series(
        telemetry_records,
        overview_names,
    )
    telemetry_receipt = json.dumps(
        telemetry_records,
        sort_keys=True,
        separators=(",", ":"),
    )
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    overview_path = write_metric_grid(
        output / "training_overview.png",
        tuple(_telemetry_panel(item) for item in telemetry),
        layout._replace(
            rows=(len(telemetry) + layout.columns - 1) // layout.columns,
        ),
        heading="Documents/second, loss, and d_loss/d_second",
    )
    telemetry_relation_path = output / "training_telemetry_relation.json"
    write_json_atomic(
        telemetry_relation_path,
        {
            "format": TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT,
            "status": status,
            "received_at": datetime.now(timezone.utc).isoformat(),
            "invocation_sha256": invocation_sha256,
            "telemetry_prefix_sha256": hashlib.sha256(
                telemetry_receipt.encode()
            ).hexdigest(),
            "telemetry": repository_reference(telemetry_path),
            "series": [
                _telemetry_series_mapping(item) for item in telemetry
            ],
            "figures": [repository_reference(overview_path)],
            "overview_figure": repository_reference(overview_path),
            "latest_training_step": int(telemetry_records[-1]["step"]),
            "latest_training_seconds": float(
                telemetry_records[-1]["training_seconds"]
            ),
        },
        indent=2,
    )
    return telemetry_relation_path


def write_task_basis_training_overview(
    telemetry_path: str | Path,
    output_directory: str | Path,
    presentation: Mapping[str, object],
    *,
    invocation_sha256: str,
) -> Path:
    """Render the largest complete prefix of live device metric receipts."""

    return _write_training_overview(
        telemetry_path,
        output_directory,
        presentation,
        status="in_progress",
        incomplete_tail="ignore",
        invocation_sha256=invocation_sha256,
    )


def write_task_basis_training_trajectory(
    report_paths: Sequence[str | Path],
    output_directory: str | Path,
    presentation: Mapping[str, object],
    telemetry_path: str | Path,
) -> Path:
    """Render compact views from the exact retained training/eval columns."""

    aggregate_reports = _validated_aggregate_reports(
        tuple(json.loads(Path(path).read_text()) for path in report_paths)
    )
    match presentation:
        case {
            "metric_figures": Mapping() as layout_values,
            "training_overview_columns": list() as overview_names,
        }:
            layout = metric_figure_layout_from_mapping(layout_values)
        case malformed:
            raise TypeError(f"unsupported training presentation {malformed!r}")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    evaluation_parts = []
    for member_name, reports in _member_report_collections(
        aggregate_reports
    ):
        member_presentation = task_basis_member_presentation(
            presentation,
            member_name,
        )
        member_evaluation = tuple(
            item._replace(relation=f"{member_name}.{item.relation}")
            for item in _evaluation_series(
                reports,
                member_presentation,
            )
        )
        evaluation_parts.extend(member_evaluation)
    evaluation = tuple(evaluation_parts)
    mse_series = []
    histogram_series = []
    for series in evaluation:
        match quality_metric_case(series.metric):
            case "mse":
                mse_series.append(series)
            case "channel_histogram_kl":
                histogram_series.append(series)
    quality_figures = []
    for file_name, heading, selected in (
        (
            "mse_over_training.png",
            "Coefficient and named-functional MSE over training",
            tuple(mse_series),
        ),
        (
            "channel_histogram_kl_generalization_over_training.png",
            "Channel histogram KL divergence over training",
            tuple(histogram_series),
        ),
    ):
        match selected:
            case ():
                raise ValueError(f"{heading} has no retained series")
            case _:
                quality_figures.append(
                    write_metric_grid(
                        output / file_name,
                        tuple(_quality_metric_panel(item) for item in selected),
                        layout._replace(
                            rows=(len(selected) + layout.columns - 1)
                            // layout.columns,
                        ),
                        heading=heading,
                    )
                )
    overview_relation = _write_training_overview(
        telemetry_path,
        output,
        presentation,
        status="complete",
        incomplete_tail="reject",
        invocation_sha256=None,
    )
    path = output / "training_trajectory.json"
    write_json_atomic(
        path,
        {
            "format": TASK_BASIS_TRAINING_TRAJECTORY_FORMAT,
            "reports": [
                repository_reference(report_path)
                for report_path in report_paths
            ],
            "mse_series": [
                _training_series_mapping(item) for item in mse_series
            ],
            "channel_histogram_kl_series": [
                _training_series_mapping(item) for item in histogram_series
            ],
            "figures": [
                repository_reference(figure) for figure in quality_figures
            ],
            "training_telemetry_relation": repository_reference(
                overview_relation
            ),
        },
        indent=2,
    )
    return path


__all__ = [
    "write_task_basis_training_overview",
    "write_task_basis_training_trajectory",
]
