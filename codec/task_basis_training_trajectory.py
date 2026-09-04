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
    TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
    TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT,
    TASK_BASIS_TRAINING_TRAJECTORY_FORMAT,
)
from codec.task_basis_evaluation_reports import (
    EvaluationAggregateReport,
    EvaluationMemberReport,
    EvaluationSelectionReport,
    QualityDistributionReport,
    QualityRelationReport,
    bind_evaluation_aggregate_reports,
    load_evaluation_member_report,
    quality_relation_schema,
)
from codec.task_basis_presentation import (
    selection_from_value,
    task_basis_member_presentation,
)
from codec.task_basis_selection_serialization import (
    selection_mapping,
)
from codec.repository_paths import repository_reference
from src.data.task_basis_types import (
    Budget,
    PDF,
    Selection,
)
from src.literal_json import literal_json_loads
from src.artifact_publication import write_json_atomic


ROOT = Path(__file__).resolve().parents[1]


class TrainingMetricSeries(NamedTuple):
    relation: str
    table: str
    selection: Selection[PDF, Budget]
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
    distribution: QualityDistributionReport,
) -> tuple[float, float]:
    match distribution.mean, distribution.variance:
        case float() as mean, float() as variance:
            return mean, variance
        case None, None:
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


def _trajectory_output_index(
    outputs: Sequence[EvaluationSelectionReport],
    selection: Selection[PDF, Budget],
    selection_replay_seed: int,
) -> int:
    selected = []
    for index, output in enumerate(outputs):
        if (
            output.selection == selection
            and output.selection_replay_seed == selection_replay_seed
        ):
            selected.append(index)
    match tuple(selected):
        case (output_index,):
            return output_index
        case malformed:
            raise KeyError(
                "trajectory coefficient selection is not unique for "
                f"{selection!r}, "
                f"replay {selection_replay_seed}: "
                f"{malformed!r}"
            )


def _selection_relation(
    output: EvaluationSelectionReport,
    relation_case: Literal["task", "secondary"],
) -> QualityRelationReport | None:
    match relation_case:
        case "task":
            return output.task_relation
        case "secondary":
            return output.secondary_synthesis_relation


def _append_quality_relation_series(
    retained: list[TrainingMetricSeries],
    reports: tuple[EvaluationMemberReport, ...],
    *,
    output_index: int,
    relation_case: Literal["task", "secondary"],
    relation_name: str,
) -> None:
    relations = tuple(
        _selection_relation(report.outputs[output_index], relation_case)
        for report in reports
    )
    match relations:
        case (None, *_):
            return
        case (QualityRelationReport() as first, *remaining) if all(
            isinstance(relation, QualityRelationReport) for relation in remaining
        ):
            typed_relations = (first, *remaining)
        case malformed:
            raise TypeError(f"mixed quality-relation cases: {malformed!r}")
    output = reports[0].outputs[output_index]
    training_seconds = tuple(
        float(report.checkpoint_binding.training_state["training_seconds"])
        for report in reports
    )
    for table_index, table in enumerate(first.tables):
        for distribution_index, distribution in enumerate(table.distributions):
            moments = tuple(
                _distribution_moments(
                    relation.tables[table_index].distributions[distribution_index]
                )
                for relation in typed_relations
            )
            retained.append(
                TrainingMetricSeries(
                    relation_name,
                    table.name,
                    output.selection,
                    output.selection_replay_seed,
                    distribution.name,
                    training_seconds,
                    tuple(mean for mean, _ in moments),
                    tuple(variance for _, variance in moments),
                )
            )


def _evaluation_series(
    reports: tuple[EvaluationMemberReport, ...],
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
            selection = selection_from_value(
                selection_values,
            )
        case malformed:
            raise TypeError(
                f"unsupported training trajectory configuration {malformed!r}"
            )
    output_index = _trajectory_output_index(
        reports[0].outputs,
        selection,
        selection_replay_seed,
    )
    retained = []
    for relation_case, relation_name in (
        ("task", "task_autoencoder"),
        ("secondary", "secondary_synthesis"),
    ):
        _append_quality_relation_series(
            retained,
            reports,
            output_index=output_index,
            relation_case=relation_case,
            relation_name=relation_name,
        )
    return tuple(retained)


def _member_report_collections(
    reports: tuple[EvaluationAggregateReport, ...],
) -> tuple[tuple[str, tuple[EvaluationMemberReport, ...]], ...]:
    collections = []
    for member_name in reports[0].member_names:
        retained = tuple(
            load_evaluation_member_report(
                ROOT / dict(report.member_reports)[member_name],
                report,
                member_name,
            )
            for report in reports
        )
        schemas = tuple(_member_evaluation_schema(report) for report in retained)
        match schemas:
            case (first_schema, *remaining_schemas) if all(
                schema == first_schema for schema in remaining_schemas
            ):
                collections.append((member_name, retained))
            case (_first, *_remaining):
                raise ValueError(
                    f"member {member_name!r} evaluation table schema changed "
                    "across trajectory checkpoints"
                )
            case ():
                raise ValueError(f"member {member_name!r} has no reports")
    return tuple(collections)


def _member_evaluation_schema(
    report: EvaluationMemberReport,
) -> tuple[object, ...]:
    return tuple(
        (
            output.selection,
            output.selection_replay_seed,
            quality_relation_schema(output.task_relation),
            quality_relation_schema(output.secondary_synthesis_relation),
        )
        for output in report.outputs
    )


def _telemetry_records(
    path: str | Path,
    expected_record_format: str,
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
                        record = literal_json_loads(content)
                        match record:
                            case {"format": str() as record_format}:
                                match (
                                    record_format
                                    == expected_record_format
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
            selection,
            selection_replay_seed,
            metric,
            training_seconds,
            mean,
            variance,
        ):
            return {
                "relation": relation,
                "table": table,
                **selection_mapping(
                    selection,
                    selection_replay_seed,
                ),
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


def _quality_panel_label(series: TrainingMetricSeries) -> str:
    """Project one exact series identity to its short human figure label."""

    identity = (
        tuple(series.relation.split(".", maxsplit=1)),
        series.table,
        tuple(series.metric.split("_")),
    )
    match identity:
        case (
            (str() as source, "task_autoencoder"),
            "document",
            ("total", "coefficient", "mse"),
        ):
            metric = "coefficient MSE"
        case (
            (str() as source, "secondary_synthesis"),
            "secondary_document",
            ("error", "after", *_functional, "mse"),
        ):
            metric = "source-form MSE"
        case (
            (str() as source, "task_autoencoder"),
            "coefficient_component_histogram",
            ("coefficient", "histogram", "kl"),
        ):
            metric = "coefficient histogram KL"
        case (
            (str() as source, "secondary_synthesis"),
            "secondary_document",
            ("channel", "histogram", "kl", "after", *_functional),
        ):
            metric = "channel histogram KL"
        case (
            (str() as source, "secondary_synthesis"),
            "secondary_document",
            ("spatial", "correlation", "error", "after", *_functional),
        ):
            metric = "spatial correlation error"
        case (
            (str() as source, "secondary_synthesis"),
            "secondary_document",
            ("gradient", "cosine", "error", "after", *_functional),
        ):
            metric = "gradient cosine error"
        case (
            (str() as source, "secondary_synthesis"),
            "secondary_document",
            (
                ("color" | "chroma") as space,
                "histogram",
                ("kl" | "w1" | "conditioning") as measure,
                "after",
                *_functional,
            ),
        ):
            metric = (
                f"{space} histogram "
                f"{measure.upper() if measure in {'kl', 'w1'} else measure}"
            )
        case malformed:
            raise TypeError(
                "unsupported training metric series presentation identity "
                f"{malformed!r}"
            )
    return f"{source} | {metric}"


def _quality_metric_panel(series: TrainingMetricSeries) -> MetricSeries:
    deviations = tuple(
        math.sqrt(max(variance, 0.0)) for variance in series.variance
    )
    return MetricSeries(
        title=_quality_panel_label(series),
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
    telemetry_record_format: str,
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
        telemetry_record_format,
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
    telemetry_record_format: str = TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
) -> Path:
    """Render the largest complete prefix of live device metric receipts."""

    return _write_training_overview(
        telemetry_path,
        output_directory,
        presentation,
        telemetry_record_format=telemetry_record_format,
        status="in_progress",
        incomplete_tail="ignore",
        invocation_sha256=invocation_sha256,
    )


def write_task_basis_training_trajectory(
    reports: Sequence[EvaluationAggregateReport],
    output_directory: str | Path,
    presentation: Mapping[str, object],
    telemetry_path: str | Path,
    *,
    telemetry_record_format: str = TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
) -> Path:
    """Render compact views from the exact retained training/eval columns."""

    aggregate_reports = bind_evaluation_aggregate_reports(reports)
    report_paths = tuple(report.path for report in aggregate_reports)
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
    spatial_series = []
    color_distribution_series = []
    for series in evaluation:
        match quality_metric_case(series.metric):
            case "mse":
                mse_series.append(series)
            case "channel_histogram_kl":
                histogram_series.append(series)
            case "spatial":
                spatial_series.append(series)
            case "color_distribution":
                color_distribution_series.append(series)
    quality_figures = []
    for file_name, heading, selected in (
        (
            "mse_over_training.png",
            "Coefficient and named-functional MSE over training",
            tuple(mse_series),
        ),
        (
            "channel_histogram_kl_generalization_over_training.png",
            "Coefficient-channel histogram KL divergence over training",
            tuple(histogram_series),
        ),
        (
            "spatial_source_form_quality_over_training.png",
            "Rendered spatial structure error over training",
            tuple(spatial_series),
        ),
        (
            "color_source_form_quality_over_training.png",
            "Rendered colour-distribution quality over training",
            tuple(color_distribution_series),
        ),
    ):
        match selected:
            case ():
                pass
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
        telemetry_record_format=telemetry_record_format,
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
            "spatial_series": [
                _training_series_mapping(item) for item in spatial_series
            ],
            "color_distribution_series": [
                _training_series_mapping(item)
                for item in color_distribution_series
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
