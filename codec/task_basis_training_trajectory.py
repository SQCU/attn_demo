"""Training evidence from retained evaluation and optimizer relations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from typing import NamedTuple

from codec.metric_figure_rendering import (
    MetricFigureLayout,
    MetricSeries,
    metric_figure_layout_from_mapping,
    write_metric_grid,
    write_metric_grid_pages,
)
from codec.task_basis_formats import (
    TASK_BASIS_EVALUATION_FORMAT,
    TASK_BASIS_TRAINING_TRAJECTORY_FORMAT,
)
from codec.repository_paths import repository_reference


class TrainingMetricSeries(NamedTuple):
    relation: str
    table: str
    policy: str
    critical_epsilon: float
    child_logit_tail_mass: float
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


def _training_panel(series: TrainingMetricSeries) -> MetricSeries:
    deviations = tuple(math.sqrt(max(value, 0.0)) for value in series.variance)
    return MetricSeries(
        title=(
            f"{series.metric} | {series.relation}/{series.table} | "
            f"eps={series.critical_epsilon:g} tail={series.child_logit_tail_mass:g}"
        ),
        x_label="training seconds",
        x_values=series.training_seconds,
        center_values=series.mean,
        lower_values=tuple(
            mean - deviation
            for mean, deviation in zip(series.mean, deviations)
        ),
        upper_values=tuple(
            mean + deviation
            for mean, deviation in zip(series.mean, deviations)
        ),
    )


def _telemetry_panel(series: TelemetryMetricSeries) -> MetricSeries:
    match series.variance:
        case None:
            lower = None
            upper = None
        case tuple() as variances:
            deviations = tuple(math.sqrt(max(value, 0.0)) for value in variances)
            lower = tuple(
                mean - deviation
                for mean, deviation in zip(series.mean, deviations)
            )
            upper = tuple(
                mean + deviation
                for mean, deviation in zip(series.mean, deviations)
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
            policy=str(first["policy"]),
            critical_epsilon=float(first["critical_epsilon"]),
            child_logit_tail_mass=float(first["child_logit_tail_mass"]),
            metric=metric,
            training_seconds=tuple(
                float(report["training_state"]["training_seconds"])
                for report in reports
            ),
            mean=tuple(mean for mean, _ in moments),
            variance=tuple(variance for _, variance in moments),
        )
    )


def _append_secondary_series(
    retained: list[TrainingMetricSeries],
    reports: tuple[Mapping[str, object], ...],
    *,
    output_index: int,
    relation_key: str,
    relation_name: str,
    metric: str,
) -> None:
    first = reports[0]["outputs"][output_index]
    distributions = tuple(
        report["outputs"][output_index][relation_key]["distributions"][metric]
        for report in reports
    )
    moments = tuple(_distribution_moments(item) for item in distributions)
    retained.append(
        TrainingMetricSeries(
            relation=relation_name,
            table="basis_interpretation",
            policy=str(first["policy"]),
            critical_epsilon=float(first["critical_epsilon"]),
            child_logit_tail_mass=float(first["child_logit_tail_mass"]),
            metric=metric,
            training_seconds=tuple(
                float(report["training_state"]["training_seconds"])
                for report in reports
            ),
            mean=tuple(mean for mean, _ in moments),
            variance=tuple(variance for _, variance in moments),
        )
    )


def _evaluation_series(
    reports: tuple[Mapping[str, object], ...],
) -> tuple[TrainingMetricSeries, ...]:
    retained = []
    for output_index, first in enumerate(reports[0]["outputs"]):
        for relation_key, relation_name in (
            ("task_relation", "task_autoencoder"),
            (
                "coefficient_autoembedding_relation",
                "coefficient_autoembedding",
            ),
        ):
            for table_index, first_table in enumerate(
                first[relation_key]["tables"]
            ):
                for metric in first_table["distributions"]:
                    _append_evaluation_series(
                        retained,
                        reports,
                        output_index=output_index,
                        relation_key=relation_key,
                        relation_name=relation_name,
                        table_index=table_index,
                        metric=metric,
                    )
        for secondary_key, relation_name in (
            ("secondary_synthesis_relation", "secondary_synthesis"),
            (
                "coefficient_autoembedding_secondary_synthesis_relation",
                "coefficient_autoembedding_secondary_synthesis",
            ),
        ):
            match first[secondary_key]:
                case None:
                    pass
                case {"distributions": Mapping() as distributions}:
                    for metric in distributions:
                        _append_secondary_series(
                            retained,
                            reports,
                            output_index=output_index,
                            relation_key=secondary_key,
                            relation_name=relation_name,
                            metric=metric,
                        )
                case malformed:
                    raise TypeError(
                        f"unsupported secondary metric relation {malformed!r}"
                    )
    return tuple(retained)


def _telemetry_records(path: str | Path) -> tuple[Mapping[str, object], ...]:
    records = []
    for line in Path(path).read_text().splitlines():
        match line.strip():
            case "":
                pass
            case content:
                records.append(json.loads(content))
    return tuple(records)


def _direct_telemetry_series(
    records: tuple[Mapping[str, object], ...],
) -> tuple[TelemetryMetricSeries, ...]:
    times = tuple(float(record["training_seconds"]) for record in records)
    return tuple(
        TelemetryMetricSeries(
            name,
            times,
            tuple(float(record[name]) for record in records),
            None,
        )
        for name in ("objective", "learning_rate", "gradient_norm")
    )


def _mapping_telemetry_series(
    records: tuple[Mapping[str, object], ...],
    group: str,
) -> tuple[TelemetryMetricSeries, ...]:
    times = tuple(float(record["training_seconds"]) for record in records)
    retained = []
    for name, first in records[0][group].items():
        match first:
            case {"mean": float() | int(), "variance": float() | int()}:
                retained.append(
                    TelemetryMetricSeries(
                        f"{group}.{name}",
                        times,
                        tuple(
                            float(record[group][name]["mean"])
                            for record in records
                        ),
                        tuple(
                            float(record[group][name]["variance"])
                            for record in records
                        ),
                    )
                )
            case bool():
                pass
            case float() | int():
                retained.append(
                    TelemetryMetricSeries(
                        f"{group}.{name}",
                        times,
                        tuple(float(record[group][name]) for record in records),
                        None,
                    )
                )
            case values:
                raise TypeError(
                    f"unsupported telemetry column {group}.{name}: {values!r}"
                )
    return tuple(retained)


def _telemetry_series(
    records: tuple[Mapping[str, object], ...],
) -> tuple[TelemetryMetricSeries, ...]:
    return (
        *_direct_telemetry_series(records),
        *(
            series
            for group in (
                "task_columns",
                "coefficient_autoembedding_task_columns",
                "sequence_rate_columns",
                "metadata_sparsity_rvq_columns",
                "source_data_relation",
            )
            for series in _mapping_telemetry_series(records, group)
        ),
    )


def _training_series_mapping(series: TrainingMetricSeries) -> dict[str, object]:
    return {
        "relation": series.relation,
        "table": series.table,
        "policy": series.policy,
        "critical_epsilon": series.critical_epsilon,
        "child_logit_tail_mass": series.child_logit_tail_mass,
        "metric": series.metric,
        "training_seconds": series.training_seconds,
        "mean": series.mean,
        "variance": series.variance,
    }


def _telemetry_series_mapping(series: TelemetryMetricSeries) -> dict[str, object]:
    return {
        "name": series.name,
        "training_seconds": series.training_seconds,
        "mean": series.mean,
        "variance": series.variance,
    }


def _overview_panels(
    series: tuple[TelemetryMetricSeries, ...],
    names: Sequence[str],
) -> tuple[MetricSeries, ...]:
    by_name = {item.name: item for item in series}
    return tuple(_telemetry_panel(by_name[str(name)]) for name in names)


def write_task_basis_training_trajectory(
    report_paths: Sequence[str | Path],
    output_directory: str | Path,
    presentation: Mapping[str, object],
    telemetry_path: str | Path,
) -> Path:
    """Render compact views from the exact retained training/eval columns."""

    reports = tuple(json.loads(Path(path).read_text()) for path in report_paths)
    match reports:
        case ():
            raise ValueError("training trajectory requires evaluation reports")
        case (first, *_):
            match first["format"] == TASK_BASIS_EVALUATION_FORMAT:
                case True:
                    pass
                case False:
                    raise ValueError(
                        f"unsupported evaluation format {first['format']!r}"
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
    evaluation = _evaluation_series(reports)
    evaluation_figures = write_metric_grid_pages(
        output,
        "evaluation_metric_trajectory",
        "Task-basis evaluation transport over training",
        tuple(_training_panel(item) for item in evaluation),
        layout,
    )
    telemetry_records = _telemetry_records(telemetry_path)
    match telemetry_records:
        case ():
            raise ValueError(f"training telemetry is empty at {telemetry_path}")
        case _:
            pass
    telemetry = _telemetry_series(telemetry_records)
    telemetry_figures = write_metric_grid_pages(
        output,
        "training_metric_trajectory",
        "Optimizer, task, rate, RVQ, and data transport over training",
        tuple(_telemetry_panel(item) for item in telemetry),
        layout,
    )
    overview_path = write_metric_grid(
        output / "training_overview.png",
        _overview_panels(telemetry, overview_names),
        MetricFigureLayout(
            columns=layout.columns,
            rows=(len(overview_names) + layout.columns - 1) // layout.columns,
            panel_width=layout.panel_width,
            panel_height=layout.panel_height,
        ),
        heading="Training loss, task behavior, and data transport",
    )
    telemetry_relation_path = output / "training_telemetry_relation.json"
    telemetry_relation_path.write_text(
        json.dumps(
            {
                "telemetry": repository_reference(telemetry_path),
                "series": [
                    _telemetry_series_mapping(item) for item in telemetry
                ],
                "figures": [
                    repository_reference(path) for path in telemetry_figures
                ],
                "overview_figure": repository_reference(overview_path),
            },
            indent=2,
        )
        + "\n"
    )
    path = output / "training_trajectory.json"
    path.write_text(
        json.dumps(
            {
                "format": TASK_BASIS_TRAINING_TRAJECTORY_FORMAT,
                "reports": [
                    repository_reference(path) for path in report_paths
                ],
                "series": [
                    _training_series_mapping(item) for item in evaluation
                ],
                "figures": [
                    repository_reference(path) for path in evaluation_figures
                ],
                "training_telemetry_relation": repository_reference(
                    telemetry_relation_path
                ),
            },
            indent=2,
        )
        + "\n"
    )
    return path


__all__ = ["write_task_basis_training_trajectory"]
