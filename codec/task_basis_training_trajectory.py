"""Training evidence from retained evaluation and optimizer relations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from statistics import median
from typing import Literal, NamedTuple

from codec.metric_figure_rendering import (
    MetricFigureLayout,
    MetricSeries,
    metric_figure_layout_from_mapping,
    write_metric_grid,
)
from codec.task_basis_formats import (
    TASK_BASIS_EVALUATION_FORMAT,
    TASK_BASIS_TRAINING_TRAJECTORY_FORMAT,
)
from codec.repository_paths import repository_reference


ROOT = Path(__file__).resolve().parents[1]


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


class RateQualityPoint(NamedTuple):
    policy: str
    critical_epsilon: float
    child_logit_tail_mass: float
    selected_coefficient_rows: float
    selected_coefficient_rows_variance: float
    quality_mean: float
    quality_variance: float


class RateQualitySeries(NamedTuple):
    member: str
    checkpoint: str
    training_step: int
    training_seconds: float
    rate_relation: str
    rate_table: str
    rate_metric: str
    quality_relation: str
    quality_table: str
    quality_metric: str
    points: tuple[RateQualityPoint, ...]


class TrainingMetricFamily(NamedTuple):
    name: str
    series: tuple[TrainingMetricSeries, ...]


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


def _rate_quality_panel(series: RateQualitySeries) -> MetricSeries:
    deviations = tuple(
        math.sqrt(max(point.quality_variance, 0.0))
        for point in series.points
    )
    means = tuple(point.quality_mean for point in series.points)
    return MetricSeries(
        title=f"{series.checkpoint} | {series.quality_metric}",
        x_label=series.rate_metric,
        x_values=tuple(
            point.selected_coefficient_rows for point in series.points
        ),
        center_values=means,
        lower_values=tuple(
            mean - deviation
            for mean, deviation in zip(means, deviations, strict=True)
        ),
        upper_values=tuple(
            mean + deviation
            for mean, deviation in zip(means, deviations, strict=True)
        ),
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


def _trajectory_output_index(
    outputs: Sequence[Mapping[str, object]],
    policy_name: str,
    critical_epsilon: float,
    tail_mass: float,
) -> int:
    selected = []
    for index, output in enumerate(outputs):
        match output:
            case {
                "policy": str() as candidate_policy,
                "critical_epsilon": float() | int() as candidate_epsilon,
                "child_logit_tail_mass": float() | int() as candidate_tail_mass,
            }:
                match (
                    candidate_policy == policy_name,
                    float(candidate_epsilon) == critical_epsilon,
                    float(candidate_tail_mass) == tail_mass,
                ):
                    case (True, True, True):
                        selected.append(index)
                    case _:
                        pass
            case malformed:
                raise TypeError(f"unsupported evaluation output {malformed!r}")
    match tuple(selected):
        case (output_index,):
            return output_index
        case malformed:
            raise KeyError(
                f"trajectory policy is not unique for {policy_name!r}: "
                f"{malformed!r}"
            )


def _trajectory_table_index(
    tables: Sequence[Mapping[str, object]],
    table_name: str,
) -> int:
    selected = []
    for index, table in enumerate(tables):
        match table:
            case {"name": str() as candidate_name}:
                match candidate_name == table_name:
                    case True:
                        selected.append(index)
                    case False:
                        pass
            case malformed:
                raise TypeError(f"unsupported metric table {malformed!r}")
    match tuple(selected):
        case (table_index,):
            return table_index
        case malformed:
            raise KeyError(
                f"metric table {table_name!r} is not unique: {malformed!r}"
            )


def _append_complete_table_relation_series(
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


def _append_complete_secondary_relation_series(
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
        case {"distributions": Mapping() as distributions}:
            for metric in distributions:
                _append_secondary_series(
                    retained,
                    reports,
                    output_index=output_index,
                    relation_key=relation_key,
                    relation_name=relation_name,
                    metric=str(metric),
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
            "training_trajectory_policy": {
                "name": str() as policy_name,
                "critical_epsilon": float() | int() as critical_epsilon,
                "child_logit_tail_mass": float() | int() as tail_mass,
            }
        }:
            pass
        case malformed:
            raise TypeError(
                f"unsupported training trajectory configuration {malformed!r}"
            )
    output_index = _trajectory_output_index(
        reports[0]["outputs"],
        policy_name,
        float(critical_epsilon),
        float(tail_mass),
    )
    retained = []
    _append_complete_table_relation_series(
        retained,
        reports,
        output_index=output_index,
        relation_key="task_relation",
        relation_name="task_autoencoder",
    )
    _append_complete_table_relation_series(
        retained,
        reports,
        output_index=output_index,
        relation_key="coefficient_autoembedding_relation",
        relation_name="coefficient_autoembedding",
    )
    _append_complete_secondary_relation_series(
        retained,
        reports,
        output_index=output_index,
        relation_key="secondary_synthesis_relation",
        relation_name="secondary_synthesis",
    )
    _append_complete_secondary_relation_series(
        retained,
        reports,
        output_index=output_index,
        relation_key=(
            "coefficient_autoembedding_secondary_synthesis_relation"
        ),
        relation_name="coefficient_autoembedding_secondary_synthesis",
    )
    return tuple(retained)


def _document_metric_family(metric: str) -> str:
    match tuple(metric.split("_")):
        case ("metadata", "img", *_):
            return "metadata_geometry"
        case ("geometry", "rvq", *_):
            return "metadata_geometry"
        case ("epsilon", "ztc", *_):
            return "epsilon_ztc"
        case ("intrinsic", "sparsity", *_):
            return "sparsity_headers"
        case ("realized", "rejection", *_):
            return "sparsity_headers"
        case ("owned", "rejection", *_):
            return "sparsity_headers"
        case ("sparsity", "rvq", *_):
            return "sparsity_headers"
        case _:
            return "coefficient_task"


def _metric_family_name(series: TrainingMetricSeries) -> str:
    relation = series.relation.rsplit(".", 1)[-1]
    match series.table:
        case "document":
            family = _document_metric_family(series.metric)
        case "sequence_rate":
            family = "literal_sequence_rate"
        case "coefficient_error_covariance":
            family = "coefficient_error_covariance"
        case "coefficient_component_histogram":
            family = "coefficient_distribution"
        case "coefficient_time" | "coefficient_slow_time":
            family = "coefficient_time"
        case "coefficient_union":
            family = "coefficient_support_rows"
        case "basis_interpretation":
            family = "named_synthesis"
        case table:
            family = table
    return f"{relation}.{family}"


def _evaluation_metric_families(
    series: tuple[TrainingMetricSeries, ...],
) -> tuple[TrainingMetricFamily, ...]:
    grouped: dict[str, list[TrainingMetricSeries]] = {}
    for item in series:
        grouped.setdefault(_metric_family_name(item), []).append(item)
    return tuple(
        TrainingMetricFamily(name, tuple(retained))
        for name, retained in grouped.items()
    )


def _metric_series_scale(series: TrainingMetricSeries) -> float:
    finite = []
    for mean_value, variance_value in zip(
        series.mean,
        series.variance,
        strict=True,
    ):
        match (math.isfinite(mean_value), math.isfinite(variance_value)):
            case (True, True):
                deviation = math.sqrt(max(variance_value, 0.0))
                finite.extend(
                    (
                        abs(mean_value),
                        abs(mean_value - deviation),
                        abs(mean_value + deviation),
                    )
                )
            case (True, False):
                finite.append(abs(mean_value))
            case _:
                pass
    match finite:
        case []:
            return 1.0
        case _:
            return max(max(finite), 1.0e-12)


def _normalized_metric_rows(
    series: TrainingMetricSeries,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    scale = _metric_series_scale(series)
    center = []
    lower = []
    upper = []
    for mean_value, variance_value in zip(
        series.mean,
        series.variance,
        strict=True,
    ):
        match (math.isfinite(mean_value), math.isfinite(variance_value)):
            case (True, True):
                deviation = math.sqrt(max(variance_value, 0.0))
                center.append(mean_value / scale)
                lower.append((mean_value - deviation) / scale)
                upper.append((mean_value + deviation) / scale)
            case (True, False):
                normalized = mean_value / scale
                center.append(normalized)
                lower.append(normalized)
                upper.append(normalized)
            case _:
                center.append(math.nan)
                lower.append(math.nan)
                upper.append(math.nan)
    return tuple(center), tuple(lower), tuple(upper)


def _finite_reduction(
    values: Sequence[float],
    operation: Literal["median", "minimum", "maximum"],
) -> float:
    finite = []
    for value in values:
        match math.isfinite(value):
            case True:
                finite.append(value)
            case False:
                pass
    match finite:
        case []:
            return math.nan
        case _:
            match operation:
                case "median":
                    return float(median(finite))
                case "minimum":
                    return min(finite)
                case "maximum":
                    return max(finite)


def _metric_family_panel(family: TrainingMetricFamily) -> MetricSeries:
    rows = tuple(_normalized_metric_rows(item) for item in family.series)
    training_seconds = family.series[0].training_seconds
    return MetricSeries(
        title=(
            f"{family.name} | {len(family.series)} columns | normalized"
        ),
        x_label="training seconds",
        x_values=training_seconds,
        center_values=tuple(
            _finite_reduction(
                tuple(row[0][position] for row in rows),
                "median",
            )
            for position in range(len(training_seconds))
        ),
        lower_values=tuple(
            _finite_reduction(
                tuple(row[1][position] for row in rows),
                "minimum",
            )
            for position in range(len(training_seconds))
        ),
        upper_values=tuple(
            _finite_reduction(
                tuple(row[2][position] for row in rows),
                "maximum",
            )
            for position in range(len(training_seconds))
        ),
    )


def _metric_family_mapping(
    member: str,
    family: TrainingMetricFamily,
) -> dict[str, object]:
    return {
        "member": member,
        "family": family.name,
        "normalization": "per_metric_maximum_absolute_mean_plus_or_minus_sigma",
        "center_reduction": "median_normalized_metric_mean",
        "interval_reduction": "minimum_and_maximum_normalized_mean_plus_or_minus_sigma",
        "columns": [
            {
                "relation": item.relation,
                "table": item.table,
                "metric": item.metric,
            }
            for item in family.series
        ],
    }


def _member_report_collections(
    reports: tuple[Mapping[str, object], ...],
) -> tuple[tuple[str, tuple[Mapping[str, object], ...]], ...]:
    match reports[0]:
        case {"member_reports": Mapping() as member_reports}:
            return tuple(
                (
                    str(member_name),
                    tuple(
                        json.loads(
                            (ROOT / str(report["member_reports"][member_name]))
                            .read_text()
                        )
                        for report in reports
                    ),
                )
                for member_name in member_reports
            )
        case malformed:
            raise TypeError(f"unsupported evaluation report {malformed!r}")


def _member_trajectory_configuration(
    presentation: Mapping[str, object],
    member_name: str,
) -> Mapping[str, object]:
    match presentation:
        case {"members": Mapping() as members}:
            common = dict(presentation)
            common.pop("members")
            match members[member_name]:
                case Mapping() as member:
                    return common | dict(member)
                case malformed:
                    raise TypeError(
                        f"unsupported trajectory presentation {member_name!r}: "
                        f"{malformed!r}"
                    )
        case malformed:
            raise TypeError(f"unsupported presentation {malformed!r}")


def _rate_quality_point_rate(point: RateQualityPoint) -> float:
    return point.selected_coefficient_rows


def _rate_quality_metric_distribution(
    output: Mapping[str, object],
    selection: Mapping[str, object],
) -> Mapping[str, object]:
    match selection:
        case {
            "relation": str() as relation,
            "table": str() as table_name,
            "metric": str() as metric,
        }:
            table_index = _trajectory_table_index(
                output[relation]["tables"],
                table_name,
            )
            return output[relation]["tables"][table_index]["distributions"][
                metric
            ]
        case malformed:
            raise TypeError(f"unsupported rate-quality selection {malformed!r}")


def _rate_quality_point(
    output: Mapping[str, object],
    rate_selection: Mapping[str, object],
    quality_selection: Mapping[str, object],
) -> RateQualityPoint:
    rate_mean, rate_variance = _distribution_moments(
        _rate_quality_metric_distribution(output, rate_selection)
    )
    quality_mean, quality_variance = _distribution_moments(
        _rate_quality_metric_distribution(output, quality_selection)
    )
    match output:
        case {
            "policy": str() as policy,
            "critical_epsilon": float() | int() as critical_epsilon,
            "child_logit_tail_mass": float() | int() as tail_mass,
        }:
            return RateQualityPoint(
                policy=policy,
                critical_epsilon=float(critical_epsilon),
                child_logit_tail_mass=float(tail_mass),
                selected_coefficient_rows=rate_mean,
                selected_coefficient_rows_variance=rate_variance,
                quality_mean=quality_mean,
                quality_variance=quality_variance,
            )
        case malformed:
            raise TypeError(f"unsupported rate-quality output {malformed!r}")


def _rate_quality_series(
    member_name: str,
    reports: tuple[Mapping[str, object], ...],
    presentation: Mapping[str, object],
) -> tuple[RateQualitySeries, ...]:
    match presentation:
        case {
            "rate_quality": {
                "rate": Mapping() as rate_selection,
                "qualities": [
                    Mapping() as first_quality,
                    Mapping() as second_quality,
                    Mapping() as third_quality,
                ],
            }
        }:
            qualities = (
                first_quality,
                second_quality,
                third_quality,
            )
        case malformed:
            raise TypeError(
                f"unsupported rate-quality presentation {malformed!r}"
            )
    match rate_selection:
        case {
            "relation": str() as rate_relation,
            "table": str() as rate_table,
            "metric": str() as rate_metric,
        }:
            pass
        case malformed:
            raise TypeError(f"unsupported rate selection {malformed!r}")
    labeled_reports = tuple(
        (Path(str(report["checkpoint"])).stem, report) for report in reports
    )
    match tuple(label for label, _ in labeled_reports):
        case ("initial", "middle", "final"):
            pass
        case malformed:
            raise ValueError(
                "rate-quality evidence requires ordered initial, middle, and "
                f"final reports; received {malformed!r}"
            )
    retained = []
    for checkpoint, report in labeled_reports:
        for quality in qualities:
            match quality:
                case {
                    "relation": str() as relation,
                    "table": str() as table,
                    "metric": str() as metric,
                }:
                    points = tuple(
                        sorted(
                            tuple(
                                _rate_quality_point(
                                    output,
                                    rate_selection,
                                    quality,
                                )
                                for output in report["outputs"]
                            ),
                            key=_rate_quality_point_rate,
                        )
                    )
                    retained.append(
                        RateQualitySeries(
                            member=member_name,
                            checkpoint=checkpoint,
                            training_step=int(report["training_state"]["step"]),
                            training_seconds=float(
                                report["training_state"]["training_seconds"]
                            ),
                            rate_relation=rate_relation,
                            rate_table=rate_table,
                            rate_metric=rate_metric,
                            quality_relation=relation,
                            quality_table=table,
                            quality_metric=metric,
                            points=points,
                        )
                    )
                case malformed:
                    raise TypeError(
                        f"unsupported rate-quality quality {malformed!r}"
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
        for name in (
            "objective",
            "learning_rate",
            "gradient_norm",
            "preparation_seconds",
        )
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
            )
            for series in _mapping_telemetry_series(records, group)
        ),
        *(
            series._replace(name=f"{group}.{series.name}")
            for group in (
                "task_columns_by_source",
                "coefficient_autoembedding_task_columns_by_source",
                "sequence_rate_columns_by_source",
                "source_data_relations",
            )
            for member_name in records[0][group]
            for series in _mapping_telemetry_series(
                tuple(
                    {
                        "training_seconds": record["training_seconds"],
                        member_name: record[group][member_name],
                    }
                    for record in records
                ),
                member_name,
            )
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


def _rate_quality_series_mapping(series: RateQualitySeries) -> dict[str, object]:
    return {
        "member": series.member,
        "checkpoint": series.checkpoint,
        "training_step": series.training_step,
        "training_seconds": series.training_seconds,
        "rate_relation": series.rate_relation,
        "rate_table": series.rate_table,
        "rate_metric": series.rate_metric,
        "quality_relation": series.quality_relation,
        "quality_table": series.quality_table,
        "quality_metric": series.quality_metric,
        "points": [
            {
                "policy": point.policy,
                "critical_epsilon": point.critical_epsilon,
                "child_logit_tail_mass": point.child_logit_tail_mass,
                "conditioning_selected_coefficient_rows": (
                    point.selected_coefficient_rows
                ),
                "conditioning_selected_coefficient_rows_variance": (
                    point.selected_coefficient_rows_variance
                ),
                "quality_mean": point.quality_mean,
                "quality_variance": point.quality_variance,
            }
            for point in series.points
        ],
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

    aggregate_reports = tuple(
        json.loads(Path(path).read_text()) for path in report_paths
    )
    match aggregate_reports:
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
    evaluation_parts = []
    evaluation_figure_parts = []
    evaluation_member_figure_parts = []
    evaluation_family_parts = []
    rate_quality_parts = []
    rate_quality_figure_parts = []
    for member_name, reports in _member_report_collections(
        aggregate_reports
    ):
        member_presentation = _member_trajectory_configuration(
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
        member_families = _evaluation_metric_families(member_evaluation)
        evaluation_family_parts.extend(
            (member_name, family) for family in member_families
        )
        member_output = output / member_name
        member_output.mkdir(parents=True, exist_ok=True)
        family_path = write_metric_grid(
            member_output / "complete_metric_families.png",
            tuple(_metric_family_panel(family) for family in member_families),
            MetricFigureLayout(
                columns=layout.columns,
                rows=(
                    len(member_families) + layout.columns - 1
                ) // layout.columns,
                panel_width=layout.panel_width,
                panel_height=layout.panel_height,
            ),
            heading=(
                f"{member_name} complete retained metric families | "
                "each column self-normalized; median and mean±sigma envelope"
            ),
        )
        evaluation_figure_parts.append(family_path)
        evaluation_member_figure_parts.append((member_name, family_path))
        member_rate_quality = _rate_quality_series(
            member_name,
            reports,
            member_presentation,
        )
        rate_quality_parts.extend(member_rate_quality)
        rate_quality_path = write_metric_grid(
            output / member_name / "initial_middle_final_rate_quality.png",
            tuple(_rate_quality_panel(item) for item in member_rate_quality),
            MetricFigureLayout(
                columns=3,
                rows=3,
                panel_width=layout.panel_width,
                panel_height=layout.panel_height,
            ),
            heading=(
                f"{member_name} coefficient-task rate-quality | "
                "initial, middle, final"
            ),
        )
        rate_quality_figure_parts.append(rate_quality_path)
    evaluation = tuple(evaluation_parts)
    evaluation_figures = tuple(evaluation_figure_parts)
    evaluation_member_figures = tuple(evaluation_member_figure_parts)
    evaluation_families = tuple(evaluation_family_parts)
    rate_quality = tuple(rate_quality_parts)
    rate_quality_figures = tuple(rate_quality_figure_parts)
    telemetry_records = _telemetry_records(telemetry_path)
    match telemetry_records:
        case ():
            raise ValueError(f"training telemetry is empty at {telemetry_path}")
        case _:
            pass
    telemetry = _telemetry_series(telemetry_records)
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
    telemetry_figures = (overview_path,)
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
                "metric_families": [
                    _metric_family_mapping(member, family)
                    for member, family in evaluation_families
                ],
                "complete_metric_family_figures": {
                    member: repository_reference(figure)
                    for member, figure in evaluation_member_figures
                },
                "rate_quality_series": [
                    _rate_quality_series_mapping(item) for item in rate_quality
                ],
                "figures": [
                    repository_reference(path) for path in evaluation_figures
                ]
                + [
                    repository_reference(path) for path in rate_quality_figures
                ],
                "rate_quality_figures": [
                    repository_reference(path) for path in rate_quality_figures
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
