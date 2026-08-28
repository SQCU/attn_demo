"""Training evidence from retained evaluation and optimizer relations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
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
    TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
    TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT,
    TASK_BASIS_TRAINING_TRAJECTORY_FORMAT,
)
from codec.task_basis_training_contract import (
    task_basis_training_contract_sha256,
)
from codec.repository_paths import repository_reference
from tools.direct_style import write_json_atomic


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
    rate_mean: float
    rate_variance: float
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


class ModelFreeBaselineEvidence(NamedTuple):
    basis: str
    panels: tuple[MetricSeries, ...]
    semantics: tuple[Mapping[str, object], ...]


class TrainingOverviewEvidence(NamedTuple):
    figure: Path
    relation: Path
    series: tuple[TelemetryMetricSeries, ...]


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
        x_values=tuple(point.rate_mean for point in series.points),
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
        case {"tables": list()}:
            _append_complete_table_relation_series(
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
        case "coefficient_time":
            family = "coefficient_time"
        case (
            "secondary_document"
            | "secondary_mel_time"
            | "secondary_field_time"
            | "secondary_channel_histogram_time"
        ):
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


def _retained_population_panel_rows(
    axes: Sequence[object],
    coordinates: Sequence[object],
    values: Sequence[object],
) -> tuple[Mapping[str, object], ...]:
    """Reduce only trailing axes while retaining the plotted coordinate."""

    axis_names = tuple(str(axis) for axis in axes)
    coordinate_rows = tuple(
        tuple(float(value) for value in row)
        for row in coordinates
    )
    metric_values = tuple(float(value) for value in values)
    match axis_names:
        case (axis_name,):
            return (
                {
                    "title_suffix": "",
                    "x_label": axis_name.replace("_", " "),
                    "x_values": tuple(row[0] for row in coordinate_rows),
                    "center_values": metric_values,
                    "lower_values": None,
                    "upper_values": None,
                    "fixed_coordinates": {},
                    "reduced_axes": (),
                },
            )
        case (source_axis, trajectory_axis, *reduced_axes):
            grouped: dict[tuple[float, float], list[float]] = {}
            for coordinate, value in zip(
                coordinate_rows,
                metric_values,
                strict=True,
            ):
                grouped.setdefault(
                    (coordinate[0], coordinate[1]),
                    [],
                ).append(value)
            by_source: dict[float, list[tuple[float, float]]] = {}
            for (source_identity, trajectory_coordinate), retained in (
                grouped.items()
            ):
                by_source.setdefault(source_identity, []).append(
                    (
                        trajectory_coordinate,
                        sum(retained) / len(retained),
                    )
                )
            return tuple(
                {
                    "title_suffix": f" | {source_axis}={source_identity:g}",
                    "x_label": trajectory_axis.replace("_", " "),
                    "x_values": tuple(
                        coordinate for coordinate, _value in sorted(rows)
                    ),
                    "center_values": tuple(
                        value for _coordinate, value in sorted(rows)
                    ),
                    "lower_values": None,
                    "upper_values": None,
                    "fixed_coordinates": {source_axis: source_identity},
                    "reduced_axes": tuple(reduced_axes),
                }
                for source_identity, rows in by_source.items()
            )
        case ():
            raise ValueError("retained metric table has no coordinate axes")


def _optional_metric_values(
    values: object,
) -> tuple[float, ...] | None:
    match values:
        case None:
            return None
        case tuple() as retained:
            return tuple(float(value) for value in retained)
        case malformed:
            raise TypeError(f"unsupported metric interval values {malformed!r}")


def _model_free_baseline_evidence(
    relation: Mapping[str, object],
) -> ModelFreeBaselineEvidence:
    """Expose every serialized model-free metric in one bounded panel set."""

    match relation:
        case {
            "basis": str() as basis,
            "tables": list() as tables,
        }:
            pass
        case malformed:
            raise TypeError(
                f"unsupported model-free basis relation {malformed!r}"
            )
    panels = []
    semantics = []
    for table in tables:
        match table:
            case {
                "name": str() as table_name,
                "axes": list() as axes,
                "population_retained": bool() as population_retained,
                "population_row_count": int() as population_row_count,
                "coordinates": list() as coordinates,
                "columns": Mapping() as columns,
                "distributions": Mapping() as distributions,
            }:
                pass
            case malformed:
                raise TypeError(
                    f"unsupported model-free metric table {malformed!r}"
                )
        for metric, distribution in distributions.items():
            metric_name = str(metric)
            match population_retained, metric_name in columns:
                case True, True:
                    match columns[metric_name]:
                        case list() as values:
                            pass
                        case malformed:
                            raise TypeError(
                                "retained model-free metric column is not a "
                                f"list: {malformed!r}"
                            )
                    panel_rows = _retained_population_panel_rows(
                        axes,
                        coordinates,
                        values,
                    )
                    value_semantic = (
                        "exact_value_or_named_arithmetic_mean_over_"
                        "trailing_coordinates"
                    )
                case False, False:
                    mean, variance = _distribution_moments(distribution)
                    deviation = math.sqrt(max(variance, 0.0))
                    panel_rows = (
                        {
                            "title_suffix": "",
                            "x_label": "population distribution",
                            "x_values": (0.0,),
                            "center_values": (mean,),
                            "lower_values": (mean - deviation,),
                            "upper_values": (mean + deviation,),
                            "fixed_coordinates": {},
                            "reduced_axes": tuple(str(axis) for axis in axes),
                        },
                    )
                    value_semantic = (
                        "mean_with_population_standard_deviation"
                    )
                case unsupported:
                    raise TypeError(
                        "model-free retained population and metric column "
                        f"disagree for {table_name}.{metric_name}: "
                        f"{unsupported!r}"
                    )
            for row in panel_rows:
                panels.append(
                    MetricSeries(
                        title=(
                            f"{table_name} | {metric_name}"
                            f"{row['title_suffix']}"
                        ),
                        x_label=str(row["x_label"]),
                        x_values=tuple(row["x_values"]),
                        center_values=tuple(row["center_values"]),
                        lower_values=_optional_metric_values(
                            row["lower_values"]
                        ),
                        upper_values=_optional_metric_values(
                            row["upper_values"]
                        ),
                    )
                )
                semantics.append(
                    {
                        "panel_ordinal": len(panels) - 1,
                        "table": table_name,
                        "metric": metric_name,
                        "population_axes": tuple(str(axis) for axis in axes),
                        "population_row_count": population_row_count,
                        "population_retained": population_retained,
                        "x_semantic": row["x_label"],
                        "fixed_coordinates": row["fixed_coordinates"],
                        "reduced_axes": row["reduced_axes"],
                        "value_semantic": value_semantic,
                    }
                )
    return ModelFreeBaselineEvidence(
        basis=basis,
        panels=tuple(panels),
        semantics=tuple(semantics),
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
            str(output["policy"]),
            float(output["critical_epsilon"]),
            float(output["child_logit_tail_mass"]),
            _serialized_metric_relation_schema(output["task_relation"]),
            _serialized_metric_relation_schema(
                output["coefficient_autoembedding_relation"]
            ),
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
                dict(training_state) == dict(aggregate_training_state),
                retained_member == member_name,
                dict(retained_source_contract) == dict(source_contract),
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
        case (first, *remaining):
            complete = (first,) + tuple(remaining)
    identities = []
    retained = []
    for report in complete:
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
                                dict(contract),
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
    return point.rate_mean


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
                rate_mean=rate_mean,
                rate_variance=rate_variance,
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
                "qualities": list() as quality_values,
            }
        }:
            qualities = tuple(quality_values)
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


def _telemetry_path_value(
    record: Mapping[str, object],
    path: tuple[str, ...],
):
    value: object = record
    for name in path:
        match value:
            case Mapping() as mapping:
                value = mapping.get(name)
            case _:
                return None
    return value


def _nested_telemetry_series(
    records: tuple[Mapping[str, object], ...],
    path: tuple[str, ...],
) -> tuple[TelemetryMetricSeries, ...]:
    observations = []
    for record in records:
        match _telemetry_path_value(record, path):
            case None:
                pass
            case value:
                observations.append((record, value))
    match tuple(observations):
        case ():
            return ()
        case ((_, first), *_):
            pass
    times = tuple(
        float(record["training_seconds"]) for record, _ in observations
    )
    name = ".".join(path)
    match first:
        case {"mean": float() | int(), "variance": float() | int()}:
            return (
                TelemetryMetricSeries(
                    name,
                    times,
                    tuple(
                        float(value["mean"])
                        for _record, value in observations
                    ),
                    tuple(
                        float(value["variance"])
                        for _record, value in observations
                    ),
                ),
            )
        case Mapping() as mapping:
            return tuple(
                series
                for child in mapping
                for series in _nested_telemetry_series(
                    records,
                    path + (str(child),),
                )
            )
        case bool():
            return ()
        case float() | int():
            return (
                TelemetryMetricSeries(
                    name,
                    times,
                    tuple(
                        float(value) for _record, value in observations
                    ),
                    None,
                ),
            )
        case values:
            raise TypeError(
                f"unsupported telemetry column {name}: {values!r}"
            )


def _telemetry_series(
    records: tuple[Mapping[str, object], ...],
    names: Sequence[str],
    status: Literal["in_progress", "complete"],
) -> tuple[TelemetryMetricSeries, ...]:
    retained = []
    for declared_name in names:
        path = tuple(str(declared_name).split("."))
        match _nested_telemetry_series(records, path), status:
            case (TelemetryMetricSeries(name=observed_name) as series,), _:
                match observed_name == declared_name:
                    case True:
                        retained.append(series)
                    case False:
                        raise ValueError(
                            "training overview column resolved to a different "
                            f"telemetry series: {declared_name!r} produced "
                            f"{observed_name!r}"
                        )
            case (), "in_progress":
                pass
            case (produced, _):
                raise ValueError(
                    "training overview column must name exactly one retained "
                    f"telemetry series: {declared_name!r} produced {produced!r}"
                )
    return tuple(retained)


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
                "rate_mean": point.rate_mean,
                "rate_variance": point.rate_variance,
                "quality_mean": point.quality_mean,
                "quality_variance": point.quality_variance,
            }
            for point in series.points
        ],
    }


def _model_free_semantic_role(basis: str) -> str:
    match basis:
        case "haar_coefficient_storage_roundtrip_v1":
            return (
                "source_owned_haar_coefficient_pack_unpack_storage_"
                "roundtrip_without_analysis_synthesis_or_autoencoder"
            )
        case "source_assigned_audio_chirplet_frame_roundtrip_v2":
            return "source_analysis_and_exact_dual_synthesis_without_autoencoder"
        case "finite_product_motion_chirplet_exact_dual_chromatic_field":
            return "source_analysis_and_exact_dual_synthesis_without_autoencoder"
        case (
            "finite_product_pulse_echo_chirplet_exact_dual_receiver_field"
        ):
            return "source_analysis_and_exact_dual_synthesis_without_autoencoder"
        case unsupported:
            raise ValueError(
                f"model-free semantic role is undeclared for {unsupported!r}"
            )


def _overview_panels(
    series: tuple[TelemetryMetricSeries, ...],
) -> tuple[MetricSeries, ...]:
    return tuple(_telemetry_panel(item) for item in series)


def _write_training_overview(
    telemetry_path: str | Path,
    output_directory: str | Path,
    presentation: Mapping[str, object],
    *,
    status: Literal["in_progress", "complete"],
    incomplete_tail: Literal["reject", "ignore"],
    invocation_sha256: str | None,
) -> TrainingOverviewEvidence:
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
        status,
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
        _overview_panels(telemetry),
        MetricFigureLayout(
            columns=layout.columns,
            rows=(len(telemetry) + layout.columns - 1) // layout.columns,
            panel_width=layout.panel_width,
            panel_height=layout.panel_height,
        ),
        heading="Training loss, task behavior, and data transport",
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
    return TrainingOverviewEvidence(
        overview_path,
        telemetry_relation_path,
        telemetry,
    )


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
    ).relation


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
    evaluation_figure_parts = []
    evaluation_member_figure_parts = []
    evaluation_family_parts = []
    rate_quality_parts = []
    rate_quality_figure_parts = []
    model_free_baseline_parts = []
    model_free_baseline_figure_parts = []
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
        model_free_baseline = _model_free_baseline_evidence(
            reports[-1]["model_free_basis_relation"]
        )
        match model_free_baseline.panels:
            case ():
                raise ValueError(
                    f"model-free basis relation has no metrics for {member_name}"
                )
            case baseline_panels:
                pass
        model_free_baseline_path = write_metric_grid(
            member_output / "model_free_basis_baseline.png",
            baseline_panels,
            MetricFigureLayout(
                columns=layout.columns,
                rows=(
                    len(baseline_panels) + layout.columns - 1
                ) // layout.columns,
                panel_width=layout.panel_width,
                panel_height=layout.panel_height,
            ),
            heading=(
                f"{member_name} model-free basis baseline | "
                f"{model_free_baseline.basis}"
            ),
        )
        model_free_baseline_parts.append(
            (
                member_name,
                reports[-1],
                model_free_baseline,
                model_free_baseline_path,
            )
        )
        model_free_baseline_figure_parts.append(model_free_baseline_path)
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
                rows=(len(member_rate_quality) + 2) // 3,
                panel_width=layout.panel_width,
                panel_height=layout.panel_height,
            ),
            heading=(
                f"{member_name} task rate-quality | "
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
    model_free_baselines = tuple(model_free_baseline_parts)
    model_free_baseline_figures = tuple(model_free_baseline_figure_parts)
    overview = _write_training_overview(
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
                "model_free_basis_baselines": {
                    member: {
                        "basis": baseline.basis,
                        "semantic_role": _model_free_semantic_role(
                            baseline.basis
                        ),
                        "serialized_relation_carrier_checkpoint": report[
                            "checkpoint"
                        ],
                        "figure": repository_reference(figure),
                        "panels": list(baseline.semantics),
                    }
                    for member, report, baseline, figure in model_free_baselines
                },
                "rate_quality_series": [
                    _rate_quality_series_mapping(item) for item in rate_quality
                ],
                "figures": [
                    repository_reference(path) for path in evaluation_figures
                ]
                + [
                    repository_reference(path) for path in rate_quality_figures
                ]
                + [
                    repository_reference(path)
                    for path in model_free_baseline_figures
                ],
                "rate_quality_figures": [
                    repository_reference(path) for path in rate_quality_figures
                ],
                "training_telemetry_relation": repository_reference(
                    overview.relation
                ),
        },
        indent=2,
    )
    return path


__all__ = [
    "write_task_basis_training_overview",
    "write_task_basis_training_trajectory",
]
