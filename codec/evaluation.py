"""Task-basis metric arrival evaluation, report parsing, evidence receipts, and training trajectories."""


from __future__ import annotations


from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Literal, NamedTuple

import torch

from codec.experiment import (
    ROOT,
    budget_from_value,
    budget_mapping,
    pdf_from_value,
    repository_reference,
    selection_mapping,
)
from codec.metrics import (
    TextTerminalMetricsReceipt,
    text_terminal_metrics_receipt,
)
from codec.presentation import (
    DifferenceColor,
    IMAGE_DIFFERENCE_COLOR,
    MetricFigureLayout,
    MetricSeries,
    TASK_BASIS_EVALUATION_FORMAT,
    TASK_BASIS_EVALUATION_SERIES_FORMAT,
    TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT,
    TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
    TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT,
    TASK_BASIS_TRAINING_TRAJECTORY_FORMAT,
    TEMPORAL_DIFFERENCE_COLOR,
    metric_figure_layout_from_mapping,
    selection_from_value,
    task_basis_member_presentation,
    write_metric_grid,
)
from codec.runtime import (
    CudaTypedTensorArrivalQueue,
    TypedTensorReceipt,
)
from src.artifact_publication import write_json_atomic
from src.data.header import (
    PackedTaskMetricCoordinateRows,
    TaskMetricRelation,
    TaskMetricTable,
    canonical_json_sha256,
    concatenate_packed_task_metric_coordinate_rows,
)
from src.data.task_basis_types import (
    Budget,
    PDF,
    Selection,
)
from src.literal_json import literal_json_loads
from src.literal_numeric import (
    literal_boolean,
    literal_fields,
    literal_integer,
    literal_integer_list,
    literal_mapping,
    literal_real,
    literal_string,
    literal_string_list,
)


# --- task_basis_evaluation_reports ---

EVALUATION_SERIES_CHECKPOINT_NAMES = ("initial", "middle", "final")

QualityMetricCase = Literal[
    "mse",
    "channel_histogram_kl",
    "spatial",
    "color_distribution",
]


def quality_metric_case(
    name: str,
    *,
    required: bool = True,
) -> QualityMetricCase | None:
    """Classify one admitted quality metric, optionally returning no match."""

    match name, tuple(name.split("_")):
        case "total_coefficient_mse", _:
            return "mse"
        case _, ("error", "after", *_, "mse"):
            return "mse"
        case "coefficient_histogram_kl", _:
            return "channel_histogram_kl"
        case _, ("channel", "histogram", "kl", "after", *_):
            return "channel_histogram_kl"
        case _, ("spatial", "correlation", "error", "after", *_):
            return "spatial"
        case _, ("gradient", "cosine", "error", "after", *_):
            return "spatial"
        case _, (
            "color" | "chroma",
            "histogram",
            "kl" | "w1" | "conditioning",
            "after",
            *_,
        ):
            return "color_distribution"
        case unsupported:
            match required:
                case False:
                    return None
                case True:
                    raise ValueError(
                        "ordinary evaluation retained a disallowed quality "
                        f"metric: {unsupported!r}"
                    )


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
    selection: Selection[PDF, Budget]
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
                        literal_string_list(axes, f"{scope} axes"),
                        literal_boolean(
                            population_retained_value,
                            f"{scope} population retention",
                        ),
                        literal_integer(
                            population_row_count_value,
                            f"{scope} population row count",
                        ),
                        tuple(coordinates),
                        literal_string_list(list(columns), f"{scope} columns"),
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
        literal_string_list(retained_tables, f"{scope} retained tables"),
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
        literal_integer_list(requested, "requested representative source identity"),
        literal_integer_list(published, "published representative source identity"),
        literal_string_list(artifact_cases, "source-form artifact cases"),
    )


def _evaluation_selection_report(value: object) -> EvaluationSelectionReport:
    match value:
        case {
            "pdf": pdf_value,
            "selection_replay_seed": selection_replay_seed_value,
            "task_relation": task_relation_value,
            "secondary_synthesis_relation": secondary_relation_value,
            "representative_artifact_publication": publication_value,
            "artifacts": list() as artifacts,
            "budget": budget_value,
            **remaining,
        } if not remaining:
            pass
        case malformed:
            raise TypeError(f"member evaluation output is malformed: {malformed!r}")
    budget = budget_from_value(
        budget_value,
        "evaluation",
    )
    match budget_value == budget_mapping(budget):
        case True:
            pass
        case False:
            raise TypeError(
                f"member evaluation budget is not canonical: {budget_value!r}"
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
        Selection(
            pdf_from_value(
                pdf_value,
                "evaluation",
            ),
            budget,
        ),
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
    retained = literal_fields(
        values,
        "aggregate evaluation report",
        strings=(
            "format",
            "checkpoint_format",
            "checkpoint",
            "checkpoint_configuration_reference",
            "training_contract_sha256",
            "basis_execution",
            "basis",
            "evaluation_scope",
        ),
        integers=("source_member_count",),
        string_lists=("source_member_names",),
        mappings=(
            "training_state",
            "model_contract",
            "training_contract",
            "resolved_training_contract",
            "checkpoint_model_state_finiteness",
            "member_reports",
        ),
    )
    member_names = retained["source_member_names"]
    member_reports_value = retained["member_reports"]
    contract = retained["resolved_training_contract"]
    binding = EvaluationCheckpointBinding(
        retained["checkpoint_format"],
        retained["checkpoint"],
        retained["training_contract_sha256"],
        retained["training_state"],
    )
    match (
        retained["format"] == TASK_BASIS_EVALUATION_FORMAT,
        retained["source_member_count"],
        tuple(member_reports_value),
        all(type(reference) is str for reference in member_reports_value.values()),
        canonical_json_sha256(contract) == binding.training_contract_sha256,
    ):
        case True, count, names, True, True if (
            count == len(member_names) and names == member_names
        ):
            return EvaluationAggregateReport(
                path,
                binding,
                contract,
                retained["evaluation_scope"],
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
    retained = literal_fields(
        values,
        "member evaluation report",
        strings=(
            "format",
            "checkpoint_format",
            "checkpoint",
            "checkpoint_configuration_reference",
            "training_contract_sha256",
            "basis_execution",
            "source_member",
            "basis",
        ),
        lists=("outputs",),
        mappings=(
            "training_state",
            "source_contract",
            "interpretation",
        ),
        any_fields=("source_identities",),
    )
    match (
        retained["format"] == TASK_BASIS_EVALUATION_FORMAT,
        retained["checkpoint_format"] == aggregate.checkpoint_binding.checkpoint_format,
        retained["checkpoint"] == aggregate.checkpoint_binding.checkpoint,
        retained["training_contract_sha256"]
        == aggregate.checkpoint_binding.training_contract_sha256,
        retained["training_state"] == aggregate.checkpoint_binding.training_state,
        retained["source_member"] == member_name,
        retained["source_contract"] == source_members[member_name],
    ):
        case True, True, True, True, True, True, True:
            return EvaluationMemberReport(
                aggregate.checkpoint_binding,
                retained["basis"],
                tuple(
                    _evaluation_selection_report(output)
                    for output in retained["outputs"]
                ),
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


# --- task_basis_evaluation ---

class _TaskMetricTableSchema(NamedTuple):
    """Table identity shared intact by device layout and host receipt."""

    name: str
    axis_names: tuple[str, ...]
    metric_names: tuple[str, ...]


class _TaskMetricRelationSchema(NamedTuple):
    """Relation identity shared intact by device layout and host receipt."""

    basis_name: str
    retained_population_tables: tuple[str, ...]


class TaskMetricTableHostReceipt(NamedTuple):
    """Compact host arrival for one device metric table."""

    schema: _TaskMetricTableSchema
    population_row_count: int
    axis_coordinates: PackedTaskMetricCoordinateRows
    metric_columns: torch.Tensor
    finite_counts: torch.Tensor
    undefined_counts: torch.Tensor
    finite_sums: torch.Tensor
    finite_square_sums: torch.Tensor
    minimums: torch.Tensor
    maximums: torch.Tensor


class TaskMetricRelationHostReceipt(NamedTuple):
    """Retained rows plus sufficient statistics for suppressed populations."""

    schema: _TaskMetricRelationSchema
    tables: tuple[TaskMetricTableHostReceipt, ...]


class _ArrivalTensorLayout(NamedTuple):
    """Shape and typed-buffer span for one intact tensor operand."""

    shape: tuple[int, ...]
    span: tuple[int, int]


class _CoordinateArrivalLayout(NamedTuple):
    """Arrival layout aligned field-for-field with metric coordinates."""

    values: _ArrivalTensorLayout
    row_offsets: _ArrivalTensorLayout
    axis_positions: _ArrivalTensorLayout


class TaskMetricTableArrivalLayout(NamedTuple):
    """Host-independent offsets for one table in two typed arrivals."""

    schema: _TaskMetricTableSchema
    population_row_count: int
    axis_coordinates: _CoordinateArrivalLayout
    metric_column_shape: tuple[int, int]
    metric_column_span: tuple[int, int]
    count_span: tuple[int, int]
    statistic_span: tuple[int, int]


class TaskMetricRelationArrivalLayout(NamedTuple):
    """Literal packing layout for one task-metric relation arrival."""

    schema: _TaskMetricRelationSchema
    tables: tuple[TaskMetricTableArrivalLayout, ...]
    integer_length: int
    floating_length: int


_TASK_METRIC_SUMMARY_CHUNK_ROWS = 65536


def _retained_task_metric_coordinates(
    coordinates: PackedTaskMetricCoordinateRows,
    retain_population: bool,
) -> PackedTaskMetricCoordinateRows:
    """Select the exact coordinate payload retained by one arrival."""

    match retain_population:
        case True:
            return coordinates
        case False:
            return coordinates._replace(
                values=coordinates.values[:0],
                row_offsets=coordinates.row_offsets[:1],
                axis_positions=coordinates.axis_positions[:0],
            )


def _coordinate_rows_arrival_layout(
    coordinates: PackedTaskMetricCoordinateRows,
    integer_offset: int,
) -> tuple[_CoordinateArrivalLayout, int]:
    """Lay out one coordinate product without transcribing its fields."""

    fields = []
    for values in coordinates:
        shape = tuple(values.shape)
        span = (integer_offset, integer_offset + math.prod(shape))
        fields.append(_ArrivalTensorLayout(shape=shape, span=span))
        integer_offset = span[1]
    return _CoordinateArrivalLayout(*fields), integer_offset


def _task_metric_relation_arrival_layout(
    relation: TaskMetricRelation,
) -> TaskMetricRelationArrivalLayout:
    integer_offset = 0
    floating_offset = 0
    tables = []
    for table in relation.tables:
        coordinates = table.axis_coordinates
        population_row_count = coordinates.row_offsets.shape[0] - 1
        metric_count = table.metric_columns.shape[1]
        retain_population = table.name in relation.retained_population_tables
        arrival_coordinates = _retained_task_metric_coordinates(
            coordinates,
            retain_population,
        )
        axis_coordinates, integer_offset = _coordinate_rows_arrival_layout(
            arrival_coordinates,
            integer_offset,
        )
        match retain_population:
            case True:
                metric_column_shape = (population_row_count, metric_count)
            case False:
                metric_column_shape = (0, metric_count)
        count_span = (integer_offset, integer_offset + metric_count * 2)
        integer_offset = count_span[1]
        metric_column_span = (
            floating_offset,
            floating_offset
            + metric_column_shape[0] * metric_column_shape[1],
        )
        floating_offset = metric_column_span[1]
        statistic_span = (
            floating_offset,
            floating_offset + metric_count * 4,
        )
        floating_offset = statistic_span[1]
        tables.append(
            TaskMetricTableArrivalLayout(
                schema=_TaskMetricTableSchema(
                    name=table.name,
                    axis_names=table.axis_names,
                    metric_names=table.metric_names,
                ),
                population_row_count=population_row_count,
                axis_coordinates=axis_coordinates,
                metric_column_shape=metric_column_shape,
                metric_column_span=metric_column_span,
                count_span=count_span,
                statistic_span=statistic_span,
            )
        )
    return TaskMetricRelationArrivalLayout(
        schema=_TaskMetricRelationSchema(
            basis_name=relation.basis_name,
            retained_population_tables=relation.retained_population_tables,
        ),
        tables=tuple(tables),
        integer_length=integer_offset,
        floating_length=floating_offset,
    )


def _bounded_metric_column_device_summary(
    column: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce one column without a population-sized float64 widening."""

    finite_count = torch.zeros((), dtype=torch.int64, device=column.device)
    finite_sum = torch.zeros((), dtype=torch.float64, device=column.device)
    finite_square_sum = torch.zeros_like(finite_sum)
    minimum = torch.full_like(finite_sum, torch.inf)
    maximum = torch.full_like(finite_sum, -torch.inf)
    for begin in range(
        0,
        column.shape[0],
        _TASK_METRIC_SUMMARY_CHUNK_ROWS,
    ):
        chunk = column.narrow(
            0,
            begin,
            min(
                _TASK_METRIC_SUMMARY_CHUNK_ROWS,
                column.shape[0] - begin,
            ),
        )
        finite = torch.isfinite(chunk)
        finite_values = torch.masked_select(chunk, finite).to(torch.float64)
        finite_with_minimum_sentinel = torch.cat(
            (finite_values, finite_values.new_full((1,), torch.inf))
        )
        finite_with_maximum_sentinel = torch.cat(
            (finite_values, finite_values.new_full((1,), -torch.inf))
        )
        finite_count = finite_count + finite.sum(dtype=torch.int64)
        finite_sum = finite_sum + finite_values.sum()
        finite_square_sum = finite_square_sum + finite_values.square().sum()
        minimum = torch.minimum(
            minimum,
            finite_with_minimum_sentinel.amin(),
        )
        maximum = torch.maximum(
            maximum,
            finite_with_maximum_sentinel.amax(),
        )
    return (
        torch.stack(
            (
                finite_count,
                finite_count.new_tensor(column.shape[0]) - finite_count,
            )
        ),
        torch.stack(
            (finite_sum, finite_square_sum, minimum, maximum)
        ),
    )


def _task_metric_table_device_statistics(
    table: TaskMetricTable,
) -> tuple[torch.Tensor, torch.Tensor]:
    summaries = tuple(
        _bounded_metric_column_device_summary(
            table.metric_columns[:, metric_position].detach()
        )
        for metric_position in range(table.metric_columns.shape[1])
    )
    match summaries:
        case ():
            counts = torch.empty(
                (0,),
                dtype=torch.int64,
                device=table.metric_columns.device,
            )
            statistics = torch.empty(
                (0,),
                dtype=torch.float64,
                device=table.metric_columns.device,
            )
        case _:
            counts = torch.stack(
                tuple(summary_counts for summary_counts, _ in summaries)
            ).transpose(0, 1).reshape(-1)
            statistics = torch.stack(
                tuple(summary_statistics for _, summary_statistics in summaries)
            ).transpose(0, 1).reshape(-1)
    return counts, statistics


def _copy_tensor_into_arrival_span(
    destination: torch.Tensor,
    span: tuple[int, int],
    source: torch.Tensor,
) -> None:
    destination.narrow(0, span[0], span[1] - span[0]).view(
        source.shape
    ).copy_(source.detach())


def _tensor_from_arrival_span(
    values: torch.Tensor,
    span: tuple[int, int],
    shape: tuple[int, ...],
) -> torch.Tensor:
    """View one typed arrival span through its retained table shape."""

    return values.narrow(0, span[0], span[1] - span[0]).view(shape)


def publish_task_metric_relation(
    queue: CudaTypedTensorArrivalQueue,
    context: object,
    relation: TaskMetricRelation,
) -> None:
    """Pack one metric relation through the shared typed arrival queue."""

    layout = _task_metric_relation_arrival_layout(relation)
    integer_write, floating_write = queue.acquire(
        layout.integer_length,
        layout.floating_length,
    )
    stream = torch.cuda.current_stream(integer_write.tensor.device)
    with torch.cuda.stream(stream):
        for table, table_layout in zip(
            relation.tables,
            layout.tables,
            strict=True,
        ):
            retain_population = (
                table.name in relation.retained_population_tables
            )
            arrival_coordinates = _retained_task_metric_coordinates(
                table.axis_coordinates,
                retain_population,
            )
            for tensor_layout, values in zip(
                table_layout.axis_coordinates,
                arrival_coordinates,
                strict=True,
            ):
                _copy_tensor_into_arrival_span(
                    integer_write.tensor,
                    tensor_layout.span,
                    values,
                )
            match retain_population:
                case True:
                    _copy_tensor_into_arrival_span(
                        floating_write.tensor,
                        table_layout.metric_column_span,
                        table.metric_columns,
                    )
                case False:
                    pass
            counts, statistics = _task_metric_table_device_statistics(table)
            _copy_tensor_into_arrival_span(
                integer_write.tensor,
                table_layout.count_span,
                counts,
            )
            _copy_tensor_into_arrival_span(
                floating_write.tensor,
                table_layout.statistic_span,
                statistics,
            )
    queue.publish(context, layout, (integer_write, floating_write), stream)


def consume_task_metric_relation_receipt(
    receipt: TypedTensorReceipt,
) -> tuple[object, TaskMetricRelationHostReceipt]:
    """Decode one shared typed receipt through its metric wire layout."""

    match receipt.layout:
        case TaskMetricRelationArrivalLayout() as arrival_layout:
            pass
        case malformed:
            raise TypeError(
                f"task metric receipt has a foreign layout {malformed!r}"
            )
    integers = receipt.integers
    floating = receipt.floating
    tables = []
    for layout in arrival_layout.tables:
        metric_count = len(layout.schema.metric_names)
        counts = integers.narrow(
            0,
            layout.count_span[0],
            layout.count_span[1] - layout.count_span[0],
        )
        statistics = floating.narrow(
            0,
            layout.statistic_span[0],
            layout.statistic_span[1] - layout.statistic_span[0],
        )
        tables.append(
            TaskMetricTableHostReceipt(
                schema=layout.schema,
                population_row_count=layout.population_row_count,
                axis_coordinates=PackedTaskMetricCoordinateRows(
                    *(
                        _tensor_from_arrival_span(
                            integers,
                            tensor_layout.span,
                            tensor_layout.shape,
                        )
                        for tensor_layout in layout.axis_coordinates
                    )
                ),
                metric_columns=_tensor_from_arrival_span(
                    floating,
                    layout.metric_column_span,
                    layout.metric_column_shape,
                ),
                finite_counts=counts[:metric_count],
                undefined_counts=counts[metric_count:],
                finite_sums=statistics[:metric_count],
                finite_square_sums=statistics[
                    metric_count : metric_count * 2
                ],
                minimums=statistics[metric_count * 2 : metric_count * 3],
                maximums=statistics[metric_count * 3 :],
            )
        )
    return receipt.context, TaskMetricRelationHostReceipt(
        schema=arrival_layout.schema,
        tables=tuple(tables),
    )


def concatenate_task_metric_relation_receipts(
    relations: Sequence[TaskMetricRelationHostReceipt],
) -> TaskMetricRelationHostReceipt:
    """Combine host receipts without reconstructing suppressed populations."""

    first = relations[0]

    def stacked_table_field(table_index: int, field: str) -> torch.Tensor:
        return torch.stack(
            tuple(
                getattr(relation.tables[table_index], field)
                for relation in relations
            )
        )

    summed_fields = (
        "finite_counts",
        "undefined_counts",
        "finite_sums",
        "finite_square_sums",
    )
    extrema = (
        ("minimums", "amin"),
        ("maximums", "amax"),
    )
    return first._replace(
        tables=tuple(
            first_table._replace(
                population_row_count=sum(
                    relation.tables[table_index].population_row_count
                    for relation in relations
                ),
                axis_coordinates=concatenate_packed_task_metric_coordinate_rows(
                    tuple(
                        relation.tables[table_index].axis_coordinates
                        for relation in relations
                    )
                ),
                metric_columns=torch.cat(
                    tuple(
                        relation.tables[table_index].metric_columns
                        for relation in relations
                    )
                ),
                **{
                    field: stacked_table_field(table_index, field).sum(0)
                    for field in summed_fields
                },
                **{
                    field: getattr(
                        stacked_table_field(table_index, field),
                        reduction,
                    )(0)
                    for field, reduction in extrema
                },
            )
            for table_index, first_table in enumerate(first.tables)
        ),
    )


def _metric_distribution_from_receipt(
    table: TaskMetricTableHostReceipt,
    metric_position: int,
    *,
    retain_values: bool,
) -> dict[str, object]:
    count = int(table.finite_counts[metric_position])
    undefined_count = int(table.undefined_counts[metric_position])
    match count:
        case 0:
            return {
                "count": 0,
                "undefined_count": undefined_count,
                "values_retained": retain_values,
                "values": [],
            }
        case _:
            match retain_values:
                case True:
                    retained_values = table.metric_columns[
                        torch.isfinite(table.metric_columns[:, metric_position]),
                        metric_position,
                    ].tolist()
                case False:
                    retained_values = []
            mean = float(table.finite_sums[metric_position]) / count
            variance = max(
                float(table.finite_square_sums[metric_position]) / count
                - mean * mean,
                0.0,
            )
            return {
                "count": count,
                "undefined_count": undefined_count,
                "mean": mean,
                "variance": variance,
                "minimum": float(table.minimums[metric_position]),
                "maximum": float(table.maximums[metric_position]),
                "values_retained": retain_values,
                "values": retained_values,
            }


def _serialized_task_metric_coordinate_rows(
    table: TaskMetricTableHostReceipt,
) -> list[dict[str, int]]:
    """Serialize each ragged coordinate row by its declared axis identity."""

    coordinates = table.axis_coordinates
    return [
        {
            table.schema.axis_names[int(axis_position)]: int(value)
            for axis_position, value in zip(
                coordinates.axis_positions[begin:end],
                coordinates.values[begin:end],
                strict=True,
            )
        }
        for begin, end in zip(
            coordinates.row_offsets[:-1],
            coordinates.row_offsets[1:],
            strict=True,
        )
    ]


def serialize_task_basis_quality_relation(
    relation: TaskMetricRelationHostReceipt,
) -> dict[str, object]:
    """Retain every explicitly admitted end-to-end quality population."""

    match relation:
        case TaskMetricRelationHostReceipt(
            schema=_TaskMetricRelationSchema(
                basis_name=basis_name,
                retained_population_tables=retained_population_tables,
            ),
            tables=tables,
        ):
            pass
        case malformed:
            raise TypeError(
                "task quality serialization requires a consumed host arrival, "
                f"not {malformed!r}"
            )
    output = []
    retained_table_names = []
    for table in tables:
        metric_positions = tuple(
            position
            for position, name in enumerate(table.schema.metric_names)
            if quality_metric_case(name, required=False) is not None
        )
        match metric_positions:
            case ():
                pass
            case positions:
                retain_population = (
                    table.schema.name in retained_population_tables
                )
                match retain_population:
                    case True:
                        retained_table_names.append(table.schema.name)
                        coordinates = _serialized_task_metric_coordinate_rows(
                            table
                        )
                        columns = {
                            table.schema.metric_names[position]: [
                                value if math.isfinite(value) else None
                                for value in table.metric_columns[:, position].tolist()
                            ]
                            for position in positions
                        }
                    case False:
                        coordinates = []
                        columns = {}
                output.append(
                    {
                        "name": table.schema.name,
                        "axes": list(table.schema.axis_names),
                        "population_retained": retain_population,
                        "population_row_count": table.population_row_count,
                        "coordinates": coordinates,
                        "columns": columns,
                        "distributions": {
                            table.schema.metric_names[position]: (
                                _metric_distribution_from_receipt(
                                    table,
                                    position,
                                    retain_values=retain_population,
                                )
                            )
                            for position in positions
                        },
                    }
                )
    return {
        "basis": basis_name,
        "retained_population_tables": retained_table_names,
        "tables": output,
    }


# --- task_basis_evidence_receipt ---

class _QualityColumn(NamedTuple):
    table: str
    metric: str
    metric_case: QualityMetricCase


class _TrajectoryMetricIdentity(NamedTuple):
    relation: str
    table: str
    selection: Selection[PDF, Budget]
    selection_replay_seed: int
    metric: str
    metric_case: QualityMetricCase


class AggregateEvidence(NamedTuple):
    references: tuple[Path, ...]
    member_names: tuple[str, ...]
    trajectory_metrics: tuple[_TrajectoryMetricIdentity, ...]


class _MemberReportEvidence(NamedTuple):
    references: tuple[Path, ...]
    trajectory_metrics: tuple[_TrajectoryMetricIdentity, ...]


class TaskBasisArtifactReceipt(NamedTuple):
    """Literal source case, selection coordinate, and retained artifact paths."""

    source_case: str
    publication_case: Literal["model_reconstruction"]
    selection: Selection[PDF, Budget]
    selection_replay_seed: int
    difference_color: DifferenceColor
    source_identities: tuple[int, ...]
    paths: tuple[Path, ...]
    terminal_text_metrics: TextTerminalMetricsReceipt | None


class _RepresentativeArtifactReceipt(NamedTuple):
    source_identity: int
    paths: tuple[Path, ...]


_REPRESENTATIVE_COMMON_STRINGS = ("case", "representative")
_REPRESENTATIVE_COMMON_INTEGERS = ("source_identity", "document_index")
_REPRESENTATIVE_COMMON_REALS = ("difference_denominator",)
_REPRESENTATIVE_SCHEMAS = (
    (
        IMAGE_DIFFERENCE_COLOR,
        True,
        _REPRESENTATIVE_COMMON_STRINGS + ("rgb_histogram_figure",),
        _REPRESENTATIVE_COMMON_INTEGERS,
        _REPRESENTATIVE_COMMON_REALS,
        ("source_form_images",),
        ("native_shape", "display_shape"),
    ),
    (
        TEMPORAL_DIFFERENCE_COLOR,
        False,
        _REPRESENTATIVE_COMMON_STRINGS,
        _REPRESENTATIVE_COMMON_INTEGERS + ("frame_count", "frame_rate"),
        _REPRESENTATIVE_COMMON_REALS,
        ("source_form_videos",),
        (),
    ),
    (
        TEMPORAL_DIFFERENCE_COLOR,
        False,
        _REPRESENTATIVE_COMMON_STRINGS
        + ("target_audio", "reconstruction_audio", "difference_video"),
        _REPRESENTATIVE_COMMON_INTEGERS
        + (
            "target_sample_rate",
            "reconstruction_sample_rate",
            "target_sample_count",
            "reconstruction_sample_count",
            "target_channel_count",
            "reconstruction_channel_count",
            "difference_video_frame_count",
            "difference_video_frame_rate",
        ),
        _REPRESENTATIVE_COMMON_REALS,
        (),
        (),
    ),
)
_SERIES_FIELDS = (
    ("mse", "mse_series"),
    ("channel_histogram_kl", "channel_histogram_kl_series"),
    ("spatial", "spatial_series"),
    ("color_distribution", "color_distribution_series"),
)


def _relative_reference(reference: object) -> Path:
    return Path(repository_reference(reference, require_relative=True))


def _presentation_reference(reference: object, root: Path) -> Path:
    path = _relative_reference(reference)
    if not path.is_relative_to(root):
        raise ValueError(
            f"evaluation artifact {path} is outside presentation root {root}"
        )
    return path


def _mapping_paths(
    values: Mapping[str, object],
    names: Sequence[str],
) -> tuple[Path, ...]:
    if tuple(values) != tuple(names):
        raise ValueError(
            f"evaluation mapping keys are not {tuple(names)!r}: {tuple(values)!r}"
        )
    return tuple(_relative_reference(values[name]) for name in names)


def _require_positive_shape(value: object, scope: str) -> None:
    match value:
        case [height_value, width_value]:
            height = literal_integer(height_value, f"{scope} height")
            width = literal_integer(width_value, f"{scope} width")
        case malformed:
            raise TypeError(f"{scope} is not a two-axis shape: {malformed!r}")
    if height <= 0 or width <= 0:
        raise ValueError(f"{scope} is not positive: {(height, width)!r}")


def _quality_relation_receipt(
    relation: QualityRelationReport | None,
    *,
    scope: str,
) -> tuple[_QualityColumn, ...]:
    if relation is None:
        return ()
    retained_names = []
    retained_columns = []
    for table in relation.tables:
        distribution_names = tuple(d.name for d in table.distributions)
        if not distribution_names:
            raise ValueError(f"{scope} table {table.name!r} has no quality metrics")
        retained_columns.extend(
            _QualityColumn(table.name, name, quality_metric_case(name))
            for name in distribution_names
        )
        match (
            table.population_retained,
            table.column_names == distribution_names,
            table.column_names,
            table.coordinates,
        ):
            case True, True, _, _:
                retained_names.append(table.name)
            case False, False, (), ():
                pass
            case malformed:
                raise ValueError(
                    f"{scope} table {table.name!r} population materialization "
                    f"is inconsistent with its distributions: {malformed!r}"
                )
    if relation.retained_population_tables != tuple(retained_names) or not retained_columns:
        raise ValueError(
            f"{scope} retained-table or metric closure is malformed: "
            f"{(relation.retained_population_tables == tuple(retained_names), tuple(retained_columns))!r}"
        )
    return tuple(retained_columns)


def _representative_artifact_receipt(
    artifact_case: str,
    representative: object,
    presentation_root: Path,
    difference_color: DifferenceColor,
) -> _RepresentativeArtifactReceipt:
    if artifact_case != TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT:
        raise TypeError(f"unsupported representative artifact receipt: {(artifact_case, representative)!r}")
    mapping = literal_mapping(representative, "representative artifact receipt")
    if mapping.get("case") != "source_form_representative_v1":
        raise TypeError(f"unsupported representative artifact receipt: {(artifact_case, representative)!r}")
    keys = set(mapping)
    for (
        expected_color,
        unit_denominator,
        strings,
        integers,
        reals,
        mappings,
        any_fields,
    ) in _REPRESENTATIVE_SCHEMAS:
        if keys == set(strings + integers + reals + mappings + any_fields):
            fields = literal_fields(
                mapping,
                "representative artifact receipt",
                strings=strings,
                integers=integers,
                reals=reals,
                mappings=mappings,
                any_fields=any_fields,
            )
            break
    else:
        raise TypeError(f"unsupported representative artifact receipt: {(artifact_case, representative)!r}")
    if "source_form_images" in fields:
        references = (
            *_mapping_paths(fields["source_form_images"], ("target", "reconstruction", "difference")),
            _relative_reference(fields["rgb_histogram_figure"]),
        )
        _require_positive_shape(fields["native_shape"], "native image shape")
        _require_positive_shape(fields["display_shape"], "display image shape")
    elif "source_form_videos" in fields:
        references = _mapping_paths(
            fields["source_form_videos"], ("target", "reconstruction", "difference")
        )
    else:
        references = tuple(
            _relative_reference(fields[name])
            for name in ("target_audio", "reconstruction_audio", "difference_video")
        )
    if difference_color != expected_color:
        raise ValueError(
            "difference color does not match the representative medium: "
            f"{difference_color!r}"
        )
    denominator = fields["difference_denominator"]
    if (unit_denominator and denominator != 1.0) or (not unit_denominator and denominator <= 0.0):
        raise ValueError(
            "difference denominator must be unit for images and positive "
            f"for temporal media, not {(denominator,)!r}"
        )
    return _RepresentativeArtifactReceipt(
        source_identity=fields["source_identity"],
        paths=tuple(_presentation_reference(reference, presentation_root) for reference in references),
    )


def task_basis_artifact_receipt(
    artifact: object,
    presentation_root: Path,
) -> TaskBasisArtifactReceipt:
    """Interpret one source-owned artifact receipt through explicit cases."""

    fields = literal_fields(
        artifact,
        "evaluation artifact receipt",
        strings=(
            "case",
            "source_case",
            "publication_case",
            "source_form_functional",
            "presentation_functional",
        ),
        integers=("selection_replay_seed",),
        lists=("representatives",),
        mappings=("difference_color",),
        any_fields=("pdf", "budget"),
        optional=("terminal_text_metrics",),
    )
    if (
        fields["case"] != TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT
        or fields["publication_case"] != "model_reconstruction"
    ):
        raise TypeError(f"evaluation artifact receipt is malformed: {artifact!r}")
    color_fields = literal_fields(
        fields["difference_color"],
        "source-form difference color",
        strings=("lane_reduction", "denominator_law"),
        reals=("gain",),
        any_fields=("signed_rgb", "clamp"),
    )
    match color_fields["signed_rgb"], color_fields["clamp"]:
        case [str() as red, str() as green, str() as blue], [lower, upper]:
            difference_color = DifferenceColor(
                gain=color_fields["gain"],
                lane_reduction=color_fields["lane_reduction"],
                signed_rgb=(red, green, blue),
                clamp=(
                    literal_real(lower, "source-form difference clamp lower"),
                    literal_real(upper, "source-form difference clamp upper"),
                ),
                denominator_law=color_fields["denominator_law"],
            )
        case malformed:
            raise TypeError(
                f"source-form difference color has malformed RGB or clamp: {malformed!r}"
            )
    if difference_color not in (IMAGE_DIFFERENCE_COLOR, TEMPORAL_DIFFERENCE_COLOR):
        raise ValueError(
            f"source-form difference color is not an exact declared law: {difference_color!r}"
        )
    representatives = fields["representatives"]
    if not representatives:
        raise ValueError("evaluation artifact receipt is empty")
    retained_representatives = tuple(
        _representative_artifact_receipt(
            fields["case"], representative, presentation_root, difference_color
        )
        for representative in representatives
    )
    source_identities = tuple(r.source_identity for r in retained_representatives)
    raw = literal_mapping(artifact, "evaluation artifact receipt")
    terminal_text_metrics = (
        text_terminal_metrics_receipt(raw["terminal_text_metrics"], source_identities)
        if "terminal_text_metrics" in raw
        else None
    )
    return TaskBasisArtifactReceipt(
        source_case=fields["source_case"],
        publication_case="model_reconstruction",
        selection=Selection(
            pdf_from_value(fields["pdf"], "artifact"),
            budget_from_value(fields["budget"], "artifact"),
        ),
        selection_replay_seed=fields["selection_replay_seed"],
        difference_color=difference_color,
        source_identities=source_identities,
        paths=tuple(p for r in retained_representatives for p in r.paths),
        terminal_text_metrics=terminal_text_metrics,
    )


def _complete_representative_artifact_publication(
    publication: RepresentativeArtifactPublicationReport,
) -> tuple[int, ...]:
    match publication:
        case RepresentativeArtifactPublicationReport(
            "complete", requested, published, ("model_reconstruction",)
        ):
            pass
        case malformed:
            raise TypeError(
                f"representative artifact publication is not complete: {malformed!r}"
            )
    if len(requested) != len(set(requested)) or tuple(sorted(published)) != tuple(sorted(requested)):
        raise ValueError(
            "representative artifact publication does not name one complete identity population: "
            f"{(requested, len(requested) == len(set(requested)), tuple(sorted(published)) == tuple(sorted(requested)))!r}"
        )
    return requested


def _member_report_paths(
    report_path: Path,
    aggregate: EvaluationAggregateReport,
    member_name: str,
    presentation_root: Path,
    repository_root: Path,
) -> _MemberReportEvidence:
    report = load_evaluation_member_report(repository_root / report_path, aggregate, member_name)
    retained = [report_path]
    trajectory_metrics = []
    artifact_receipt_count = 0
    for output in report.outputs:
        requested_source_identities = _complete_representative_artifact_publication(
            output.representative_artifact_publication
        )
        for relation_name, relation, scope in (
            ("task_autoencoder", output.task_relation, "ordinary checkpoint task relation"),
            (
                "secondary_synthesis",
                output.secondary_synthesis_relation,
                "ordinary checkpoint secondary synthesis relation",
            ),
        ):
            trajectory_metrics.extend(
                _TrajectoryMetricIdentity(
                    relation=f"{member_name}.{relation_name}",
                    table=column.table,
                    selection=output.selection,
                    selection_replay_seed=output.selection_replay_seed,
                    metric=column.metric,
                    metric_case=column.metric_case,
                )
                for column in _quality_relation_receipt(relation, scope=scope)
            )
        artifact_publications = []
        for artifact in output.artifacts:
            receipt = task_basis_artifact_receipt(artifact, presentation_root)
            if (
                receipt.selection != output.selection
                or receipt.selection_replay_seed != output.selection_replay_seed
                or receipt.source_case != report.basis
                or not receipt.source_identities
                or not receipt.paths
            ):
                raise ValueError(
                    "representative artifact receipt is empty or is not selection bound: "
                    f"{(receipt.selection == output.selection, receipt.selection_replay_seed == output.selection_replay_seed, receipt.source_case == report.basis, receipt.source_identities, receipt.paths)!r}"
                )
            artifact_receipt_count += 1
            artifact_publications.extend(
                (source_identity, receipt.publication_case)
                for source_identity in receipt.source_identities
            )
            retained.extend(receipt.paths)
        required_artifact_publications = tuple(
            (source_identity, "model_reconstruction")
            for source_identity in requested_source_identities
        )
        if tuple(sorted(artifact_publications)) != tuple(sorted(required_artifact_publications)):
            raise ValueError(
                "member evaluation output does not close every requested model-reconstruction publication: "
                f"retained {artifact_publications!r}, required {required_artifact_publications!r}"
            )
    if artifact_receipt_count == 0:
        raise ValueError(f"member report {report_path} contains no representative artifacts")
    return _MemberReportEvidence(tuple(retained), tuple(trajectory_metrics))


def _aggregate_report_paths(
    aggregate_path: Path,
    checkpoint: Path,
    presentation_root: Path,
    repository_root: Path,
) -> AggregateEvidence:
    aggregate = load_evaluation_aggregate_report(repository_root / aggregate_path)
    names = aggregate.member_names
    member_reports = dict(aggregate.member_reports)
    if (
        _relative_reference(aggregate.checkpoint_binding.checkpoint) != checkpoint
        or tuple(member_reports) != names
        or not names
    ):
        raise ValueError(
            "aggregate report is not checkpoint/member bound: "
            f"{(_relative_reference(aggregate.checkpoint_binding.checkpoint) == checkpoint, tuple(member_reports) == names, names)!r}"
        )
    retained = [aggregate_path]
    trajectory_metrics = []
    for member_name in names:
        member_report = _presentation_reference(member_reports[member_name], presentation_root)
        evidence = _member_report_paths(
            member_report, aggregate, member_name, presentation_root, repository_root
        )
        retained.extend(evidence.references)
        trajectory_metrics.extend(evidence.trajectory_metrics)
    return AggregateEvidence(tuple(retained), names, tuple(trajectory_metrics))


def _trajectory_quality_series(
    series_values: list[object],
    metric_case: QualityMetricCase,
) -> tuple[_TrajectoryMetricIdentity, ...]:
    retained = []
    for series in series_values:
        fields = literal_fields(
            series,
            f"training {metric_case} series",
            strings=("relation", "table", "metric"),
            integers=("selection_replay_seed",),
            lists=("training_seconds", "mean", "variance"),
            any_fields=("pdf", "budget"),
        )
        selection = Selection(
            pdf_from_value(fields["pdf"], "trajectory"),
            budget_from_value(fields["budget"], "trajectory"),
        )
        if (
            quality_metric_case(fields["metric"]) != metric_case
            or not (len(fields["training_seconds"]) == len(fields["mean"]) == len(fields["variance"]))
        ):
            raise ValueError(
                f"training {metric_case} series has the wrong metric or coordinate extent"
            )
        retained.append(
            _TrajectoryMetricIdentity(
                fields["relation"],
                fields["table"],
                selection,
                fields["selection_replay_seed"],
                fields["metric"],
                metric_case,
            )
        )
    return tuple(retained)


def _require_trajectory_metric_population(
    actual: tuple[_TrajectoryMetricIdentity, ...],
    expected: tuple[_TrajectoryMetricIdentity, ...],
    metric_case: QualityMetricCase,
) -> None:
    unmatched = list(expected)
    extra = []
    for identity in actual:
        if identity in unmatched:
            unmatched.remove(identity)
        else:
            extra.append(identity)
    if unmatched or extra:
        raise ValueError(
            f"training {metric_case} series do not equal their retained "
            f"report schema; missing {unmatched!r}, extra {extra!r}"
        )


def _training_overview_series(series_values: list[object]) -> None:
    retained_names = []
    for series in series_values:
        fields = literal_fields(
            series,
            "training overview series",
            strings=("name",),
            lists=("training_seconds", "mean"),
            any_fields=("variance",),
        )
        if fields["variance"] is not None:
            raise TypeError(f"training overview series is malformed: {series!r}")
        if len(fields["training_seconds"]) != len(fields["mean"]):
            raise ValueError(
                f"training overview series {fields['name']!r} has unequal coordinate and value extents"
            )
        retained_names.append(fields["name"])
    expected_names = ("documents_per_second", "loss", "d_loss_d_second")
    if tuple(retained_names) != expected_names:
        raise ValueError(
            f"training overview columns are not {expected_names!r}: {tuple(retained_names)!r}"
        )


def _trajectory_paths(
    trajectory_path: Path,
    report_paths: tuple[Path, ...],
    metric_schema: tuple[_TrajectoryMetricIdentity, ...],
    presentation_root: Path,
    telemetry_path: Path,
    repository_root: Path,
) -> tuple[Path, ...]:
    fields = literal_fields(
        literal_json_loads((repository_root / trajectory_path).read_text()),
        "training trajectory",
        strings=("format", "training_telemetry_relation"),
        lists=("reports", "figures") + tuple(key for _, key in _SERIES_FIELDS),
    )
    if fields["format"] != TASK_BASIS_TRAINING_TRAJECTORY_FORMAT:
        raise ValueError(f"unsupported training trajectory format {fields['format']!r}")
    parsed_series = tuple(
        (metric_case, _trajectory_quality_series(fields[key], metric_case))
        for metric_case, key in _SERIES_FIELDS
    )
    coordinates = list(
        dict.fromkeys(
            (identity.selection, identity.selection_replay_seed)
            for _, identities in parsed_series
            for identity in identities
        )
    )
    match tuple(coordinates):
        case ((selection, selection_replay_seed),):
            pass
        case malformed:
            raise ValueError(
                f"training trajectory does not have exactly one selection coordinate: {malformed!r}"
            )
    for metric_case, actual in parsed_series:
        expected = tuple(
            identity
            for identity in metric_schema
            if identity.selection == selection
            and identity.selection_replay_seed == selection_replay_seed
            and identity.metric_case == metric_case
        )
        _require_trajectory_metric_population(actual, expected, metric_case)
    expected_figure_names = [
        "mse_over_training.png",
        "channel_histogram_kl_generalization_over_training.png",
    ]
    for key, name in (
        ("spatial_series", "spatial_source_form_quality_over_training.png"),
        ("color_distribution_series", "color_source_form_quality_over_training.png"),
    ):
        if fields[key]:
            expected_figure_names.append(name)
    if (
        tuple(_relative_reference(path) for path in fields["reports"]) != report_paths
        or tuple(Path(str(path)).name for path in fields["figures"]) != tuple(expected_figure_names)
    ):
        raise ValueError("training trajectory references are not closed")
    relation_path = _presentation_reference(fields["training_telemetry_relation"], presentation_root)
    relation_fields = literal_fields(
        literal_json_loads((repository_root / relation_path).read_text()),
        "complete training telemetry relation",
        strings=("format", "status", "telemetry", "overview_figure"),
        lists=("series", "figures"),
    )
    if relation_fields["status"] != "complete":
        raise TypeError(f"complete training telemetry relation is malformed: {relation_fields!r}")
    if relation_fields["format"] != TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT:
        raise ValueError(
            f"unsupported training telemetry relation format {relation_fields['format']!r}"
        )
    _training_overview_series(relation_fields["series"])
    match relation_fields["figures"]:
        case [str() as overview_figure] if (
            _relative_reference(relation_fields["telemetry"]) == telemetry_path
            and overview_figure == relation_fields["overview_figure"]
        ):
            pass
        case binding:
            raise ValueError(f"training telemetry relation is not closed: {binding!r}")
    return (
        trajectory_path,
        *(_presentation_reference(ref, presentation_root) for ref in fields["figures"]),
        relation_path,
        _presentation_reference(overview_figure, presentation_root),
    )


def task_basis_evidence_references(
    evaluation_series_path: str | Path,
    presentation_root: str | Path,
    checkpoint_directory: str | Path,
    telemetry_path: str | Path,
    repository_root: str | Path,
) -> tuple[Path, ...]:
    """Return the exact current-run files named by the evaluation schema."""

    root = Path(repository_root)
    presentation = _relative_reference(presentation_root)
    checkpoints_root = _relative_reference(checkpoint_directory)
    telemetry = _relative_reference(telemetry_path)
    series_path = _presentation_reference(evaluation_series_path, presentation)
    fields = literal_fields(
        literal_json_loads((root / series_path).read_text()),
        "evaluation series",
        strings=("format", "status", "training_trajectory"),
        mappings=("checkpoints", "reports"),
    )
    if fields["status"] != "complete":
        raise TypeError(f"evaluation series is malformed: {fields!r}")
    if fields["format"] != TASK_BASIS_EVALUATION_SERIES_FORMAT:
        raise ValueError(f"unsupported evaluation series format {fields['format']!r}")
    checkpoints = _mapping_paths(fields["checkpoints"], EVALUATION_SERIES_CHECKPOINT_NAMES)
    expected_checkpoints = tuple(
        checkpoints_root / f"{name}.pt" for name in EVALUATION_SERIES_CHECKPOINT_NAMES
    )
    if checkpoints != expected_checkpoints:
        raise ValueError(f"evaluation checkpoints do not equal {expected_checkpoints!r}")
    reports = tuple(
        _presentation_reference(path, presentation)
        for path in _mapping_paths(fields["reports"], EVALUATION_SERIES_CHECKPOINT_NAMES)
    )
    retained = [series_path, telemetry, *checkpoints]
    aggregate_evidence = [
        _aggregate_report_paths(aggregate, checkpoint, presentation, root)
        for aggregate, checkpoint in zip(reports, checkpoints, strict=True)
    ]
    if not aggregate_evidence:
        raise ValueError("evaluation series contains no aggregate reports")
    first_members = aggregate_evidence[0].member_names
    if any(evidence.member_names != first_members for evidence in aggregate_evidence[1:]):
        raise ValueError("initial/middle/final aggregate member sets differ")
    trajectory_metric_schema = aggregate_evidence[0].trajectory_metrics
    if any(evidence.trajectory_metrics != trajectory_metric_schema for evidence in aggregate_evidence[1:]):
        raise ValueError("initial/middle/final trajectory metric schemas differ")
    for evidence in aggregate_evidence:
        retained.extend(evidence.references)
    trajectory = _presentation_reference(fields["training_trajectory"], presentation)
    retained.extend(
        _trajectory_paths(trajectory, reports, trajectory_metric_schema, presentation, telemetry, root)
    )
    return tuple(dict.fromkeys(retained))


# --- task_basis_training_trajectory ---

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


def _variance_band(
    means: tuple[float, ...],
    variances: tuple[float, ...],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    deviations = tuple(math.sqrt(max(value, 0.0)) for value in variances)
    return (
        tuple(
            mean - deviation
            for mean, deviation in zip(means, deviations, strict=True)
        ),
        tuple(
            mean + deviation
            for mean, deviation in zip(means, deviations, strict=True)
        ),
    )


def _grid_layout(layout: MetricFigureLayout, count: int) -> MetricFigureLayout:
    return layout._replace(
        rows=(count + layout.columns - 1) // layout.columns,
    )


def _training_presentation_layout(
    presentation: Mapping[str, object],
) -> tuple[MetricFigureLayout, list[object]]:
    match presentation:
        case {
            "metric_figures": Mapping() as layout_values,
            "training_overview_columns": list() as overview_names,
        }:
            return metric_figure_layout_from_mapping(layout_values), overview_names
        case malformed:
            raise TypeError(f"unsupported training presentation {malformed!r}")


def _telemetry_panel(series: TelemetryMetricSeries) -> MetricSeries:
    match series.variance:
        case None:
            lower = None
            upper = None
        case tuple() as variances:
            lower, upper = _variance_band(series.mean, variances)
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
    lower, upper = _variance_band(series.mean, series.variance)
    return MetricSeries(
        title=_quality_panel_label(series),
        x_label="training seconds",
        x_values=series.training_seconds,
        center_values=series.mean,
        lower_values=lower,
        upper_values=upper,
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
    layout, overview_names = _training_presentation_layout(presentation)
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
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    overview_path = write_metric_grid(
        output / "training_overview.png",
        tuple(_telemetry_panel(item) for item in telemetry),
        _grid_layout(layout, len(telemetry)),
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
            "telemetry_prefix_sha256": canonical_json_sha256(telemetry_records),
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
    layout, _overview_names = _training_presentation_layout(presentation)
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
                        _grid_layout(layout, len(selected)),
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
    "EVALUATION_SERIES_CHECKPOINT_NAMES",
    "EvaluationAggregateReport",
    "EvaluationCheckpointBinding",
    "EvaluationMemberReport",
    "EvaluationSelectionReport",
    "QualityDistributionReport",
    "QualityMetricCase",
    "QualityRelationReport",
    "QualityTableReport",
    "RepresentativeArtifactPublicationReport",
    "TaskBasisArtifactReceipt",
    "TaskMetricRelationHostReceipt",
    "bind_evaluation_aggregate_reports",
    "concatenate_task_metric_relation_receipts",
    "consume_task_metric_relation_receipt",
    "load_evaluation_aggregate_report",
    "load_evaluation_member_report",
    "publish_task_metric_relation",
    "quality_metric_case",
    "quality_relation_schema",
    "serialize_task_basis_quality_relation",
    "task_basis_artifact_receipt",
    "task_basis_evidence_references",
    "write_task_basis_training_overview",
    "write_task_basis_training_trajectory",
]
