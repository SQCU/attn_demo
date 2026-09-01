"""One task-basis metric reduction for training and checkpoint evaluation."""

from __future__ import annotations

from collections.abc import Sequence
import math
import time
from typing import NamedTuple

import torch
from de_fault_transformer.arrival import Arrival
from de_fault_transformer.cuda_arrival import (
    CudaDoubleBufferedArrivalPublisher,
)

from codec.task_basis_quality import quality_metric_case

from src.data.header import (
    PackedTaskMetricCoordinateRows,
    TaskMetricRelation,
    TaskMetricTable,
    concatenate_packed_task_metric_coordinate_rows,
)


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


class _PackedTaskMetricCoordinateRowsArrivalLayout(NamedTuple):
    """Arrival layout aligned field-for-field with metric coordinates."""

    values: _ArrivalTensorLayout
    row_offsets: _ArrivalTensorLayout
    axis_positions: _ArrivalTensorLayout


class TaskMetricTableArrivalLayout(NamedTuple):
    """Host-independent offsets for one table in two typed arrivals."""

    schema: _TaskMetricTableSchema
    population_row_count: int
    axis_coordinates: _PackedTaskMetricCoordinateRowsArrivalLayout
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


class TaskMetricRelationArrival(NamedTuple):
    """Two exact typed CUDA-to-pinned-host arrivals for one relation."""

    layout: TaskMetricRelationArrivalLayout
    integers: Arrival[torch.Tensor]
    floating: Arrival[torch.Tensor]


class TaskMetricRelationArrivalQueueStatistics(NamedTuple):
    """Cumulative bounded-transport costs at a queue boundary."""

    publication_count: int
    backpressure_wait_count: int
    backpressure_wait_seconds: float
    terminal_drain_count: int
    terminal_drain_seconds: float
    pending_arrival_count: int
    ready_receipt_count: int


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
) -> tuple[_PackedTaskMetricCoordinateRowsArrivalLayout, int]:
    """Lay out one coordinate product without transcribing its fields."""

    fields = []
    for values in coordinates:
        shape = tuple(values.shape)
        span = (integer_offset, integer_offset + math.prod(shape))
        fields.append(_ArrivalTensorLayout(shape=shape, span=span))
        integer_offset = span[1]
    return _PackedTaskMetricCoordinateRowsArrivalLayout(*fields), integer_offset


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


class TaskMetricRelationArrivalPublisher:
    """Bounded exact-typed publisher for ragged task metric relations."""

    __slots__ = (
        "_device",
        "_floating_backend",
        "_integer_backend",
    )

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._integer_backend = None
        self._floating_backend = None

    def _allocate_backends(
        self,
        layout: TaskMetricRelationArrivalLayout,
    ) -> None:
        self._integer_backend = CudaDoubleBufferedArrivalPublisher(
            shape=(layout.integer_length,),
            dtype=torch.int64,
            device=self._device,
        )
        self._floating_backend = CudaDoubleBufferedArrivalPublisher(
            shape=(layout.floating_length,),
            dtype=torch.float64,
            device=self._device,
        )

    def _prepare_backends(
        self,
        layout: TaskMetricRelationArrivalLayout,
    ) -> bool:
        match self._integer_backend, self._floating_backend:
            case None, None:
                self._allocate_backends(layout)
                return True
            case (
                CudaDoubleBufferedArrivalPublisher() as integer_backend,
                CudaDoubleBufferedArrivalPublisher() as floating_backend,
            ):
                match (
                    integer_backend.shape == torch.Size((layout.integer_length,)),
                    floating_backend.shape
                    == torch.Size((layout.floating_length,)),
                ):
                    case True, True:
                        return True
                    case _:
                        match integer_backend.leased, floating_backend.leased:
                            case 0, 0:
                                self._allocate_backends(layout)
                                return True
                            case _:
                                return False
            case malformed:
                raise RuntimeError(
                    f"metric arrival publisher lost one typed backend {malformed!r}"
                )

    def publish(
        self,
        relation: TaskMetricRelation,
    ) -> TaskMetricRelationArrival | None:
        layout = _task_metric_relation_arrival_layout(relation)
        match self._prepare_backends(layout):
            case False:
                return None
            case True:
                pass
        integer_backend = self._integer_backend
        floating_backend = self._floating_backend
        match integer_backend, floating_backend:
            case (
                CudaDoubleBufferedArrivalPublisher(),
                CudaDoubleBufferedArrivalPublisher(),
            ):
                pass
            case malformed:
                raise RuntimeError(
                    f"metric arrival publisher has no typed backends {malformed!r}"
                )
        integer_write = integer_backend.try_acquire()
        match integer_write:
            case None:
                return None
            case _:
                pass
        floating_write = floating_backend.try_acquire()
        match floating_write:
            case None:
                integer_write.cancel()
                return None
            case _:
                pass
        stream = torch.cuda.current_stream(self._device)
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
        return TaskMetricRelationArrival(
            layout,
            integer_write.publish(producer_stream=stream),
            floating_write.publish(producer_stream=stream),
        )


def _retain_arrived_metric_tensor(values: torch.Tensor) -> torch.Tensor:
    return values.clone()


def consume_task_metric_relation_arrival(
    arrival: TaskMetricRelationArrival,
) -> TaskMetricRelationHostReceipt:
    """Wait only at the terminal consumer and retain leased host values."""

    integers = arrival.integers.wait_consume(_retain_arrived_metric_tensor)
    floating = arrival.floating.wait_consume(_retain_arrived_metric_tensor)
    tables = []
    for layout in arrival.layout.tables:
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
    return TaskMetricRelationHostReceipt(
        schema=arrival.layout.schema,
        tables=tuple(tables),
    )


class TaskMetricRelationArrivalQueue:
    """Retain at most two live arrivals and drain only under backpressure."""

    __slots__ = (
        "_backpressure_wait_count",
        "_backpressure_wait_seconds",
        "_pending",
        "_publication_count",
        "_publisher",
        "_receipts",
        "_terminal_drain_count",
        "_terminal_drain_seconds",
    )

    def __init__(self, device: torch.device) -> None:
        self._publisher = TaskMetricRelationArrivalPublisher(device)
        self._pending: list[TaskMetricRelationArrival] = []
        self._receipts: list[TaskMetricRelationHostReceipt] = []
        self._publication_count = 0
        self._backpressure_wait_count = 0
        self._backpressure_wait_seconds = 0.0
        self._terminal_drain_count = 0
        self._terminal_drain_seconds = 0.0

    def _consume_oldest(self) -> None:
        match self._pending:
            case [oldest, *remaining]:
                self._pending[:] = remaining
                self._receipts.append(
                    consume_task_metric_relation_arrival(oldest)
                )
            case []:
                raise RuntimeError(
                    "metric relation publisher reported backpressure without "
                    "a live arrival"
                )

    def _consume_backpressure(self) -> None:
        started = time.perf_counter()
        self._consume_oldest()
        self._backpressure_wait_seconds += time.perf_counter() - started
        self._backpressure_wait_count += 1

    def publish(self, relation: TaskMetricRelation) -> None:
        match self._publisher.publish(relation):
            case None:
                self._consume_backpressure()
                self.publish(relation)
            case arrival:
                self._pending.append(arrival)
                self._publication_count += 1

    def _consume_remaining(self) -> None:
        match self._pending:
            case []:
                pass
            case _:
                started = time.perf_counter()
                self._consume_oldest()
                self._terminal_drain_seconds += time.perf_counter() - started
                self._terminal_drain_count += 1
                self._consume_remaining()

    def take_ready_receipts(
        self,
    ) -> tuple[TaskMetricRelationHostReceipt, ...]:
        ready = tuple(self._receipts)
        self._receipts.clear()
        return ready

    def statistics(self) -> TaskMetricRelationArrivalQueueStatistics:
        return TaskMetricRelationArrivalQueueStatistics(
            publication_count=self._publication_count,
            backpressure_wait_count=self._backpressure_wait_count,
            backpressure_wait_seconds=self._backpressure_wait_seconds,
            terminal_drain_count=self._terminal_drain_count,
            terminal_drain_seconds=self._terminal_drain_seconds,
            pending_arrival_count=len(self._pending),
            ready_receipt_count=len(self._receipts),
        )

    def finish(self) -> tuple[TaskMetricRelationHostReceipt, ...]:
        self._consume_remaining()
        return self.take_ready_receipts()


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
    """Retain only MSE and channel-histogram KL populations."""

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
        selected_positions = []
        for position, name in enumerate(table.schema.metric_names):
            match quality_metric_case(name, required=False):
                case "mse" | "channel_histogram_kl":
                    selected_positions.append(position)
                case None:
                    pass
        metric_positions = tuple(selected_positions)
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
                            table.schema.metric_names[position]: (
                                table.metric_columns[:, position].tolist()
                            )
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


__all__ = [
    "TaskMetricRelationArrivalQueue",
    "concatenate_task_metric_relation_receipts",
    "serialize_task_basis_quality_relation",
]
