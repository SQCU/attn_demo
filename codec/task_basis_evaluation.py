"""One task-basis metric reduction for training and checkpoint evaluation."""

from __future__ import annotations

from collections.abc import Sequence
import time
from typing import NamedTuple

import torch
from de_fault_transformer.arrival import Arrival
from de_fault_transformer.cuda_arrival import (
    CudaDoubleBufferedArrivalPublisher,
)

from src.data import basis_geometry as geometry_schema
from src.data.basis_rows import basis_graph_field_document_relation
from src.data.task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
    task_metric_table,
)
from src.dnn.modules.task_basis_metadata_types import (
    METADATA_GEOMETRY_METRIC_NAMES,
    METADATA_SPARSITY_METRIC_NAMES,
)
from src.dnn.modules.epsilon_ztc_estimator import (
    aggregate_epsilon_ztc_metric_columns,
)
from src.dnn.modules.task_basis_operations import (
    task_basis_decoded_geometry_metric_columns,
)
from codec.task_basis_source_operations import (
    conditioned_task_basis_metric_relation,
)


TASK_BASIS_SEQUENCE_RATE_METRIC_NAMES = (
    "metadata_img_rows",
    "metadata_img_rvq_tokens",
    "intrinsic_sparsity_rvq_tokens",
    "realized_rejection_graph_rvq_tokens",
    "total_metadata_tokens",
    "intrinsic_sparsity_field_nodes",
    "realized_rejection_graph_nodes",
    "conditioning_selected_coefficient_rows",
    "complete_output_coefficient_rows",
    "conditioning_selected_coefficient_scalars",
    "complete_output_coefficient_scalars",
    "continuous_latent_scalars",
    "encoder_attention_sequence_positions",
    "decoder_attention_sequence_positions",
    "encoder_metadata_attention_position_fraction",
    "decoder_metadata_attention_position_fraction",
    "intrinsic_nodes_per_rvq_token",
    "realized_nodes_per_rvq_token",
)

EXHAUSTIVE_METADATA_SPARSITY_METRIC_NAMES = (
    "intrinsic_sparsity_field_mse",
    "realized_rejection_edge_bce",
) + METADATA_SPARSITY_METRIC_NAMES[2:]


class TaskBasisCoverMetricReceipt(NamedTuple):
    """Compact metric operands retained from one bounded physical cover."""

    geometry_mismatch_counts: torch.Tensor
    geometry_squared_error: torch.Tensor
    geometry_scalar_counts: torch.Tensor
    sparsity_metric_columns: torch.Tensor
    epsilon_ztc_metric_names: tuple[str, ...]
    epsilon_ztc_metric_columns: torch.Tensor
    sequence_rate_columns: torch.Tensor
    cover_counts: torch.Tensor
    owned_edge_counts: torch.Tensor


class TaskMetricTableHostReceipt(NamedTuple):
    """Compact host arrival for one device metric table."""

    name: str
    axis_names: tuple[str, ...]
    population_row_count: int
    axis_coordinates: torch.Tensor
    metric_names: tuple[str, ...]
    metric_columns: torch.Tensor
    finite_counts: torch.Tensor
    undefined_counts: torch.Tensor
    finite_sums: torch.Tensor
    finite_square_sums: torch.Tensor
    minimums: torch.Tensor
    maximums: torch.Tensor


class TaskMetricRelationHostReceipt(NamedTuple):
    """Retained rows plus sufficient statistics for suppressed populations."""

    basis_name: str
    retained_population_tables: tuple[str, ...]
    tables: tuple[TaskMetricTableHostReceipt, ...]


class TaskMetricTableArrivalLayout(NamedTuple):
    """Host-independent offsets for one table in two typed arrivals."""

    name: str
    axis_names: tuple[str, ...]
    population_row_count: int
    axis_coordinate_shape: tuple[int, int]
    axis_coordinate_span: tuple[int, int]
    metric_names: tuple[str, ...]
    metric_column_shape: tuple[int, int]
    metric_column_span: tuple[int, int]
    count_span: tuple[int, int]
    statistic_span: tuple[int, int]


class TaskMetricRelationArrivalLayout(NamedTuple):
    """Literal packing layout for one task-metric relation arrival."""

    basis_name: str
    retained_population_tables: tuple[str, ...]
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


class _TaskMetricColumnDeviceSummary(NamedTuple):
    finite_count: torch.Tensor
    undefined_count: torch.Tensor
    finite_sum: torch.Tensor
    finite_square_sum: torch.Tensor
    minimum: torch.Tensor
    maximum: torch.Tensor


_TASK_METRIC_SUMMARY_CHUNK_ROWS = 65536


class TaskPolicyOutput(NamedTuple):
    policy_name: str
    policy_coordinates: tuple[float, ...]
    reconstruction: object


class TaskPolicyMeasurement(NamedTuple):
    policy_name: str
    policy_coordinates: tuple[float, ...]
    relation: TaskMetricRelation


class TaskCheckpointMeasurement(NamedTuple):
    training_step: int
    outputs: tuple[TaskPolicyMeasurement, ...]


def measure_task_policy_outputs(
    source_case: "TaskBasisSourceCase",
    prepared: object,
    outputs: Sequence[TaskPolicyOutput],
) -> tuple[TaskPolicyMeasurement, ...]:
    """Apply the selected source case's task metric to every policy output."""

    measurements = []
    for output in outputs:
        measurements.append(
            TaskPolicyMeasurement(
                policy_name=output.policy_name,
                policy_coordinates=output.policy_coordinates,
                relation=conditioned_task_basis_metric_relation(
                    source_case,
                    prepared,
                    output.reconstruction,
                ),
            )
        )
    return tuple(measurements)


def _owned_geometry_metric_numerators(
    packet,
    metadata,
    decoded_geometry,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Retain integer error only for this cover's disjoint header rows."""

    target_values = packet.metadata_img_values.clone()
    summary_positions = packet.metadata_img_document_row_offsets[:-1]
    target_values[
        summary_positions,
        geometry_schema.SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN,
    ] = metadata.sparsity_token_counts[:, 0]
    target_values[
        summary_positions,
        geometry_schema.SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN,
    ] = metadata.sparsity_token_counts[:, 1]
    ownership = packet.cover_ownership
    owned_positions = ownership.metadata_owned_row_positions
    owned_counts = ownership.metadata_owned_document_offsets.diff()
    owned_documents = torch.repeat_interleave(
        torch.arange(
            owned_counts.shape[0],
            dtype=torch.int64,
            device=owned_positions.device,
        ),
        owned_counts,
    )
    error = (
        target_values.index_select(0, owned_positions).to(torch.int64)
        - torch.round(
            decoded_geometry.values.index_select(0, owned_positions)
        ).to(torch.int64)
    )
    mismatch_counts = torch.zeros(
        owned_counts.shape[0],
        dtype=torch.float64,
        device=error.device,
    ).index_add(
        0,
        owned_documents,
        error.ne(0).sum(1).to(torch.float64),
    )
    squared_error = torch.zeros_like(mismatch_counts).index_add(
        0,
        owned_documents,
        error.to(torch.float64).square().sum(1),
    )
    scalar_counts = (
        owned_counts.to(torch.float64) * target_values.shape[1]
    )
    return mismatch_counts, squared_error, scalar_counts


def task_basis_cover_metric_receipt(
    packet,
    encoder_output,
    reconstruction,
    decoded_geometry,
) -> TaskBasisCoverMetricReceipt:
    """Retain only compact columns needed after a physical cover is freed."""

    metadata = encoder_output.metadata_tokens
    epsilon_ztc = encoder_output.epsilon_ztc.training
    mismatch_counts, squared_error, scalar_counts = (
        _owned_geometry_metric_numerators(
            packet,
            metadata,
            decoded_geometry,
        )
    )
    return TaskBasisCoverMetricReceipt(
        geometry_mismatch_counts=mismatch_counts,
        geometry_squared_error=squared_error,
        geometry_scalar_counts=scalar_counts,
        sparsity_metric_columns=metadata.sparsity_metric_columns,
        epsilon_ztc_metric_names=epsilon_ztc.metric_names,
        epsilon_ztc_metric_columns=epsilon_ztc.metric_columns,
        sequence_rate_columns=task_basis_sequence_rate_columns(
            packet,
            encoder_output,
            reconstruction,
        ),
        cover_counts=packet.cover_ownership.cover_counts,
        owned_edge_counts=(
            packet.cover_ownership.edge_owned_document_offsets.diff()
        ),
    )


def retain_task_basis_cover_metric_receipt(
    receipt: TaskBasisCoverMetricReceipt,
) -> TaskBasisCoverMetricReceipt:
    """Detach one compact cover receipt without crossing the host seam."""

    return TaskBasisCoverMetricReceipt(
        geometry_mismatch_counts=receipt.geometry_mismatch_counts.detach(),
        geometry_squared_error=receipt.geometry_squared_error.detach(),
        geometry_scalar_counts=receipt.geometry_scalar_counts.detach(),
        sparsity_metric_columns=receipt.sparsity_metric_columns.detach(),
        epsilon_ztc_metric_names=receipt.epsilon_ztc_metric_names,
        epsilon_ztc_metric_columns=(
            receipt.epsilon_ztc_metric_columns.detach()
        ),
        sequence_rate_columns=receipt.sequence_rate_columns.detach(),
        cover_counts=receipt.cover_counts,
        owned_edge_counts=receipt.owned_edge_counts,
    )


def _reindex_receipt_rows(
    values: torch.Tensor,
    source_document_positions: torch.Tensor,
    destination_document_positions: torch.Tensor,
    output_document_count: int,
) -> torch.Tensor:
    output = values.new_zeros((output_document_count,) + values.shape[1:])
    return output.index_copy(
        0,
        destination_document_positions,
        values.index_select(0, source_document_positions),
    )


def reindex_task_basis_cover_metric_receipt(
    receipt: TaskBasisCoverMetricReceipt,
    source_document_positions: torch.Tensor,
    destination_document_positions: torch.Tensor,
    output_document_count: int,
) -> TaskBasisCoverMetricReceipt:
    """Place a mixed packet's active documents in one fixed sweep authority."""

    return TaskBasisCoverMetricReceipt(
        geometry_mismatch_counts=_reindex_receipt_rows(
            receipt.geometry_mismatch_counts,
            source_document_positions,
            destination_document_positions,
            output_document_count,
        ),
        geometry_squared_error=_reindex_receipt_rows(
            receipt.geometry_squared_error,
            source_document_positions,
            destination_document_positions,
            output_document_count,
        ),
        geometry_scalar_counts=_reindex_receipt_rows(
            receipt.geometry_scalar_counts,
            source_document_positions,
            destination_document_positions,
            output_document_count,
        ),
        sparsity_metric_columns=_reindex_receipt_rows(
            receipt.sparsity_metric_columns,
            source_document_positions,
            destination_document_positions,
            output_document_count,
        ),
        epsilon_ztc_metric_names=receipt.epsilon_ztc_metric_names,
        epsilon_ztc_metric_columns=_reindex_receipt_rows(
            receipt.epsilon_ztc_metric_columns,
            source_document_positions,
            destination_document_positions,
            output_document_count,
        ),
        sequence_rate_columns=_reindex_receipt_rows(
            receipt.sequence_rate_columns,
            source_document_positions,
            destination_document_positions,
            output_document_count,
        ),
        cover_counts=_reindex_receipt_rows(
            receipt.cover_counts,
            source_document_positions,
            destination_document_positions,
            output_document_count,
        ),
        owned_edge_counts=_reindex_receipt_rows(
            receipt.owned_edge_counts,
            source_document_positions,
            destination_document_positions,
            output_document_count,
        ),
    )


def task_basis_sequence_rate_columns(
    packet,
    encoder_output,
    reconstruction,
) -> torch.Tensor:
    """Measure the literal physical sequence presented by one model call."""

    encoding = encoder_output.encoding
    metadata = encoder_output.metadata_tokens
    metadata_tokens = encoding.metadata_document_offsets.diff()
    intrinsic_tokens = metadata.sparsity_token_counts[:, 0]
    realized_tokens = metadata.sparsity_token_counts[:, 1]
    metadata_img_tokens = metadata_tokens - intrinsic_tokens - realized_tokens
    conditioning_rows = packet.rows.document_offsets.diff()
    complete_output_rows = reconstruction.document_offsets.diff()
    conditioning_scalars = torch.zeros_like(conditioning_rows).index_add(
        0,
        packet.rows.document_ids,
        packet.rows.valid_counts,
    )
    complete_output_scalars = torch.zeros_like(complete_output_rows).index_add(
        0,
        reconstruction.document_ids,
        reconstruction.valid_counts,
    )
    _, intrinsic_offsets = basis_graph_field_document_relation(
        packet.intrinsic_sparsity
    )
    _, realized_offsets = basis_graph_field_document_relation(
        packet.realized_sparsity
    )
    intrinsic_nodes = intrinsic_offsets.diff()
    realized_nodes = realized_offsets.diff()
    encoder_attention_positions = metadata_tokens + conditioning_rows
    decoder_attention_positions = metadata_tokens + complete_output_rows
    latent_scalars = conditioning_rows * encoding.content_latents.shape[1]
    return torch.stack(
        (
            packet.metadata_img_document_row_offsets.diff(),
            metadata_img_tokens,
            intrinsic_tokens,
            realized_tokens,
            metadata_tokens,
            intrinsic_nodes,
            realized_nodes,
            conditioning_rows,
            complete_output_rows,
            conditioning_scalars,
            complete_output_scalars,
            latent_scalars,
            encoder_attention_positions,
            decoder_attention_positions,
            metadata_tokens.to(torch.float64)
            / encoder_attention_positions.clamp_min(1).to(torch.float64),
            metadata_tokens.to(torch.float64)
            / decoder_attention_positions.clamp_min(1).to(torch.float64),
            intrinsic_nodes.to(torch.float64)
            / intrinsic_tokens.clamp_min(1).to(torch.float64),
            realized_nodes.to(torch.float64)
            / realized_tokens.clamp_min(1).to(torch.float64),
        ),
        dim=1,
    ).to(torch.float64)


def append_task_sequence_rate_relation(
    relation: TaskMetricRelation,
    packet,
    encoder_output,
    reconstruction,
    decoded_geometry,
) -> TaskMetricRelation:
    """Attach literal sequence rates to the same task metric relation.

    The transmitted sequence is counted from its actual ragged operands:
    geometry RVQ tokens, intrinsic sparsity-field RVQ tokens, realized
    rejection-graph RVQ tokens, selected conditioning rows, and complete
    decoder-output rows. Graph-node
    populations measure how much structure each literal block-RVQ prefix
    summarizes; they are not themselves attention positions.
    """

    document_table = task_metric_table(relation, "document")
    metadata = encoder_output.metadata_tokens
    geometry_metric_columns = task_basis_decoded_geometry_metric_columns(
        packet,
        metadata,
        decoded_geometry,
    )
    epsilon_ztc = encoder_output.epsilon_ztc.training
    augmented_document_table = TaskMetricTable(
        name=document_table.name,
        axis_names=document_table.axis_names,
        axis_coordinates=document_table.axis_coordinates,
        metric_names=(
            document_table.metric_names
            + METADATA_GEOMETRY_METRIC_NAMES
            + METADATA_SPARSITY_METRIC_NAMES
            + epsilon_ztc.metric_names
        ),
        metric_columns=torch.cat(
            (
                document_table.metric_columns,
                geometry_metric_columns,
                metadata.sparsity_metric_columns,
                epsilon_ztc.metric_columns,
            ),
            dim=1,
        ),
    )
    rate_columns = task_basis_sequence_rate_columns(
        packet,
        encoder_output,
        reconstruction,
    )
    retained_tables = []
    for table in relation.tables:
        match table.name:
            case "document":
                retained_tables.append(augmented_document_table)
            case _:
                retained_tables.append(table)
    return TaskMetricRelation(
        basis_name=relation.basis_name,
        retained_population_tables=relation.retained_population_tables
        + ("sequence_rate",),
        tables=tuple(retained_tables)
        + (
            TaskMetricTable(
                name="sequence_rate",
                axis_names=document_table.axis_names,
                axis_coordinates=document_table.axis_coordinates,
                metric_names=TASK_BASIS_SEQUENCE_RATE_METRIC_NAMES,
                metric_columns=rate_columns,
            ),
        ),
    )


def _aggregate_exhaustive_sparsity_metric_columns(
    receipts: tuple[TaskBasisCoverMetricReceipt, ...],
) -> torch.Tensor:
    """Reduce disjoint ownership counts into exact document measurements."""

    cover_columns = torch.stack(
        tuple(receipt.sparsity_metric_columns for receipt in receipts)
    )
    cover_counts = torch.stack(
        tuple(receipt.cover_counts for receipt in receipts)
    ).to(cover_columns.dtype)
    edge_counts = torch.stack(
        tuple(receipt.owned_edge_counts for receipt in receipts)
    ).to(cover_columns.dtype)
    loss_columns = (
        cover_columns[:, :, :2]
        / cover_counts.clamp_min(1)[:, :, None]
    ).sum(0)
    correct_counts = (cover_columns[:, :, 2] * edge_counts).sum(0)
    target_counts_by_cover = cover_columns[:, :, 5] * edge_counts
    decoded_counts_by_cover = cover_columns[:, :, 6] * edge_counts
    target_counts = target_counts_by_cover.sum(0)
    decoded_counts = decoded_counts_by_cover.sum(0)
    matched_counts = (
        cover_columns[:, :, 3] * target_counts_by_cover
    ).sum(0)
    total_edge_counts = edge_counts.sum(0)
    return torch.stack(
        (
            loss_columns[:, 0],
            loss_columns[:, 1],
            torch.where(
                total_edge_counts > 0,
                correct_counts / total_edge_counts.clamp_min(1),
                torch.ones_like(total_edge_counts),
            ),
            torch.where(
                target_counts > 0,
                matched_counts / target_counts.clamp_min(1),
                decoded_counts.eq(0).to(cover_columns.dtype),
            ),
            torch.where(
                decoded_counts > 0,
                matched_counts / decoded_counts.clamp_min(1),
                target_counts.eq(0).to(cover_columns.dtype),
            ),
            torch.where(
                total_edge_counts > 0,
                target_counts / total_edge_counts.clamp_min(1),
                torch.zeros_like(total_edge_counts),
            ),
            torch.where(
                total_edge_counts > 0,
                decoded_counts / total_edge_counts.clamp_min(1),
                torch.zeros_like(total_edge_counts),
            ),
        ),
        dim=1,
    )


def _aggregate_exhaustive_geometry_metric_columns(
    receipts: tuple[TaskBasisCoverMetricReceipt, ...],
) -> torch.Tensor:
    """Reduce disjoint metadata-row ownership into exact document errors."""

    mismatch_counts = torch.stack(
        tuple(receipt.geometry_mismatch_counts for receipt in receipts)
    ).sum(0)
    squared_error = torch.stack(
        tuple(receipt.geometry_squared_error for receipt in receipts)
    ).sum(0)
    scalar_counts = torch.stack(
        tuple(receipt.geometry_scalar_counts for receipt in receipts)
    ).sum(0).clamp_min(1)
    return torch.stack(
        (
            mismatch_counts / scalar_counts,
            squared_error / scalar_counts,
        ),
        dim=1,
    ).to(torch.float32)


def _aggregate_exhaustive_sequence_rate_columns(
    receipts: tuple[TaskBasisCoverMetricReceipt, ...],
) -> torch.Tensor:
    cover_columns = torch.stack(
        tuple(receipt.sequence_rate_columns for receipt in receipts)
    )
    additive = cover_columns[:, :, :14].sum(0)
    metadata_tokens = additive[:, 4]
    intrinsic_tokens = additive[:, 2]
    realized_tokens = additive[:, 3]
    intrinsic_nodes = additive[:, 5]
    realized_nodes = additive[:, 6]
    encoder_positions = additive[:, 12]
    decoder_positions = additive[:, 13]
    return torch.cat(
        (
            additive,
            torch.stack(
                (
                    metadata_tokens
                    / encoder_positions.clamp_min(1),
                    metadata_tokens
                    / decoder_positions.clamp_min(1),
                    intrinsic_nodes
                    / intrinsic_tokens.clamp_min(1),
                    realized_nodes
                    / realized_tokens.clamp_min(1),
                ),
                dim=1,
            ),
        ),
        dim=1,
    )


def append_exhaustive_task_basis_cover_metric_receipts(
    relation: TaskMetricRelation,
    receipts: tuple[TaskBasisCoverMetricReceipt, ...],
) -> TaskMetricRelation:
    """Name full metrics only after an exactly-once caller-owned sweep."""

    match receipts:
        case (first, *rest):
            sweep = (first,) + tuple(rest)
        case ():
            raise ValueError("an exhaustive cover metric sweep has no receipts")
    document_table = task_metric_table(relation, "document")
    geometry_columns = _aggregate_exhaustive_geometry_metric_columns(sweep)
    sparsity_columns = _aggregate_exhaustive_sparsity_metric_columns(sweep)
    epsilon_ztc_columns = aggregate_epsilon_ztc_metric_columns(
        torch.stack(
            tuple(receipt.epsilon_ztc_metric_columns for receipt in sweep)
        )
    )
    augmented_document_table = TaskMetricTable(
        name=document_table.name,
        axis_names=document_table.axis_names,
        axis_coordinates=document_table.axis_coordinates,
        metric_names=(
            document_table.metric_names
            + METADATA_GEOMETRY_METRIC_NAMES
            + EXHAUSTIVE_METADATA_SPARSITY_METRIC_NAMES
            + first.epsilon_ztc_metric_names
        ),
        metric_columns=torch.cat(
            (
                document_table.metric_columns,
                geometry_columns,
                sparsity_columns,
                epsilon_ztc_columns,
            ),
            dim=1,
        ),
    )
    rate_columns = _aggregate_exhaustive_sequence_rate_columns(sweep)
    retained_tables = []
    for table in relation.tables:
        match table.name:
            case "document":
                retained_tables.append(augmented_document_table)
            case _:
                retained_tables.append(table)
    return TaskMetricRelation(
        basis_name=relation.basis_name,
        retained_population_tables=relation.retained_population_tables
        + ("sequence_rate",),
        tables=tuple(retained_tables)
        + (
            TaskMetricTable(
                name="sequence_rate",
                axis_names=document_table.axis_names,
                axis_coordinates=document_table.axis_coordinates,
                metric_names=TASK_BASIS_SEQUENCE_RATE_METRIC_NAMES,
                metric_columns=rate_columns,
            ),
        ),
    )


def append_exhaustive_cover_sequence_rate_relation(
    relation: TaskMetricRelation,
    packets: tuple[object, ...],
    encoder_outputs: tuple[object, ...],
    reconstructions: tuple[object, ...],
    decoded_geometries: tuple[object, ...],
) -> TaskMetricRelation:
    """Attach exact metrics and summed physical costs after a cover sweep."""

    return append_exhaustive_task_basis_cover_metric_receipts(
        relation,
        tuple(
            task_basis_cover_metric_receipt(
                packet,
                encoder_output,
                reconstruction,
                decoded_geometry,
            )
            for packet, encoder_output, reconstruction, decoded_geometry in zip(
                packets,
                encoder_outputs,
                reconstructions,
                decoded_geometries,
                strict=True,
            )
        ),
    )


def task_metric_loss(
    relation: TaskMetricRelation,
    *,
    table: str,
    metric: str,
) -> torch.Tensor:
    """Reduce a named retained task column into its training objective."""

    selected = task_metric_table(relation, table)
    position = selected.metric_names.index(metric)
    return selected.metric_columns[:, position].mean()


def _task_metric_relation_arrival_layout(
    relation: TaskMetricRelation,
) -> TaskMetricRelationArrivalLayout:
    integer_offset = 0
    floating_offset = 0
    tables = []
    for table in relation.tables:
        population_row_count = table.axis_coordinates.shape[0]
        axis_width = table.axis_coordinates.shape[1]
        metric_count = table.metric_columns.shape[1]
        match table.name in relation.retained_population_tables:
            case True:
                axis_coordinate_shape = (population_row_count, axis_width)
                metric_column_shape = (population_row_count, metric_count)
            case False:
                axis_coordinate_shape = (0, axis_width)
                metric_column_shape = (0, metric_count)
        axis_coordinate_span = (
            integer_offset,
            integer_offset
            + axis_coordinate_shape[0] * axis_coordinate_shape[1],
        )
        integer_offset = axis_coordinate_span[1]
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
                name=table.name,
                axis_names=table.axis_names,
                population_row_count=population_row_count,
                axis_coordinate_shape=axis_coordinate_shape,
                axis_coordinate_span=axis_coordinate_span,
                metric_names=table.metric_names,
                metric_column_shape=metric_column_shape,
                metric_column_span=metric_column_span,
                count_span=count_span,
                statistic_span=statistic_span,
            )
        )
    return TaskMetricRelationArrivalLayout(
        basis_name=relation.basis_name,
        retained_population_tables=relation.retained_population_tables,
        tables=tuple(tables),
        integer_length=integer_offset,
        floating_length=floating_offset,
    )


def _bounded_metric_column_device_summary(
    column: torch.Tensor,
) -> _TaskMetricColumnDeviceSummary:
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
    return _TaskMetricColumnDeviceSummary(
        finite_count=finite_count,
        undefined_count=(
            finite_count.new_tensor(column.shape[0]) - finite_count
        ),
        finite_sum=finite_sum,
        finite_square_sum=finite_square_sum,
        minimum=minimum,
        maximum=maximum,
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
        case (first, *remaining):
            ordered = (first,) + tuple(remaining)
            counts = torch.cat(
                (
                    torch.stack(tuple(item.finite_count for item in ordered)),
                    torch.stack(
                        tuple(item.undefined_count for item in ordered)
                    ),
                )
            )
            statistics = torch.cat(
                (
                    torch.stack(tuple(item.finite_sum for item in ordered)),
                    torch.stack(
                        tuple(item.finite_square_sum for item in ordered)
                    ),
                    torch.stack(tuple(item.minimum for item in ordered)),
                    torch.stack(tuple(item.maximum for item in ordered)),
                )
            )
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
    return counts, statistics


def _copy_tensor_into_arrival_span(
    destination: torch.Tensor,
    span: tuple[int, int],
    source: torch.Tensor,
) -> None:
    destination.narrow(0, span[0], span[1] - span[0]).view(
        source.shape
    ).copy_(source.detach())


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
                compatible = (
                    integer_backend.shape == torch.Size((layout.integer_length,)),
                    floating_backend.shape
                    == torch.Size((layout.floating_length,)),
                )
                match compatible:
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
                match table.name in relation.retained_population_tables:
                    case True:
                        _copy_tensor_into_arrival_span(
                            integer_write.tensor,
                            table_layout.axis_coordinate_span,
                            table.axis_coordinates,
                        )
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
            layout=layout,
            integers=integer_write.publish(producer_stream=stream),
            floating=floating_write.publish(producer_stream=stream),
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
        metric_count = len(layout.metric_names)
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
                name=layout.name,
                axis_names=layout.axis_names,
                population_row_count=layout.population_row_count,
                axis_coordinates=integers.narrow(
                    0,
                    layout.axis_coordinate_span[0],
                    layout.axis_coordinate_span[1]
                    - layout.axis_coordinate_span[0],
                ).view(layout.axis_coordinate_shape),
                metric_names=layout.metric_names,
                metric_columns=floating.narrow(
                    0,
                    layout.metric_column_span[0],
                    layout.metric_column_span[1]
                    - layout.metric_column_span[0],
                ).view(layout.metric_column_shape),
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
        basis_name=arrival.layout.basis_name,
        retained_population_tables=(
            arrival.layout.retained_population_tables
        ),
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
    return TaskMetricRelationHostReceipt(
        basis_name=first.basis_name,
        retained_population_tables=first.retained_population_tables,
        tables=tuple(
            TaskMetricTableHostReceipt(
                name=first_table.name,
                axis_names=first_table.axis_names,
                population_row_count=sum(
                    relation.tables[table_index].population_row_count
                    for relation in relations
                ),
                axis_coordinates=torch.cat(
                    tuple(
                        relation.tables[table_index].axis_coordinates
                        for relation in relations
                    )
                ),
                metric_names=first_table.metric_names,
                metric_columns=torch.cat(
                    tuple(
                        relation.tables[table_index].metric_columns
                        for relation in relations
                    )
                ),
                finite_counts=torch.stack(
                    tuple(
                        relation.tables[table_index].finite_counts
                        for relation in relations
                    )
                ).sum(0),
                undefined_counts=torch.stack(
                    tuple(
                        relation.tables[table_index].undefined_counts
                        for relation in relations
                    )
                ).sum(0),
                finite_sums=torch.stack(
                    tuple(
                        relation.tables[table_index].finite_sums
                        for relation in relations
                    )
                ).sum(0),
                finite_square_sums=torch.stack(
                    tuple(
                        relation.tables[table_index].finite_square_sums
                        for relation in relations
                    )
                ).sum(0),
                minimums=torch.stack(
                    tuple(
                        relation.tables[table_index].minimums
                        for relation in relations
                    )
                ).amin(0),
                maximums=torch.stack(
                    tuple(
                        relation.tables[table_index].maximums
                        for relation in relations
                    )
                ).amax(0),
            )
            for table_index, first_table in enumerate(first.tables)
        ),
    )


def task_metric_receipt_table(
    relation: TaskMetricRelationHostReceipt,
    name: str,
) -> TaskMetricTableHostReceipt:
    """Select one uniquely named table from a host receipt."""

    selected = []
    for table in relation.tables:
        match table.name == name:
            case True:
                selected.append(table)
            case False:
                pass
    match tuple(selected):
        case (table,):
            return table
        case malformed:
            raise KeyError(
                f"metric receipt table {name!r} is not unique: {malformed!r}"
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


def serialize_task_metric_relation(
    relation: TaskMetricRelationHostReceipt,
) -> dict[str, object]:
    """Retain population rows and mean/variance for every task measure."""

    match relation:
        case TaskMetricRelationHostReceipt() as receipt:
            pass
        case malformed:
            raise TypeError(
                "task metric serialization requires a consumed host arrival, "
                f"not {malformed!r}"
            )
    output = []
    for table in receipt.tables:
        retain_population = table.name in receipt.retained_population_tables
        match retain_population:
            case True:
                retained_coordinates = table.axis_coordinates.tolist()
                retained_columns = {
                    name: table.metric_columns[:, index].tolist()
                    for index, name in enumerate(table.metric_names)
                }
            case False:
                retained_coordinates = []
                retained_columns = {}
        output.append(
            {
                "name": table.name,
                "axes": list(table.axis_names),
                "population_retained": retain_population,
                "population_row_count": table.population_row_count,
                "coordinates": retained_coordinates,
                "columns": retained_columns,
                "distributions": {
                    name: _metric_distribution_from_receipt(
                        table,
                        index,
                        retain_values=retain_population,
                    )
                    for index, name in enumerate(table.metric_names)
                },
            }
        )
    return {
        "basis": receipt.basis_name,
        "retained_population_tables": list(
            receipt.retained_population_tables
        ),
        "tables": output,
    }


def serialize_task_training_trajectory(
    checkpoints: Sequence[TaskCheckpointMeasurement],
) -> dict[str, object]:
    """Serialize the same task relation across retained training steps."""

    measurements = tuple(
        output
        for checkpoint in checkpoints
        for output in checkpoint.outputs
    )
    match measurements:
        case (first, *remaining):
            queue = TaskMetricRelationArrivalQueue(
                first.relation.tables[0].metric_columns.device
            )
            queue.publish(first.relation)
            for output in remaining:
                queue.publish(output.relation)
            serialized_relations = iter(
                serialize_task_metric_relation(receipt)
                for receipt in queue.finish()
            )
        case ():
            serialized_relations = iter(())
    return {
        "training_steps": [item.training_step for item in checkpoints],
        "checkpoints": [
            {
                "training_step": checkpoint.training_step,
                "policy_outputs": [
                    {
                        "policy": output.policy_name,
                        "policy_coordinates": list(output.policy_coordinates),
                        "relation": next(serialized_relations),
                    }
                    for output in checkpoint.outputs
                ],
            }
            for checkpoint in checkpoints
        ],
    }


__all__ = [
    "TaskBasisCoverMetricReceipt",
    "TaskCheckpointMeasurement",
    "TaskMetricRelationArrival",
    "TaskMetricRelationArrivalPublisher",
    "TaskMetricRelationArrivalQueue",
    "TaskMetricRelationArrivalQueueStatistics",
    "TaskMetricRelationHostReceipt",
    "TaskMetricTableHostReceipt",
    "TaskMetricRelation",
    "TaskPolicyMeasurement",
    "TaskPolicyOutput",
    "append_exhaustive_cover_sequence_rate_relation",
    "append_exhaustive_task_basis_cover_metric_receipts",
    "append_task_sequence_rate_relation",
    "concatenate_task_metric_relation_receipts",
    "consume_task_metric_relation_arrival",
    "measure_task_policy_outputs",
    "reindex_task_basis_cover_metric_receipt",
    "retain_task_basis_cover_metric_receipt",
    "serialize_task_metric_relation",
    "serialize_task_training_trajectory",
    "task_basis_cover_metric_receipt",
    "task_basis_sequence_rate_columns",
    "task_metric_loss",
    "task_metric_receipt_table",
]
