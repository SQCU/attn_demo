"""One task-basis metric reduction for training and checkpoint evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch

from src.data import basis_geometry as geometry_schema
from src.data.basis_rows import basis_graph_field_document_relation
from src.data.task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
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
    selected_task_basis_metric_relation,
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
                relation=selected_task_basis_metric_relation(
                    source_case,
                    prepared,
                    output.reconstruction,
                ),
            )
        )
    return tuple(measurements)


def _task_metric_table(
    relation: TaskMetricRelation,
    name: str,
) -> TaskMetricTable:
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
            raise KeyError(f"metric table {name!r} is not unique: {malformed!r}")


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
            metadata_tokens.to(torch.float32)
            / encoder_attention_positions.clamp_min(1).to(torch.float32),
            metadata_tokens.to(torch.float32)
            / decoder_attention_positions.clamp_min(1).to(torch.float32),
            intrinsic_nodes.to(torch.float32)
            / intrinsic_tokens.clamp_min(1).to(torch.float32),
            realized_nodes.to(torch.float32)
            / realized_tokens.clamp_min(1).to(torch.float32),
        ),
        dim=1,
    ).to(torch.float32)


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

    document_table = _task_metric_table(relation, "document")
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
    document_table = _task_metric_table(relation, "document")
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
    decoded_geometry,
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
            for packet, encoder_output, reconstruction in zip(
                packets,
                encoder_outputs,
                reconstructions,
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

    selected = _task_metric_table(relation, table)
    position = selected.metric_names.index(metric)
    return selected.metric_columns[:, position].mean()


def retain_task_metric_relation(
    relation: TaskMetricRelation,
) -> TaskMetricRelation:
    """Retain one measured relation on host without changing its tables."""

    return TaskMetricRelation(
        basis_name=relation.basis_name,
        retained_population_tables=relation.retained_population_tables,
        tables=tuple(
            TaskMetricTable(
                name=table.name,
                axis_names=table.axis_names,
                axis_coordinates=table.axis_coordinates.detach().to("cpu"),
                metric_names=table.metric_names,
                metric_columns=table.metric_columns.detach().to("cpu"),
            )
            for table in relation.tables
        ),
    )


def concatenate_task_metric_relations(
    relations: Sequence[TaskMetricRelation],
) -> TaskMetricRelation:
    """Concatenate independently measured documents in the shared grammar."""

    first = relations[0]
    return TaskMetricRelation(
        basis_name=first.basis_name,
        retained_population_tables=first.retained_population_tables,
        tables=tuple(
            TaskMetricTable(
                name=first_table.name,
                axis_names=first_table.axis_names,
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
            )
            for table_index, first_table in enumerate(first.tables)
        ),
    )


def _metric_distribution(
    values: torch.Tensor,
    *,
    retain_values: bool,
) -> dict[str, object]:
    finite = values[torch.isfinite(values)]
    count = int(finite.shape[0])
    match count:
        case 0:
            return {
                "count": 0,
                "undefined_count": int(values.shape[0]),
                "values_retained": retain_values,
                "values": [],
            }
        case _:
            match retain_values:
                case True:
                    retained_values = finite.tolist()
                case False:
                    retained_values = []
            return {
                "count": count,
                "undefined_count": int(values.shape[0] - count),
                "mean": float(finite.mean()),
                "variance": float(finite.var(unbiased=False)),
                "minimum": float(finite.min()),
                "maximum": float(finite.max()),
                "values_retained": retain_values,
                "values": retained_values,
            }


def serialize_task_metric_relation(
    relation: TaskMetricRelation,
) -> dict[str, object]:
    """Retain population rows and mean/variance for every task measure."""

    output = []
    for table in relation.tables:
        coordinates = table.axis_coordinates.detach().to("cpu")
        columns = table.metric_columns.detach().to(torch.float64).to("cpu")
        retain_population = table.name in relation.retained_population_tables
        match retain_population:
            case True:
                retained_coordinates = coordinates.tolist()
                retained_columns = {
                    name: columns[:, index].tolist()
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
                "population_row_count": int(coordinates.shape[0]),
                "coordinates": retained_coordinates,
                "columns": retained_columns,
                "distributions": {
                    name: _metric_distribution(
                        columns[:, index],
                        retain_values=retain_population,
                    )
                    for index, name in enumerate(table.metric_names)
                },
            }
        )
    return {
        "basis": relation.basis_name,
        "retained_population_tables": list(
            relation.retained_population_tables
        ),
        "tables": output,
    }


def serialize_task_training_trajectory(
    checkpoints: Sequence[TaskCheckpointMeasurement],
) -> dict[str, object]:
    """Serialize the same task relation across retained training steps."""

    return {
        "training_steps": [item.training_step for item in checkpoints],
        "checkpoints": [
            {
                "training_step": checkpoint.training_step,
                "policy_outputs": [
                    {
                        "policy": output.policy_name,
                        "policy_coordinates": list(output.policy_coordinates),
                        "relation": serialize_task_metric_relation(
                            output.relation
                        ),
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
    "TaskMetricRelation",
    "TaskPolicyMeasurement",
    "TaskPolicyOutput",
    "append_exhaustive_cover_sequence_rate_relation",
    "append_exhaustive_task_basis_cover_metric_receipts",
    "append_task_sequence_rate_relation",
    "concatenate_task_metric_relations",
    "measure_task_policy_outputs",
    "reindex_task_basis_cover_metric_receipt",
    "retain_task_basis_cover_metric_receipt",
    "retain_task_metric_relation",
    "serialize_task_metric_relation",
    "serialize_task_training_trajectory",
    "task_basis_cover_metric_receipt",
    "task_basis_sequence_rate_columns",
    "task_metric_loss",
]
