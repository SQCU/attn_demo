"""One task-basis metric reduction for training and checkpoint evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch

from src.data.basis_rows import basis_graph_field_document_relation
from src.data.task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
)
from src.dnn.modules.task_basis_metadata_types import (
    METADATA_SPARSITY_METRIC_NAMES,
)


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


class TaskBasisSecondaryRelation(NamedTuple):
    """One named secondary measurement table shared by every source.

    Moved here (2026-08-26) from the deleted
    ``codec/task_basis_evaluation_operations.py``: the table shape is part
    of the shared metric grammar, while its producers are source-owned and
    reached through ``TaskBasisSourceBinding``.
    """

    source_identities: torch.Tensor
    metric_names: tuple[str, ...]
    metric_columns: torch.Tensor


def measure_task_policy_outputs(
    task_metric_relation,
    prepared: object,
    outputs: Sequence[TaskPolicyOutput],
) -> tuple[TaskPolicyMeasurement, ...]:
    """Apply the task metric to every loss-bearing or evaluated output.

    CLEANUP NOTE (2026-08-26): this previously took a basis config and
    dispatched ``match basis: case AudioChirpletConfig() / case
    HaarTaskBasisConfig()`` — one of ten such shared-code matches left by
    the arbitrary-support-rank unification.  The metric functional is now
    supplied by the configured source's ``TaskBasisSourceBinding``
    (``binding.task_metric_relation``), so a new chirplet-consuming field
    kind adds a binding, not an arm here.  The former ``target`` parameter
    is renamed ``prepared``: every caller passed the prepared autoencoding.
    """

    measurements = []
    for output in outputs:
        measurements.append(
            TaskPolicyMeasurement(
                policy_name=output.policy_name,
                policy_coordinates=output.policy_coordinates,
                relation=task_metric_relation(
                    prepared,
                    output.reconstruction,
                ),
            )
        )
    return tuple(measurements)


def append_task_sequence_rate_relation(
    relation: TaskMetricRelation,
    packet,
    encoder_output,
    reconstruction,
) -> TaskMetricRelation:
    """Attach literal sequence rates to the same task metric relation.

    The transmitted sequence is counted from its actual ragged operands:
    geometry RVQ tokens, intrinsic sparsity-field RVQ tokens, realized
    rejection-graph RVQ tokens, and recovered coefficient rows. Graph-node
    populations measure how much structure each literal block-RVQ prefix
    summarizes; they are not themselves attention positions.
    """

    document_table = next(item for item in relation.tables if item.name == "document")
    encoding = encoder_output.encoding
    metadata = encoder_output.metadata_tokens
    augmented_document_table = TaskMetricTable(
        name=document_table.name,
        axis_names=document_table.axis_names,
        axis_coordinates=document_table.axis_coordinates,
        metric_names=(
            document_table.metric_names + METADATA_SPARSITY_METRIC_NAMES
        ),
        metric_columns=torch.cat(
            (
                document_table.metric_columns,
                metadata.sparsity_metric_columns,
            ),
            dim=1,
        ),
    )
    metadata_tokens = encoding.metadata_document_offsets.diff()
    intrinsic_tokens = metadata.sparsity_token_counts[:, 0]
    realized_tokens = metadata.sparsity_token_counts[:, 1]
    metadata_img_tokens = metadata_tokens - intrinsic_tokens - realized_tokens
    source_rows = packet.rows.document_offsets.diff()
    recovered_rows = reconstruction.document_offsets.diff()
    source_scalars = torch.zeros_like(source_rows).index_add(
        0,
        packet.rows.document_ids,
        packet.rows.valid_counts,
    )
    recovered_scalars = torch.zeros_like(recovered_rows).index_add(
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
    attention_positions = metadata_tokens + recovered_rows
    latent_scalars = recovered_rows * encoding.content_latents.shape[1]
    rate_columns = torch.stack(
        (
            packet.metadata_img_document_row_offsets.diff(),
            metadata_img_tokens,
            intrinsic_tokens,
            realized_tokens,
            metadata_tokens,
            intrinsic_nodes,
            realized_nodes,
            source_rows,
            recovered_rows,
            source_scalars,
            recovered_scalars,
            latent_scalars,
            attention_positions,
            metadata_tokens.to(torch.float32)
            / attention_positions.clamp_min(1).to(torch.float32),
            intrinsic_nodes.to(torch.float32)
            / intrinsic_tokens.clamp_min(1).to(torch.float32),
            realized_nodes.to(torch.float32)
            / realized_tokens.clamp_min(1).to(torch.float32),
        ),
        dim=1,
    ).to(torch.float32)
    return TaskMetricRelation(
        basis_name=relation.basis_name,
        retained_population_tables=relation.retained_population_tables
        + ("sequence_rate",),
        tables=tuple(
            augmented_document_table if table.name == "document" else table
            for table in relation.tables
        )
        + (
            TaskMetricTable(
                name="sequence_rate",
                axis_names=document_table.axis_names,
                axis_coordinates=document_table.axis_coordinates,
                metric_names=(
                    "metadata_img_rows",
                    "metadata_img_rvq_tokens",
                    "intrinsic_sparsity_rvq_tokens",
                    "realized_rejection_graph_rvq_tokens",
                    "total_metadata_tokens",
                    "intrinsic_sparsity_field_nodes",
                    "realized_rejection_graph_nodes",
                    "source_selected_coefficient_rows",
                    "recovered_coefficient_rows",
                    "source_selected_coefficient_scalars",
                    "recovered_coefficient_scalars",
                    "continuous_latent_scalars",
                    "attention_sequence_positions",
                    "metadata_attention_position_fraction",
                    "intrinsic_nodes_per_rvq_token",
                    "realized_nodes_per_rvq_token",
                ),
                metric_columns=rate_columns,
            ),
        ),
    )


def task_metric_loss(
    relation: TaskMetricRelation,
    *,
    table: str,
    metric: str,
) -> torch.Tensor:
    """Reduce a named retained task column into its training objective."""

    selected = next(item for item in relation.tables if item.name == table)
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
    if not count:
        return {
            "count": 0,
            "undefined_count": int(values.shape[0]),
            "values_retained": retain_values,
            "values": [],
        }
    return {
        "count": count,
        "undefined_count": int(values.shape[0] - count),
        "mean": float(finite.mean()),
        "variance": float(finite.var(unbiased=False)),
        "minimum": float(finite.min()),
        "maximum": float(finite.max()),
        "values_retained": retain_values,
        "values": finite.tolist() if retain_values else [],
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
        output.append(
            {
                "name": table.name,
                "axes": list(table.axis_names),
                "population_retained": retain_population,
                "population_row_count": int(coordinates.shape[0]),
                "coordinates": (
                    coordinates.tolist() if retain_population else []
                ),
                "columns": (
                    {
                        name: columns[:, index].tolist()
                        for index, name in enumerate(table.metric_names)
                    }
                    if retain_population
                    else {}
                ),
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
    "TaskBasisSecondaryRelation",
    "TaskCheckpointMeasurement",
    "TaskMetricRelation",
    "TaskPolicyMeasurement",
    "TaskPolicyOutput",
    "append_task_sequence_rate_relation",
    "measure_task_policy_outputs",
    "concatenate_task_metric_relations",
    "retain_task_metric_relation",
    "serialize_task_metric_relation",
    "serialize_task_training_trajectory",
    "task_metric_loss",
]
