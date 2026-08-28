"""Bounded pulse-echo evidence through the normal task artifact path."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image
import torch
import torch.nn.functional as F
from de_fault_transformer.arrival import Arrival

from codec.metric_figure_rendering import (
    MetricFigureLayout,
    MetricSeries,
    write_metric_grid,
)
from codec.named_tensor_arrival import CudaNamedTensorArrivalPublisher
from codec.pulse_echo_presentation import chromatic_range_beam_projection
from codec.repository_paths import repository_reference
from codec.task_basis_artifacts import (
    coefficient_difference_atlases,
    mean_metric_rows_over_trailing_coordinates,
    representative_document_ordinals,
    selected_metric_rows,
    task_metric_table,
)
from src.data.basis_rows import PackedBasisLayout, PackedBasisRows
from src.data.coefficient_population_preconditioning import (
    COEFFICIENT_POPULATION_PRECONDITIONING_LAW,
)
from src.data.pulse_echo_source_documents import (
    PULSE_ECHO_RUNTIME_SCALAR_COUNT,
)
from src.data.task_metric_relation import TaskMetricRelation
from src.data.video_export import write_rgb_video


PULSE_ECHO_SECONDARY_TRAJECTORY_METRICS = (
    (
        "error_after_finite_product_pulse_echo_chirplet_exact_dual_"
        "receiver_field_mse"
    ),
    (
        "channel_histogram_kl_after_finite_product_pulse_echo_chirplet_"
        "exact_dual_receiver_field"
    ),
    "spatial_error_covariance_elevation_elevation",
    "spatial_error_covariance_elevation_azimuth",
    "spatial_error_covariance_azimuth_azimuth",
)


class PulseEchoArtifactLayout(NamedTuple):
    policy_name: str
    critical_epsilon: float
    child_logit_tail_mass: float
    representative_names: tuple[str, ...]
    representative_source_identities: tuple[int, ...]
    metric_names: tuple[str, ...]
    secondary_metric_names: tuple[str, ...]
    video_size: int
    video_frame_rate: int
    coefficient_atlas_size: int
    coefficient_error_magnification: float
    metric_figure_layout: MetricFigureLayout


class PulseEchoArtifactArrival(NamedTuple):
    values: Arrival[dict[str, tuple[float | int, ...]]]
    layout: PulseEchoArtifactLayout


def _retain_arrived_values(values):
    return values


def _presentation_montage(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    *,
    size: int,
    error_magnification: float,
) -> torch.Tensor:
    target_projection = chromatic_range_beam_projection(target)
    reconstruction_projection = chromatic_range_beam_projection(reconstruction)
    difference = target_projection - reconstruction_projection
    difference_false_color = torch.stack(
        (
            difference.clamp_min(0.0).mean(-1),
            0.35 * difference.abs().mean(-1),
            (-difference).clamp_min(0.0).mean(-1),
        ),
        dim=-1,
    )
    signal_scale = torch.maximum(
        target_projection.amax(),
        reconstruction_projection.amax(),
    ).clamp_min(torch.finfo(torch.float32).tiny)
    panels = torch.cat(
        (
            target_projection / signal_scale,
            reconstruction_projection / signal_scale,
            (
                difference_false_color
                * error_magnification
                / signal_scale
            ).clamp(0.0, 1.0),
        )
    ).permute(0, 3, 1, 2)
    panel_size = size // 2
    panels = F.interpolate(
        panels,
        size=(panel_size, panel_size),
        mode="bilinear",
        align_corners=False,
    )
    frame_count = target_projection.shape[0]
    target_panel, reconstruction_panel, difference_panel = panels.split(
        frame_count
    )
    montage = panels.new_zeros(frame_count, 3, size, size)
    montage[:, :, :panel_size, :panel_size] = target_panel
    montage[:, :, :panel_size, panel_size:] = reconstruction_panel
    montage[:, :, panel_size:, :panel_size] = difference_panel
    montage[:, :, panel_size:, panel_size:] = torch.maximum(
        target_panel,
        reconstruction_panel,
    )
    return montage.permute(0, 2, 3, 1)


def _selected_field_montages(
    target,
    reconstruction,
    selected_documents: tuple[int, ...],
    *,
    size: int,
    error_magnification: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    montages = []
    frame_counts = []
    for document in selected_documents:
        target_extents = tuple(
            int(value) for value in target.domain_extents[document]
        )
        reconstruction_extents = tuple(
            int(value) for value in reconstruction.domain_extents[document]
        )
        target_begin = int(target.document_offsets[document])
        target_end = int(target.document_offsets[document + 1])
        reconstruction_begin = int(reconstruction.document_offsets[document])
        reconstruction_end = int(reconstruction.document_offsets[document + 1])
        target_field = target.values[
            target_begin:target_end,
            :PULSE_ECHO_RUNTIME_SCALAR_COUNT,
        ].reshape(
            *target_extents,
            PULSE_ECHO_RUNTIME_SCALAR_COUNT,
        )
        reconstruction_field = reconstruction.values[
            reconstruction_begin:reconstruction_end,
            :PULSE_ECHO_RUNTIME_SCALAR_COUNT,
        ].reshape(*reconstruction_extents, PULSE_ECHO_RUNTIME_SCALAR_COUNT)
        montages.append(
            _presentation_montage(
                target_field,
                reconstruction_field,
                size=size,
                error_magnification=error_magnification,
            )
        )
        frame_counts.append(target_extents[0])
    return (
        torch.cat(tuple(montages)),
        torch.tensor(
            frame_counts,
            dtype=torch.int64,
            device=target.values.device,
        ),
    )


def _selected_slow_time_mean_metric_trajectory(
    relation: TaskMetricRelation,
    selected_source_identities: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[str, ...]]:
    metric_names = (
        "autoencoding_coefficient_mse",
        "support_recall",
        "support_precision",
        "coefficient_histogram_kl",
    )
    counts, coordinates, columns = selected_metric_rows(
        relation,
        "coefficient_time",
        selected_source_identities,
        metric_names,
    )
    reduced_counts, reduced_coordinates, reduced_columns = (
        mean_metric_rows_over_trailing_coordinates(
            counts,
            coordinates,
            columns,
        )
    )
    return reduced_counts, reduced_coordinates, reduced_columns, metric_names


def _publish_pulse_echo_artifacts(
    publisher: CudaNamedTensorArrivalPublisher,
    target_fields,
    reconstruction_fields,
    target_documents,
    reconstruction_rows: PackedBasisRows,
    complete_layout: PackedBasisLayout,
    relation: TaskMetricRelation,
    secondary_relation: TaskMetricRelation,
    *,
    policy_name: str,
    critical_epsilon: float,
    child_logit_tail_mass: float,
    representative_source_identities: tuple[int, ...],
    video_size: int,
    video_frame_rate: int,
    coefficient_atlas_size: int,
    coefficient_error_magnification: float,
    metric_figure_layout: MetricFigureLayout,
) -> PulseEchoArtifactArrival | None:
    document_relation = task_metric_table(relation, "document")
    selected_documents = representative_document_ordinals(
        tuple(int(value) for value in target_fields.source_identities),
        representative_source_identities,
    )
    selected = torch.tensor(
        selected_documents,
        dtype=torch.int64,
        device=document_relation.axis_coordinates.device,
    )
    selected_source_identities = document_relation.axis_coordinates[
        selected,
        0,
    ]
    montages, frame_counts = _selected_field_montages(
        target_fields,
        reconstruction_fields,
        selected_documents,
        size=video_size,
        error_magnification=coefficient_error_magnification,
    )
    metric_counts, metric_coordinates, metric_columns, metric_names = (
        _selected_slow_time_mean_metric_trajectory(
            relation,
            selected_source_identities,
        )
    )
    secondary_rows = selected_metric_rows(
            secondary_relation,
            "secondary_field_time",
            selected_source_identities,
            PULSE_ECHO_SECONDARY_TRAJECTORY_METRICS,
    )
    (
        secondary_metric_counts,
        secondary_metric_coordinates,
        secondary_metric_columns,
    ) = mean_metric_rows_over_trailing_coordinates(*secondary_rows)
    difference_atlases = coefficient_difference_atlases(
        target_documents.complete_rows,
        reconstruction_rows,
        complete_layout,
        selected_documents,
        size=coefficient_atlas_size,
        magnification=coefficient_error_magnification,
    )
    arrival = publisher.publish(
        (
            ("representative_document_indices", selected),
            ("frame_counts", frame_counts),
            ("slow_time_montages", montages),
            ("metric_counts", metric_counts),
            ("metric_coordinates", metric_coordinates),
            ("metric_columns", metric_columns),
            ("secondary_metric_counts", secondary_metric_counts),
            ("secondary_metric_coordinates", secondary_metric_coordinates),
            ("secondary_metric_columns", secondary_metric_columns),
            ("coefficient_difference_atlases", difference_atlases),
        )
    )
    match arrival:
        case None:
            return None
        case _:
            return PulseEchoArtifactArrival(
                values=arrival,
                layout=PulseEchoArtifactLayout(
                    policy_name=policy_name,
                    critical_epsilon=critical_epsilon,
                    child_logit_tail_mass=child_logit_tail_mass,
                    representative_names=tuple(
                        f"source_identity_{value}"
                        for value in representative_source_identities
                    ),
                    representative_source_identities=tuple(
                        int(value) for value in representative_source_identities
                    ),
                    metric_names=metric_names,
                    secondary_metric_names=(
                        PULSE_ECHO_SECONDARY_TRAJECTORY_METRICS
                    ),
                    video_size=video_size,
                    video_frame_rate=video_frame_rate,
                    coefficient_atlas_size=coefficient_atlas_size,
                    coefficient_error_magnification=(
                        coefficient_error_magnification
                    ),
                    metric_figure_layout=metric_figure_layout,
                ),
            )


def _write_coefficient_difference_atlas(
    path: Path,
    values: Sequence[float | int],
    *,
    size: int,
) -> None:
    pixels = (
        torch.tensor(values, dtype=torch.float32)
        .view(3, size, size)
        .permute(1, 2, 0)
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .numpy()
    )
    Image.fromarray(pixels, mode="RGB").save(path)


def _metric_series(
    names: tuple[str, ...],
    coordinates: Sequence[float | int],
    columns: Sequence[float | int],
) -> tuple[MetricSeries, ...]:
    values = torch.tensor(columns, dtype=torch.float64).view(-1, len(names))
    x_values = tuple(float(value) for value in coordinates)
    return tuple(
        MetricSeries(
            title=name,
            x_label="slow-time index",
            x_values=x_values,
            center_values=tuple(
                float(value) for value in values[:, position].tolist()
            ),
            lower_values=None,
            upper_values=None,
        )
        for position, name in enumerate(names)
    )


def consume_pulse_echo_artifacts(
    arrival: PulseEchoArtifactArrival,
    output_directory: str | Path,
) -> dict[str, object]:
    """Render three bounded evidence objects for each selected document."""

    values = arrival.values.wait_consume(_retain_arrived_values)
    layout = arrival.layout
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    frame_counts = tuple(int(value) for value in values["frame_counts"])
    metric_counts = tuple(int(value) for value in values["metric_counts"])
    secondary_metric_counts = tuple(
        int(value) for value in values["secondary_metric_counts"]
    )
    frame_cursor = 0
    metric_cursor = 0
    secondary_metric_cursor = 0
    atlas_scalar_count = 3 * layout.coefficient_atlas_size**2
    video_frame_scalar_count = 3 * layout.video_size**2
    records = []
    for position, name in enumerate(layout.representative_names):
        prefix = (
            f"{name}_{layout.policy_name}_epsilon_{layout.critical_epsilon:g}"
            f"_tail_{layout.child_logit_tail_mass:g}"
        )
        frame_count = frame_counts[position]
        frame_begin = frame_cursor * video_frame_scalar_count
        frame_end = (frame_cursor + frame_count) * video_frame_scalar_count
        montage = torch.tensor(
            values["slow_time_montages"][frame_begin:frame_end],
            dtype=torch.float32,
        ).view(frame_count, layout.video_size, layout.video_size, 3)
        video_path = output / f"{prefix}_slow_time_reconstruction.mp4"
        write_rgb_video(video_path, montage, rate=layout.video_frame_rate)

        atlas_begin = position * atlas_scalar_count
        atlas_end = atlas_begin + atlas_scalar_count
        atlas_path = output / f"{prefix}_coefficient_difference.png"
        _write_coefficient_difference_atlas(
            atlas_path,
            values["coefficient_difference_atlases"][atlas_begin:atlas_end],
            size=layout.coefficient_atlas_size,
        )

        metric_count = metric_counts[position]
        metric_width = len(layout.metric_names)
        metric_begin = metric_cursor * metric_width
        metric_end = (metric_cursor + metric_count) * metric_width
        series = _metric_series(
            layout.metric_names,
            values["metric_coordinates"][
                metric_cursor : metric_cursor + metric_count
            ],
            values["metric_columns"][metric_begin:metric_end],
        )
        metric_path = (
            output
            / f"{prefix}_coefficient_metrics_fast_time_mean_vs_slow_time.png"
        )
        write_metric_grid(
            metric_path,
            series,
            layout.metric_figure_layout,
            heading=(
                "Pulse-echo chirplet task metrics, mean over fast time | "
                f"{layout.policy_name} | "
                f"epsilon={layout.critical_epsilon:g} "
                f"tail={layout.child_logit_tail_mass:g}"
            ),
        )
        secondary_metric_count = secondary_metric_counts[position]
        secondary_metric_width = len(layout.secondary_metric_names)
        secondary_metric_begin = secondary_metric_cursor * secondary_metric_width
        secondary_metric_end = (
            secondary_metric_begin
            + secondary_metric_count * secondary_metric_width
        )
        secondary_series = _metric_series(
            layout.secondary_metric_names,
            values["secondary_metric_coordinates"][
                secondary_metric_cursor : (
                    secondary_metric_cursor + secondary_metric_count
                )
            ],
            values["secondary_metric_columns"][
                secondary_metric_begin:secondary_metric_end
            ],
        )
        secondary_metric_path = (
            output
            / f"{prefix}_receiver_field_metrics_fast_time_mean_vs_slow_time.png"
        )
        write_metric_grid(
            secondary_metric_path,
            secondary_series,
            layout.metric_figure_layout,
            heading=(
                "Pulse-echo exact-dual receiver-field metrics, mean over "
                "fast time | "
                f"{layout.policy_name} | epsilon={layout.critical_epsilon:g} "
                f"tail={layout.child_logit_tail_mass:g}"
            ),
        )
        records.append(
            {
                "case": "pulse_echo_chirplet_source_form_representative_v1",
                "representative": name,
                "source_identity": layout.representative_source_identities[
                    position
                ],
                "document_index": int(
                    values["representative_document_indices"][position]
                ),
                "slow_time_reconstruction_video": repository_reference(
                    video_path
                ),
                "slow_time_video_layout": (
                    "target_top_left_reconstruction_top_right_"
                    "difference_bottom_left_channelwise_maximum_bottom_right"
                ),
                "coefficient_difference_false_color": repository_reference(
                    atlas_path
                ),
                "coefficient_difference_layout": (
                    "lexicographic_task_coordinate_union_row_by_"
                    "runtime_scalar_lane"
                ),
                "coefficient_metric_trajectory": repository_reference(
                    metric_path
                ),
                "coefficient_metric_trajectory_reduction": (
                    "arithmetic_mean_over_fast_time_at_each_slow_time"
                ),
                "named_synthesis_metric_trajectory": repository_reference(
                    secondary_metric_path
                ),
                "named_synthesis_metric_trajectory_reduction": (
                    "arithmetic_mean_over_fast_time_at_each_slow_time"
                ),
            }
        )
        frame_cursor += frame_count
        metric_cursor += metric_count
        secondary_metric_cursor += secondary_metric_count
    return {
        "case": "pulse_echo_chirplet_source_form_artifacts_v1",
        "policy": layout.policy_name,
        "critical_epsilon": layout.critical_epsilon,
        "child_logit_tail_mass": layout.child_logit_tail_mass,
        "coefficient_error_magnification": (
            layout.coefficient_error_magnification
        ),
        "coefficient_difference_normalization": (
            COEFFICIENT_POPULATION_PRECONDITIONING_LAW
        ),
        "representatives": records,
    }


def publish_pulse_echo_artifacts(
    device: torch.device,
    *args,
    **kwargs,
) -> PulseEchoArtifactArrival | None:
    publisher = CudaNamedTensorArrivalPublisher(device, torch.float32)
    return _publish_pulse_echo_artifacts(publisher, *args, **kwargs)


__all__ = [
    "PulseEchoArtifactArrival",
    "PulseEchoArtifactLayout",
    "consume_pulse_echo_artifacts",
    "publish_pulse_echo_artifacts",
]
