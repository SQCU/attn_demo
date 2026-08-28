"""Bounded chromatic evidence for ragged motion-chirplet documents."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image
import torch
import torch.nn.functional as torch_functional
from de_fault_transformer.arrival import Arrival

from codec.metric_figure_rendering import (
    MetricFigureLayout,
    MetricSeries,
    write_metric_grid,
)
from codec.named_tensor_arrival import CudaNamedTensorArrivalPublisher
from codec.repository_paths import repository_reference
from codec.task_basis_artifacts import (
    coefficient_difference_atlases,
    representative_document_ordinals,
    selected_metric_rows,
    task_metric_table,
)
from src.data.basis_rows import PackedBasisLayout, PackedBasisRows
from src.data.coefficient_population_preconditioning import (
    COEFFICIENT_POPULATION_PRECONDITIONING_LAW,
)
from src.data.motion_chirplet_source_documents import (
    MOTION_RUNTIME_SCALAR_COUNT,
)
from src.data.task_metric_relation import TaskMetricRelation
from src.data.video_export import write_rgb_video


MOTION_TRAJECTORY_METRICS = (
    "autoencoding_coefficient_mse",
    "support_recall",
    "support_precision",
    "coefficient_histogram_kl",
)

MOTION_SECONDARY_TRAJECTORY_METRICS = (
    (
        "error_after_finite_product_motion_chirplet_exact_dual_"
        "chromatic_field_mse"
    ),
    (
        "channel_histogram_kl_after_finite_product_motion_chirplet_"
        "exact_dual_chromatic_field"
    ),
    "spatial_error_covariance_vertical_vertical",
    "spatial_error_covariance_vertical_horizontal",
    "spatial_error_covariance_horizontal_horizontal",
)


class MotionChirpletArtifactLayout(NamedTuple):
    policy_name: str
    critical_epsilon: float
    child_logit_tail_mass: float
    representative_names: tuple[str, ...]
    representative_source_identities: tuple[int, ...]
    video_size: int
    video_frame_rate: int
    coefficient_atlas_size: int
    coefficient_error_magnification: float
    metric_figure_layout: MetricFigureLayout


class MotionChirpletArtifactArrival(NamedTuple):
    values: Arrival[dict[str, tuple[float | int, ...]]]
    layout: MotionChirpletArtifactLayout


def _retain_arrived_values(values):
    return values


def _motion_montage(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    *,
    size: int,
    error_magnification: float,
) -> torch.Tensor:
    signal_scale = torch.maximum(
        target.abs().amax(),
        reconstruction.abs().amax(),
    ).clamp_min(torch.finfo(torch.float32).tiny)
    difference = target - reconstruction
    difference_false_color = torch.stack(
        (
            difference.clamp_min(0.0).mean(-1),
            0.35 * difference.abs().mean(-1),
            (-difference).clamp_min(0.0).mean(-1),
        ),
        dim=-1,
    )
    panels = torch.cat(
        (
            (target / signal_scale).clamp(0.0, 1.0),
            (reconstruction / signal_scale).clamp(0.0, 1.0),
            (
                difference_false_color
                * error_magnification
                / signal_scale
            ).clamp(0.0, 1.0),
        )
    ).permute(0, 3, 1, 2)
    panel_size = size // 2
    panels = torch_functional.interpolate(
        panels,
        size=(panel_size, panel_size),
        mode="bilinear",
        align_corners=False,
    )
    frame_count = target.shape[0]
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


def _selected_motion_montages(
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
            :MOTION_RUNTIME_SCALAR_COUNT,
        ].reshape(
            *target_extents,
            MOTION_RUNTIME_SCALAR_COUNT,
        )
        reconstruction_field = reconstruction.values[
            reconstruction_begin:reconstruction_end,
            :MOTION_RUNTIME_SCALAR_COUNT,
        ].reshape(*reconstruction_extents, MOTION_RUNTIME_SCALAR_COUNT)
        montages.append(
            _motion_montage(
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


def _publish_motion_chirplet_artifacts(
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
) -> MotionChirpletArtifactArrival | None:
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
    source_identities = document_relation.axis_coordinates[selected, 0]
    montages, frame_counts = _selected_motion_montages(
        target_fields,
        reconstruction_fields,
        selected_documents,
        size=video_size,
        error_magnification=coefficient_error_magnification,
    )
    metric_counts, metric_coordinates, metric_columns = (
        selected_metric_rows(
            relation,
            "coefficient_time",
            source_identities,
            MOTION_TRAJECTORY_METRICS,
        )
    )
    secondary_metric_counts, secondary_metric_coordinates, secondary_metric_columns = (
        selected_metric_rows(
            secondary_relation,
            "secondary_field_time",
            source_identities,
            MOTION_SECONDARY_TRAJECTORY_METRICS,
        )
    )
    atlases = coefficient_difference_atlases(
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
            ("motion_montages", montages),
            ("metric_counts", metric_counts),
            ("metric_coordinates", metric_coordinates),
            ("metric_columns", metric_columns),
            ("secondary_metric_counts", secondary_metric_counts),
            ("secondary_metric_coordinates", secondary_metric_coordinates),
            ("secondary_metric_columns", secondary_metric_columns),
            ("coefficient_difference_atlases", atlases),
        )
    )
    match arrival:
        case None:
            return None
        case _:
            return MotionChirpletArtifactArrival(
                values=arrival,
                layout=MotionChirpletArtifactLayout(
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
                    video_size=video_size,
                    video_frame_rate=video_frame_rate,
                    coefficient_atlas_size=coefficient_atlas_size,
                    coefficient_error_magnification=(
                        coefficient_error_magnification
                    ),
                    metric_figure_layout=metric_figure_layout,
                ),
            )


def _write_difference_atlas(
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


def _trajectory_series(
    coordinates: Sequence[float | int],
    columns: Sequence[float | int],
    *,
    metric_names: tuple[str, ...],
) -> tuple[MetricSeries, ...]:
    values = torch.tensor(columns, dtype=torch.float64).view(
        -1,
        len(metric_names),
    )
    x_values = tuple(float(value) for value in coordinates)
    return tuple(
        MetricSeries(
            title=name,
            x_label="time frame",
            x_values=x_values,
            center_values=tuple(
                float(value) for value in values[:, position].tolist()
            ),
            lower_values=None,
            upper_values=None,
        )
        for position, name in enumerate(metric_names)
    )


def consume_motion_chirplet_artifacts(
    arrival: MotionChirpletArtifactArrival,
    output_directory: str | Path,
) -> dict[str, object]:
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
    video_scalar_count = 3 * layout.video_size**2
    atlas_scalar_count = 3 * layout.coefficient_atlas_size**2
    records = []
    for position, name in enumerate(layout.representative_names):
        prefix = (
            f"{name}_{layout.policy_name}_epsilon_{layout.critical_epsilon:g}"
            f"_tail_{layout.child_logit_tail_mass:g}"
        )
        frame_count = frame_counts[position]
        frame_begin = frame_cursor * video_scalar_count
        frame_end = (frame_cursor + frame_count) * video_scalar_count
        video_path = output / f"{prefix}_motion_reconstruction.mp4"
        write_rgb_video(
            video_path,
            torch.tensor(
                values["motion_montages"][frame_begin:frame_end],
                dtype=torch.float32,
            ).view(frame_count, layout.video_size, layout.video_size, 3),
            rate=layout.video_frame_rate,
        )
        atlas_begin = position * atlas_scalar_count
        atlas_path = output / f"{prefix}_coefficient_difference.png"
        _write_difference_atlas(
            atlas_path,
            values["coefficient_difference_atlases"][
                atlas_begin : atlas_begin + atlas_scalar_count
            ],
            size=layout.coefficient_atlas_size,
        )
        metric_count = metric_counts[position]
        metric_width = len(MOTION_TRAJECTORY_METRICS)
        metric_begin = metric_cursor * metric_width
        series = _trajectory_series(
            values["metric_coordinates"][
                metric_cursor : metric_cursor + metric_count
            ],
            values["metric_columns"][
                metric_begin : metric_begin + metric_count * metric_width
            ],
            metric_names=MOTION_TRAJECTORY_METRICS,
        )
        metric_path = output / f"{prefix}_coefficient_metrics_vs_time.png"
        write_metric_grid(
            metric_path,
            series,
            layout.metric_figure_layout,
            heading=(
                f"Motion chirplet task metrics | {layout.policy_name} | "
                f"epsilon={layout.critical_epsilon:g} "
                f"tail={layout.child_logit_tail_mass:g}"
            ),
        )
        secondary_metric_count = secondary_metric_counts[position]
        secondary_metric_width = len(MOTION_SECONDARY_TRAJECTORY_METRICS)
        secondary_metric_begin = secondary_metric_cursor * secondary_metric_width
        secondary_series = _trajectory_series(
            values["secondary_metric_coordinates"][
                secondary_metric_cursor : (
                    secondary_metric_cursor + secondary_metric_count
                )
            ],
            values["secondary_metric_columns"][
                secondary_metric_begin : (
                    secondary_metric_begin
                    + secondary_metric_count * secondary_metric_width
                )
            ],
            metric_names=MOTION_SECONDARY_TRAJECTORY_METRICS,
        )
        secondary_metric_path = output / f"{prefix}_synthesis_metrics_vs_time.png"
        write_metric_grid(
            secondary_metric_path,
            secondary_series,
            layout.metric_figure_layout,
            heading=(
                "Motion named-synthesis spatial/color metrics | "
                f"{layout.policy_name} | epsilon={layout.critical_epsilon:g} "
                f"tail={layout.child_logit_tail_mass:g}"
            ),
        )
        records.append(
            {
                "case": "motion_chirplet_source_form_representative_v1",
                "representative": name,
                "source_identity": layout.representative_source_identities[
                    position
                ],
                "document_index": int(
                    values["representative_document_indices"][position]
                ),
                "motion_reconstruction_video": repository_reference(video_path),
                "video_layout": (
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
                "named_synthesis_metric_trajectory": repository_reference(
                    secondary_metric_path
                ),
            }
        )
        frame_cursor += frame_count
        metric_cursor += metric_count
        secondary_metric_cursor += secondary_metric_count
    return {
        "case": "motion_chirplet_source_form_artifacts_v1",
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


def publish_motion_chirplet_artifacts(
    device: torch.device,
    *args,
    **kwargs,
) -> MotionChirpletArtifactArrival | None:
    publisher = CudaNamedTensorArrivalPublisher(device, torch.float32)
    return _publish_motion_chirplet_artifacts(publisher, *args, **kwargs)


__all__ = [
    "MotionChirpletArtifactArrival",
    "MotionChirpletArtifactLayout",
    "consume_motion_chirplet_artifacts",
    "publish_motion_chirplet_artifacts",
]
