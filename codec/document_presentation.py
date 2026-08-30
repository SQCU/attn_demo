"""ONE output-form presentation keyed by the declared (T, S, C) signature.

Renderers are selected by the declared signature — ``T`` temporal axes,
``S = R - T`` support axes, ``C`` runtime channel lanes — never by a source
kind.  This module replaces the eight per-kind artifact/evaluation files and
the audio artifact rendering terminal.  The branches:

- ``(0, 2)`` raster image: target / reconstruction / false-color-difference
  PNG triple.  ``C == 3`` maps lanes to RGB, ``C == 1`` renders
  grayscale-replicated, any other lane count is a declared-operand TypeError.
- ``(1, 0)`` waveform: target/reconstruction WAV at the declared presentation
  ``sample_rate`` plus the secondary metric grid versus seconds.
- ``(1, 1 | 2)`` field video: per-frame three-panel montage (target top,
  reconstruction middle, false-color difference bottom) over the single
  temporal axis.
- ``(2, 2)`` phase-false-color slow-time montage: the same three-panel law
  after ``chromatic_range_beam_projection`` collapses fast time and the
  support aperture to chromatic frames; secondary trajectories reduce to the
  leading temporal axis through the T-dictated mean over trailing
  coordinates.

Every branch renders the coefficient-difference atlas through the one
lexicographic law (``coefficient_difference_atlases``), sigma-normalized
against the complete layout.  Selection appears only as one opaque
descriptor produced from the active selection law; no renderer touches
selection parameters.
"""

from __future__ import annotations

import math
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image
import torch
import torch.nn.functional as torch_functional
from de_fault_transformer.arrival import Arrival

from codec.metric_figure_rendering import (
    MetricFigureLayout,
    MetricSeries,
    metric_figure_layout_from_mapping,
    write_metric_grid,
)
from codec.named_tensor_arrival import CudaNamedTensorArrivalPublisher
from codec.repository_paths import repository_reference
from codec.task_basis_artifacts import (
    coefficient_difference_atlases,
    mean_metric_rows_over_trailing_coordinates,
    representative_document_ordinals,
    retain_arrived_values,
    selected_metric_rows,
    task_metric_table,
)
from src.data.header import (
    BasisRejectionPolicy,
    TaskBasisSelection,
    selection_epsilon_and_tail,
)
from src.data.video_export import write_rgb_video


class OutputFormSignature(NamedTuple):
    """The declared presentation key: axis structure plus channel lanes."""

    temporal_axis_count: int
    support_axis_count: int
    channel_count: int
    temporal_axis_names: tuple[str, ...]
    support_axis_names: tuple[str, ...]
    functional_name: str


class OutputFormArtifactLayout(NamedTuple):
    """Host operands for one published output-form artifact set."""

    signature: OutputFormSignature
    selection_descriptor: str
    selection_operands: tuple[tuple[str, float], ...]
    representative_names: tuple[str, ...]
    representative_source_identities: tuple[int, ...]
    secondary_metric_names: tuple[str, ...]
    size: int
    frame_rate: int
    sample_rate: int
    coefficient_atlas_size: int
    coefficient_atlas_frame_rate: int
    difference_magnification: float
    metric_figure_layout: MetricFigureLayout


class OutputFormArtifactArrival(NamedTuple):
    values: Arrival[dict[str, tuple[float | int, ...]]]
    layout: OutputFormArtifactLayout


def output_form_signature(
    *,
    temporal_axis_count: int,
    total_axis_count: int,
    channel_count: int,
    temporal_axis_names: tuple[str, ...],
    support_axis_names: tuple[str, ...],
    functional_name: str,
) -> OutputFormSignature:
    """Construct the declared signature from already-declared operands."""

    support_axis_count = total_axis_count - temporal_axis_count
    match (
        0 <= temporal_axis_count <= total_axis_count,
        len(temporal_axis_names) == temporal_axis_count,
        len(support_axis_names) == support_axis_count,
    ):
        case (True, True, True):
            pass
        case shape:
            raise TypeError(
                "output-form signature axis names disagree with "
                f"(T={temporal_axis_count}, R={total_axis_count}): {shape!r}"
            )
    return OutputFormSignature(
        temporal_axis_count=temporal_axis_count,
        support_axis_count=support_axis_count,
        channel_count=channel_count,
        temporal_axis_names=temporal_axis_names,
        support_axis_names=support_axis_names,
        functional_name=functional_name,
    )


def task_basis_selection_descriptor(
    selection: TaskBasisSelection,
) -> tuple[str, tuple[tuple[str, float], ...]]:
    """One opaque descriptor plus receipt operands for the active law."""

    epsilon, tail = selection_epsilon_and_tail(selection)
    match selection:
        case BasisRejectionPolicy(name=name):
            return (
                f"{name}_epsilon_{epsilon:g}_tail_{tail:g}",
                (
                    ("critical_epsilon", epsilon),
                    ("child_logit_tail_mass", tail),
                ),
            )
        case {"coefficient_row_budget": (int() | float()) as budget}:
            return (
                f"rejection_sampling_epsilon_{epsilon:g}"
                f"_budget_{int(budget):d}",
                (
                    ("critical_epsilon", epsilon),
                    ("coefficient_row_budget", float(budget)),
                ),
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis selection law {unsupported!r}"
            )


def artifact_prefix(representative_name: str, selection_descriptor: str) -> str:
    return f"{representative_name}_{selection_descriptor}"


def signed_difference_false_color(difference: torch.Tensor) -> torch.Tensor:
    """The one signed-error color law: positive red, magnitude green, negative blue."""

    return torch.stack(
        (
            difference.clamp_min(0.0).mean(-1),
            0.35 * difference.abs().mean(-1),
            (-difference).clamp_min(0.0).mean(-1),
        ),
        dim=-1,
    )


def target_amplitude_denominator(target: torch.Tensor) -> torch.Tensor:
    """The one amplitude law: maximum absolute target, clamped to float32 tiny."""

    return target.abs().amax().clamp_min(torch.finfo(torch.float32).tiny)


def rgb_channel_frames(field: torch.Tensor) -> torch.Tensor:
    """Map declared channel lanes to RGB by the signature's lane count."""

    match int(field.shape[-1]):
        case 3:
            return field
        case 1:
            return field.expand(*field.shape[:-1], 3)
        case unsupported:
            raise TypeError(
                "output-form RGB presentation requires one or three declared "
                f"channel lanes, received {unsupported!r}"
            )


def chromatic_range_beam_projection(values: torch.Tensor) -> torch.Tensor:
    """Project ``[slow, fast, elevation, azimuth, lane]`` to chromatic frames.

    The canonical ``T = 2`` presentation functional: orthonormal FFT over
    fast time and the support aperture, range bin of peak magnitude, phase
    mapped to a three-hue chroma scaled by the selected magnitude.
    """

    spectrum = torch.fft.fftshift(
        torch.fft.fftn(
            values.to(torch.float32),
            dim=(1, 2, 3),
            norm="ortho",
        ),
        dim=(1, 2, 3),
    ).mean(-1)
    magnitude = spectrum.abs()
    selected_range = magnitude.argmax(1, keepdim=True)
    selected = spectrum.gather(1, selected_range).squeeze(1)
    selected_magnitude = selected.abs()
    phase = torch.angle(selected)
    return selected_magnitude[..., None] * torch.stack(
        (
            0.5 + 0.5 * torch.cos(phase),
            0.5 + 0.5 * torch.cos(phase - 2.0 * math.pi / 3.0),
            0.5 + 0.5 * torch.cos(phase + 2.0 * math.pi / 3.0),
        ),
        dim=-1,
    )


def selected_packed_document_fields(
    values: torch.Tensor,
    document_offsets: torch.Tensor,
    domain_extents: torch.Tensor,
    channel_counts: torch.Tensor,
    selected_documents: Sequence[int],
) -> tuple[torch.Tensor, ...]:
    """Extract selected ragged documents, lane count owned by the relation."""

    fields = []
    for document in selected_documents:
        begin = int(document_offsets[document])
        end = int(document_offsets[document + 1])
        extents = tuple(int(value) for value in domain_extents[document])
        lane_count = int(channel_counts[document])
        fields.append(
            values[begin:end, :lane_count].reshape(*extents, lane_count)
        )
    return tuple(fields)


def target_reconstruction_difference_montage(
    target_frames: torch.Tensor,
    reconstruction_frames: torch.Tensor,
    *,
    size: int,
    difference_magnification: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The one three-panel montage law over ``[frame, height, width, 3]``."""

    signal_scale = target_amplitude_denominator(target_frames)
    difference_false_color = signed_difference_false_color(
        target_frames - reconstruction_frames
    )
    panels = torch.cat(
        (
            (target_frames / signal_scale).clamp(0.0, 1.0),
            (reconstruction_frames / signal_scale).clamp(0.0, 1.0),
            (
                difference_false_color
                * difference_magnification
                / signal_scale
            ).clamp(0.0, 1.0),
        )
    ).permute(0, 3, 1, 2)
    frame_count = target_frames.shape[0]
    target_panel, reconstruction_panel, difference_panel = panels.split(
        frame_count
    )
    panel_height = size // 3
    target_panel = torch_functional.interpolate(
        target_panel,
        size=(panel_height, size),
        mode="bilinear",
        align_corners=False,
    )
    reconstruction_panel = torch_functional.interpolate(
        reconstruction_panel,
        size=(panel_height, size),
        mode="bilinear",
        align_corners=False,
    )
    difference_panel = torch_functional.interpolate(
        difference_panel,
        size=(size - 2 * panel_height, size),
        mode="bilinear",
        align_corners=False,
    )
    montage = torch.cat(
        (target_panel, reconstruction_panel, difference_panel),
        dim=2,
    )
    return montage.permute(0, 2, 3, 1), signal_scale


def trajectory_metric_series(
    names: tuple[str, ...],
    coordinates: Sequence[float | int],
    columns: Sequence[float | int],
    *,
    x_label: str,
) -> tuple[MetricSeries, ...]:
    """One bounded line-series law shared by every temporal signature."""

    values = torch.tensor(columns, dtype=torch.float64).view(-1, len(names))
    x_values = tuple(float(value) for value in coordinates)
    return tuple(
        MetricSeries(
            title=name,
            x_label=x_label,
            x_values=x_values,
            center_values=tuple(
                float(value) for value in values[:, position].tolist()
            ),
            lower_values=None,
            upper_values=None,
        )
        for position, name in enumerate(names)
    )


def secondary_trajectory_metric_names(
    functional_name: str,
) -> tuple[str, str]:
    """Derive the secondary metric pair from the declared functional."""

    return (
        f"error_after_{functional_name}_mse",
        f"channel_histogram_kl_after_{functional_name}",
    )


def _presentation_functional_name(signature: OutputFormSignature) -> str:
    match signature.temporal_axis_count:
        case 2:
            return "chromatic_range_beam_projection"
        case _:
            return "source_form"


def _presentation_size_operands(
    signature: OutputFormSignature,
    configuration: Mapping[str, object],
) -> tuple[int, int, int]:
    """Resolve ``(size, frame_rate, sample_rate)`` for the declared branch."""

    match (signature.temporal_axis_count, signature.support_axis_count):
        case (0, 2):
            return int(configuration["image_size"]), 0, 0
        case (1, 0):
            return 0, 0, int(configuration["sample_rate"])
        case (1, 1 | 2) | (2, 2):
            return (
                int(configuration["video_size"]),
                int(configuration["video_frame_rate"]),
                0,
            )
        case unsupported:
            raise TypeError(
                f"undeclared output-form signature {unsupported!r}"
            )


def _bounded_rgb_rasters(
    fields: tuple[torch.Tensor, ...],
    *,
    size: int,
) -> torch.Tensor:
    """Resize selected ``[height, width, lane]`` documents on the device."""

    rasters = []
    for field in fields:
        raster = rgb_channel_frames(field).permute(2, 0, 1)
        rasters.append(
            torch_functional.interpolate(
                raster[None],
                size=(size, size),
                mode="bilinear",
                align_corners=False,
            )[0].permute(1, 2, 0)
        )
    return torch.stack(tuple(rasters))


def _raster_image_stream(
    target_fields: tuple[torch.Tensor, ...],
    reconstruction_fields: tuple[torch.Tensor, ...],
    *,
    size: int,
    difference_magnification: float,
) -> tuple[tuple[str, torch.Tensor], ...]:
    target_images = _bounded_rgb_rasters(target_fields, size=size)
    reconstruction_images = _bounded_rgb_rasters(
        reconstruction_fields,
        size=size,
    )
    difference_images = signed_difference_false_color(
        (target_images - reconstruction_images) * difference_magnification
    )
    return (
        (
            "target_form_images",
            target_images.permute(0, 3, 1, 2).clamp(0.0, 1.0),
        ),
        (
            "reconstruction_form_images",
            reconstruction_images.permute(0, 3, 1, 2).clamp(0.0, 1.0),
        ),
        (
            "difference_form_images",
            difference_images.permute(0, 3, 1, 2).clamp(0.0, 1.0),
        ),
    )


def _waveform_stream(
    target_fields: tuple[torch.Tensor, ...],
    reconstruction_fields: tuple[torch.Tensor, ...],
    device: torch.device,
) -> tuple[tuple[str, torch.Tensor], ...]:
    sample_counts = torch.tensor(
        tuple(int(field.shape[0]) for field in target_fields),
        dtype=torch.int64,
        device=device,
    )
    channel_counts = torch.tensor(
        tuple(int(field.shape[-1]) for field in target_fields),
        dtype=torch.int64,
        device=device,
    )
    return (
        ("target_sample_counts", sample_counts),
        ("target_channel_counts", channel_counts),
        (
            "target_waveforms",
            torch.cat(tuple(field.reshape(-1) for field in target_fields)),
        ),
        (
            "reconstruction_waveforms",
            torch.cat(
                tuple(field.reshape(-1) for field in reconstruction_fields)
            ),
        ),
    )


def _montage_presentation_frames(
    signature: OutputFormSignature,
    field: torch.Tensor,
) -> torch.Tensor:
    """Lower one selected document to ``[frame, height, width, 3]``."""

    match (signature.temporal_axis_count, signature.support_axis_count):
        case (1, 1):
            return rgb_channel_frames(field[:, None])
        case (1, 2):
            return rgb_channel_frames(field)
        case (2, 2):
            return chromatic_range_beam_projection(field)
        case unsupported:
            raise TypeError(
                f"undeclared montage signature {unsupported!r}"
            )


def _montage_stream(
    signature: OutputFormSignature,
    target_fields: tuple[torch.Tensor, ...],
    reconstruction_fields: tuple[torch.Tensor, ...],
    device: torch.device,
    *,
    size: int,
    difference_magnification: float,
) -> tuple[tuple[str, torch.Tensor], ...]:
    montages = []
    frame_counts = []
    amplitude_denominators = []
    for target_field, reconstruction_field in zip(
        target_fields,
        reconstruction_fields,
        strict=True,
    ):
        montage, amplitude_denominator = (
            target_reconstruction_difference_montage(
                _montage_presentation_frames(signature, target_field),
                _montage_presentation_frames(signature, reconstruction_field),
                size=size,
                difference_magnification=difference_magnification,
            )
        )
        montages.append(montage)
        frame_counts.append(montage.shape[0])
        amplitude_denominators.append(amplitude_denominator)
    return (
        (
            "frame_counts",
            torch.tensor(frame_counts, dtype=torch.int64, device=device),
        ),
        ("form_montages", torch.cat(tuple(montages))),
        (
            "form_amplitude_denominators",
            torch.stack(tuple(amplitude_denominators)),
        ),
    )


def _publish_output_form_artifacts(
    publisher,
    signature: OutputFormSignature,
    target_fields,
    reconstruction_values: torch.Tensor,
    target_rows,
    reconstruction_rows,
    complete_layout,
    task_relation,
    secondary_relation,
    *,
    selection: TaskBasisSelection,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
) -> OutputFormArtifactArrival | None:
    device = target_fields.values.device
    selection_descriptor, selection_operands = task_basis_selection_descriptor(
        selection
    )
    size, frame_rate, sample_rate = _presentation_size_operands(
        signature,
        configuration,
    )
    difference_magnification = float(configuration["difference_magnification"])
    coefficient_atlas_size = int(configuration["coefficient_atlas_size"])
    coefficient_atlas_frame_rate = int(
        configuration["coefficient_atlas_frame_rate"]
    )
    selected_documents = representative_document_ordinals(
        tuple(int(value) for value in target_fields.source_identities),
        representative_source_identities,
    )
    document_relation = task_metric_table(task_relation, "document")
    selected = torch.tensor(
        selected_documents,
        dtype=torch.int64,
        device=document_relation.axis_coordinates.device,
    )
    selected_source_identities = document_relation.axis_coordinates[
        selected,
        0,
    ]
    selected_target_fields = selected_packed_document_fields(
        target_fields.values,
        target_fields.document_offsets,
        target_fields.domain_extents,
        target_fields.channel_counts,
        selected_documents,
    )
    selected_reconstruction_fields = selected_packed_document_fields(
        reconstruction_values,
        target_fields.document_offsets,
        target_fields.domain_extents,
        target_fields.channel_counts,
        selected_documents,
    )
    stream: list[tuple[str, torch.Tensor]] = [
        ("representative_document_indices", selected),
    ]
    match (signature.temporal_axis_count, signature.support_axis_count):
        case (0, 2):
            stream.extend(
                _raster_image_stream(
                    selected_target_fields,
                    selected_reconstruction_fields,
                    size=size,
                    difference_magnification=difference_magnification,
                )
            )
        case (1, 0):
            stream.extend(
                _waveform_stream(
                    selected_target_fields,
                    selected_reconstruction_fields,
                    device,
                )
            )
        case (1, 1 | 2) | (2, 2):
            stream.extend(
                _montage_stream(
                    signature,
                    selected_target_fields,
                    selected_reconstruction_fields,
                    device,
                    size=size,
                    difference_magnification=difference_magnification,
                )
            )
        case unsupported:
            raise TypeError(
                f"undeclared output-form signature {unsupported!r}"
            )
    match signature.temporal_axis_count:
        case 0:
            secondary_metric_names: tuple[str, ...] = ()
        case _:
            secondary_metric_names = secondary_trajectory_metric_names(
                signature.functional_name
            )
            metric_counts, metric_coordinates, metric_columns = (
                selected_metric_rows(
                    secondary_relation,
                    "secondary_field_time",
                    selected_source_identities,
                    secondary_metric_names,
                )
            )
            match signature.temporal_axis_count >= 2:
                case True:
                    metric_counts, metric_coordinates, metric_columns = (
                        mean_metric_rows_over_trailing_coordinates(
                            metric_counts,
                            metric_coordinates,
                            metric_columns,
                        )
                    )
                case False:
                    pass
            stream.extend(
                (
                    ("secondary_metric_counts", metric_counts),
                    ("secondary_metric_coordinates", metric_coordinates),
                    ("secondary_metric_columns", metric_columns),
                )
            )
    stream.append(
        (
            "coefficient_difference_atlases",
            coefficient_difference_atlases(
                target_rows,
                reconstruction_rows,
                complete_layout,
                selected_documents,
                size=coefficient_atlas_size,
                magnification=difference_magnification,
            ),
        )
    )
    arrival = publisher.publish(tuple(stream))
    match arrival:
        case None:
            return None
        case _:
            return OutputFormArtifactArrival(
                values=arrival,
                layout=OutputFormArtifactLayout(
                    signature=signature,
                    selection_descriptor=selection_descriptor,
                    selection_operands=selection_operands,
                    representative_names=tuple(
                        f"source_identity_{value}"
                        for value in representative_source_identities
                    ),
                    representative_source_identities=tuple(
                        int(value)
                        for value in representative_source_identities
                    ),
                    secondary_metric_names=secondary_metric_names,
                    size=size,
                    frame_rate=frame_rate,
                    sample_rate=sample_rate,
                    coefficient_atlas_size=coefficient_atlas_size,
                    coefficient_atlas_frame_rate=coefficient_atlas_frame_rate,
                    difference_magnification=difference_magnification,
                    metric_figure_layout=metric_figure_layout_from_mapping(
                        configuration["metric_figures"]
                    ),
                ),
            )


def publish_output_form_artifacts(
    device: torch.device,
    *args,
    **kwargs,
) -> OutputFormArtifactArrival | None:
    publisher = CudaNamedTensorArrivalPublisher(device, torch.float32)
    return _publish_output_form_artifacts(publisher, *args, **kwargs)


def _write_rgb_plane(
    output_path: Path,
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
    Image.fromarray(pixels, mode="RGB").save(output_path)


def _write_waveform(
    output_path: Path,
    values: Sequence[float | int],
    *,
    channel_count: int,
    sample_rate: int,
) -> None:
    pcm = (
        torch.tensor(values, dtype=torch.float32)
        .view(-1, channel_count)
        .clamp(-1.0, 1.0)
        .mul(32767.0)
        .round()
        .to(torch.int16)
        .numpy()
        .tobytes()
    )
    with wave.open(str(output_path), "wb") as output:
        output.setnchannels(channel_count)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm)


class _RepresentativeCursors(NamedTuple):
    """Ragged read positions advanced once per representative."""

    form: int
    metric: int


def _consume_raster_images(
    values: Mapping[str, Sequence[float | int]],
    layout: OutputFormArtifactLayout,
    output: Path,
    position: int,
    prefix: str,
) -> tuple[dict[str, object], int]:
    scalar_count = 3 * layout.size * layout.size
    begin = position * scalar_count
    end = begin + scalar_count
    functional = layout.signature.functional_name
    image_paths = {}
    for variant, name in (
        ("target", "target_form_images"),
        ("reconstruction", "reconstruction_form_images"),
        ("difference", "difference_form_images"),
    ):
        output_path = output / f"{prefix}_{functional}_{variant}.png"
        _write_rgb_plane(
            output_path,
            values[name][begin:end],
            size=layout.size,
        )
        image_paths[variant] = repository_reference(output_path)
    return {"source_form_images": image_paths}, 0


def _consume_waveforms(
    values: Mapping[str, Sequence[float | int]],
    layout: OutputFormArtifactLayout,
    output: Path,
    position: int,
    prefix: str,
    form_cursor: int,
) -> tuple[dict[str, object], int]:
    sample_count = int(values["target_sample_counts"][position])
    channel_count = int(values["target_channel_counts"][position])
    scalar_count = sample_count * channel_count
    begin = form_cursor
    end = form_cursor + scalar_count
    functional = layout.signature.functional_name
    target_path = output / f"{prefix}_{functional}_target.wav"
    reconstruction_path = output / f"{prefix}_{functional}_reconstruction.wav"
    _write_waveform(
        target_path,
        values["target_waveforms"][begin:end],
        channel_count=channel_count,
        sample_rate=layout.sample_rate,
    )
    _write_waveform(
        reconstruction_path,
        values["reconstruction_waveforms"][begin:end],
        channel_count=channel_count,
        sample_rate=layout.sample_rate,
    )
    return (
        {
            "target_audio": repository_reference(target_path),
            "reconstruction_audio": repository_reference(reconstruction_path),
            "sample_count": sample_count,
            "channel_count": channel_count,
            "sample_rate": layout.sample_rate,
        },
        scalar_count,
    )


def _consume_montage_video(
    values: Mapping[str, Sequence[float | int]],
    layout: OutputFormArtifactLayout,
    output: Path,
    position: int,
    prefix: str,
    form_cursor: int,
) -> tuple[dict[str, object], int]:
    frame_count = int(values["frame_counts"][position])
    frame_scalar_count = 3 * layout.size**2
    begin = form_cursor * frame_scalar_count
    end = begin + frame_count * frame_scalar_count
    functional = layout.signature.functional_name
    video_path = (
        output / f"{prefix}_{functional}_reconstruction_montage.mp4"
    )
    write_rgb_video(
        video_path,
        torch.tensor(
            values["form_montages"][begin:end],
            dtype=torch.float32,
        ).view(frame_count, layout.size, layout.size, 3),
        rate=layout.frame_rate,
    )
    return (
        {
            "reconstruction_video": repository_reference(video_path),
            "video_layout": (
                "target_top_reconstruction_middle_"
                "false_color_difference_bottom"
            ),
            "video_amplitude_denominator": float(
                values["form_amplitude_denominators"][position]
            ),
        },
        frame_count,
    )


def _secondary_metric_x(
    layout: OutputFormArtifactLayout,
    coordinates: Sequence[float | int],
) -> tuple[str, tuple[float, ...]]:
    signature = layout.signature
    match (signature.temporal_axis_count, signature.support_axis_count):
        case (1, 0):
            return "seconds", tuple(
                float(value) / layout.sample_rate for value in coordinates
            )
        case _:
            return signature.temporal_axis_names[0], tuple(
                float(value) for value in coordinates
            )


def _consume_secondary_trajectory(
    values: Mapping[str, Sequence[float | int]],
    layout: OutputFormArtifactLayout,
    output: Path,
    position: int,
    prefix: str,
    metric_cursor: int,
) -> tuple[dict[str, object], int]:
    metric_count = int(values["secondary_metric_counts"][position])
    metric_width = len(layout.secondary_metric_names)
    metric_begin = metric_cursor * metric_width
    metric_end = metric_begin + metric_count * metric_width
    x_label, x_values = _secondary_metric_x(
        layout,
        values["secondary_metric_coordinates"][
            metric_cursor : metric_cursor + metric_count
        ],
    )
    series = trajectory_metric_series(
        layout.secondary_metric_names,
        x_values,
        values["secondary_metric_columns"][metric_begin:metric_end],
        x_label=x_label,
    )
    functional = layout.signature.functional_name
    metric_path = (
        output / f"{prefix}_{functional}_secondary_metrics_vs_{x_label}.png"
    )
    write_metric_grid(
        metric_path,
        series,
        layout.metric_figure_layout,
        heading=(
            f"Secondary metrics after {functional} | "
            f"{layout.selection_descriptor}"
        ),
    )
    record: dict[str, object] = {
        "secondary_metric_trajectory": repository_reference(metric_path),
    }
    match layout.signature.temporal_axis_count >= 2:
        case True:
            record["secondary_metric_reduction"] = (
                "arithmetic_mean_over_trailing_temporal_coordinates_v1"
            )
        case False:
            pass
    return record, metric_count


def _consume_coefficient_atlas(
    values: Mapping[str, Sequence[float | int]],
    layout: OutputFormArtifactLayout,
    output: Path,
    position: int,
    prefix: str,
) -> dict[str, object]:
    atlas_size = layout.coefficient_atlas_size
    scalar_count = 3 * atlas_size * atlas_size
    begin = position * scalar_count
    end = begin + scalar_count
    functional = layout.signature.functional_name
    atlas_path = (
        output
        / f"{prefix}_{functional}_coefficient_false_color_difference.mp4"
    )
    write_rgb_video(
        atlas_path,
        torch.tensor(
            values["coefficient_difference_atlases"][begin:end],
            dtype=torch.float32,
        )
        .view(3, atlas_size, atlas_size)
        .permute(1, 2, 0)[None]
        .clamp(0.0, 1.0),
        rate=layout.coefficient_atlas_frame_rate,
    )
    return {
        "coefficient_false_color_difference_video": repository_reference(
            atlas_path
        ),
    }


def consume_output_form_artifacts(
    arrival: OutputFormArtifactArrival,
    output_directory: str | Path,
) -> dict[str, object]:
    """Render the declared-branch terminals and assemble the receipt."""

    values = arrival.values.wait_consume(retain_arrived_values)
    layout = arrival.layout
    signature = layout.signature
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    cursors = _RepresentativeCursors(form=0, metric=0)
    records = []
    for position, name in enumerate(layout.representative_names):
        prefix = artifact_prefix(name, layout.selection_descriptor)
        match (signature.temporal_axis_count, signature.support_axis_count):
            case (0, 2):
                form_record, form_advance = _consume_raster_images(
                    values,
                    layout,
                    output,
                    position,
                    prefix,
                )
            case (1, 0):
                form_record, form_advance = _consume_waveforms(
                    values,
                    layout,
                    output,
                    position,
                    prefix,
                    cursors.form,
                )
            case (1, 1 | 2) | (2, 2):
                form_record, form_advance = _consume_montage_video(
                    values,
                    layout,
                    output,
                    position,
                    prefix,
                    cursors.form,
                )
            case unsupported:
                raise TypeError(
                    f"undeclared output-form signature {unsupported!r}"
                )
        match layout.secondary_metric_names:
            case ():
                metric_record: dict[str, object] = {}
                metric_advance = 0
            case _:
                metric_record, metric_advance = _consume_secondary_trajectory(
                    values,
                    layout,
                    output,
                    position,
                    prefix,
                    cursors.metric,
                )
        records.append(
            {
                "case": "output_form_representative_v1",
                "representative": name,
                "source_identity": layout.representative_source_identities[
                    position
                ],
                "document_index": int(
                    values["representative_document_indices"][position]
                ),
                **form_record,
                **metric_record,
                **_consume_coefficient_atlas(
                    values,
                    layout,
                    output,
                    position,
                    prefix,
                ),
            }
        )
        cursors = _RepresentativeCursors(
            form=cursors.form + form_advance,
            metric=cursors.metric + metric_advance,
        )
    return {
        "case": "output_form_artifacts_v1",
        "signature": {
            "temporal_axis_count": signature.temporal_axis_count,
            "support_axis_count": signature.support_axis_count,
            "channel_count": signature.channel_count,
            "temporal_axis_names": list(signature.temporal_axis_names),
            "support_axis_names": list(signature.support_axis_names),
            "functional_name": signature.functional_name,
        },
        "policy": layout.selection_descriptor,
        "selection_operands": {
            name: value for name, value in layout.selection_operands
        },
        "difference_magnification": layout.difference_magnification,
        "form_difference_law": (
            "magnified_signed_mean_channel_error_positive_abs_negative_v1"
        ),
        "amplitude_denominator_law": (
            "maximum_absolute_target_"
            f"{_presentation_functional_name(signature)}"
            "_amplitude_clamped_to_float32_tiny_v1"
        ),
        "coefficient_difference_law": (
            "population_sigma_normalized_lexicographic_union_difference_v1"
        ),
        "representatives": records,
    }


__all__ = [
    "OutputFormArtifactArrival",
    "OutputFormArtifactLayout",
    "OutputFormSignature",
    "artifact_prefix",
    "chromatic_range_beam_projection",
    "consume_output_form_artifacts",
    "output_form_signature",
    "publish_output_form_artifacts",
    "rgb_channel_frames",
    "secondary_trajectory_metric_names",
    "selected_packed_document_fields",
    "signed_difference_false_color",
    "target_amplitude_denominator",
    "target_reconstruction_difference_montage",
    "task_basis_selection_descriptor",
    "trajectory_metric_series",
]
