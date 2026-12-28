"""Shared format constants, selection helpers, video/figure rendering, and source-form presentation."""


from __future__ import annotations


from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import subprocess
from typing import NamedTuple
import wave

from PIL import Image, ImageDraw
import torch
import torch.nn.functional as torch_functional

from codec.metrics import (
    RGB_HISTOGRAM_BIN_COUNT,
    rgb_histogram_probabilities,
)
from codec.runtime import (
    CudaNamedTensorArrivalPublisher,
    NamedTensorArrival,
    consume_named_tensor_arrival,
)
from src.artifact_publication import atomic_path_publication, publish_file_atomic
from src.data.dataset_service import cpu_tensor_byte_view
from src.data.header import Selection
from src.literal_numeric import literal_integer


# --- task_basis_formats ---

class DifferenceColor(NamedTuple):
    """Exact shared signed-RGB difference presentation."""

    gain: float
    lane_reduction: str
    signed_rgb: tuple[str, str, str]
    clamp: tuple[float, float]
    denominator_law: str


IMAGE_DIFFERENCE_COLOR = DifferenceColor(
    gain=4.0,
    lane_reduction="mean",
    signed_rgb=("positive", "absolute", "negative"),
    clamp=(0.0, 1.0),
    denominator_law="unit",
)
TEMPORAL_DIFFERENCE_COLOR = IMAGE_DIFFERENCE_COLOR._replace(
    denominator_law="target_linf_clamped_float32_tiny",
)

TASK_BASIS_CHECKPOINT_FORMAT = (
    "sit_task_basis_training_v22_named_complete_row_pdf_budget_"
    "fp32_master_wallclock_population_rms_packed_ragged_320_640"
)
TASK_BASIS_MODEL_STATE_SCOPE = "complete_task_basis_autoencoder"
TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT = (
    "sit_task_basis_production_autoembedding_v1_fp32_master_population_rms"
)
TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE = (
    "production_coarsest_refined_coefficient_affine_pair"
)
TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT = (
    "sit_task_basis_production_autoembedding_telemetry_v1"
)
TASK_BASIS_EVALUATION_FORMAT = (
    "sit_task_basis_evaluation_v26_pdf_budget_"
    "model_reconstruction_mse_histogram_kl"
)
TASK_BASIS_EVALUATION_SERIES_FORMAT = (
    "sit_task_basis_evaluation_series_v26_pdf_budget_"
    "model_reconstruction_mse_histogram_kl"
)
TASK_BASIS_TRAINING_TRAJECTORY_FORMAT = (
    "task_basis_training_trajectory_v30_pdf_budget_"
    "documents_loss_mse_histogram_kl"
)
TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT = (
    "source_selected_presentation_artifacts_v6_literal_source_case_pdf_budget"
)
TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT = (
    "task_basis_training_telemetry_record_v5_documents_loss_derivative"
)
TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT = (
    "task_basis_training_telemetry_relation_v5_documents_loss_derivative"
)


# --- task_basis_presentation ---

def selection_from_value(
    values: object,
) -> Selection:
    from codec.experiment import budget_from_value, pdf_from_value

    match values:
        case {
            "pdf": pdf,
            "budget": budget,
            **remaining,
        }:
            match tuple(remaining):
                case ():
                    return Selection(
                        pdf=pdf_from_value(pdf, "configuration"),
                        budget=budget_from_value(
                            budget,
                            "configuration",
                        ),
                    )
                case unsupported:
                    raise TypeError(
                        "coefficient-row selection has fields beyond its "
                        f"PDF and budget: {unsupported!r}"
                    )
        case malformed:
            raise TypeError(
                f"unsupported coefficient-row selection {malformed!r}"
            )


def task_basis_member_presentation(
    presentation: Mapping[str, object],
    member_name: str,
) -> Mapping[str, object]:
    match presentation:
        case {"members": Mapping(), **common}:
            member = task_basis_member(presentation, member_name)
            overlap = common.keys() & member.keys()
            if overlap:
                raise ValueError(
                    f"presentation member {member_name!r} overlaps common "
                    f"keys: {sorted(overlap)!r}"
                )
            return dict(common) | dict(member)
        case malformed:
            raise TypeError(
                f"unsupported presentation configuration {malformed!r}"
            )


def task_basis_member(
    values: object,
    member_name: str,
) -> Mapping[str, object]:
    """Select one named mapping without interpreting its consumer schema."""

    match values:
        case {"members": Mapping() as members}:
            match members[member_name]:
                case Mapping() as member:
                    return member
                case malformed:
                    raise TypeError(
                        f"unsupported configured member {member_name!r}: "
                        f"{malformed!r}"
                    )
        case malformed:
            raise TypeError(
                f"unsupported member configuration {malformed!r}"
            )


def task_basis_presentation_source_identities(
    presentation: Mapping[str, object],
    selection: Selection,
) -> tuple[int, ...]:
    matching_cases = []
    for values in presentation["cases"]:
        match values:
            case {
                "selection": Mapping() as selection_values,
                "source_identities": list() as source_identities,
                **remaining,
            } if not remaining:
                retained = selection_from_value(
                    selection_values,
                )
                match retained == selection:
                    case True:
                        matching_cases.append(
                            tuple(
                                literal_integer(
                                    value,
                                    "presentation source identity",
                                )
                                for value in source_identities
                            )
                        )
                    case False:
                        pass
            case malformed:
                raise TypeError(
                    f"unsupported presentation case {malformed!r}"
                )
    match matching_cases:
        case [identities] if len(set(identities)) == len(identities):
            return identities
        case malformed:
            raise ValueError(
                "presentation selection must match exactly one case with "
                f"unique source identities: {malformed!r}"
            )


def task_basis_selection_for_step(
    training: Mapping[str, object],
    step: int,
) -> tuple[Selection, int]:
    """Return the policy configuration and separate operational replay seed."""

    match training:
        case {
            "coefficient_selection": Mapping() as values,
            "coefficient_selection_replay_seed": replay_seed,
        }:
            return (
                selection_from_value(values),
                literal_integer(
                    replay_seed,
                    "coefficient selection replay seed",
                )
                + step,
            )
        case malformed:
            raise TypeError(
                f"training coefficient selection is absent: {malformed!r}"
            )


# --- video_export ---

def _rgb_u8_byte_view(rgb: torch.Tensor):
    pixels = rgb.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).contiguous()
    return cpu_tensor_byte_view(pixels)


class _VideoSink:
    """Write an ordered square RGB relation to H.264."""

    def __init__(self, path: Path, size: int, rate: int = 24) -> None:
        self.size = size
        self._child = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{size}x{size}",
                "-r",
                str(rate),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write_frame(self, frame: torch.Tensor) -> None:
        rgb = frame.reshape(self.size, self.size, 3)
        self._child.stdin.write(_rgb_u8_byte_view(rgb).view)

    def close(self, *, abort: bool = False) -> None:
        try:
            self._child.stdin.close()
        except OSError:
            if not abort:
                raise
        if abort and self._child.poll() is None:
            self._child.terminate()
        returncode = self._child.wait()
        if not abort:
            match returncode:
                case 0:
                    pass
                case _:
                    raise subprocess.CalledProcessError(
                        returncode,
                        self._child.args,
                    )


def write_rgb_video(
    path: str | Path,
    frames: torch.Tensor,
    *,
    rate: int,
) -> None:
    """Write host-resident ``[T,H,W,3]`` selected artifact frames."""

    with atomic_path_publication(path) as pending:
        sink = _VideoSink(pending, int(frames.shape[1]), rate)
        completed = False
        try:
            for frame in frames:
                sink.write_frame(frame)
            completed = True
        finally:
            sink.close(abort=not completed)


# --- metric_figure_rendering ---

class MetricFigureLayout(NamedTuple):
    columns: int
    rows: int
    panel_width: int
    panel_height: int


class MetricSeries(NamedTuple):
    title: str
    x_label: str
    x_values: tuple[float, ...]
    center_values: tuple[float, ...]
    lower_values: tuple[float, ...] | None
    upper_values: tuple[float, ...] | None


def metric_figure_layout_from_mapping(
    values: Mapping[str, object],
) -> MetricFigureLayout:
    match values:
        case {
            "columns": int() as columns,
            "rows": int() as rows,
            "panel_width": int() as panel_width,
            "panel_height": int() as panel_height,
        }:
            return MetricFigureLayout(
                columns,
                rows,
                panel_width,
                panel_height,
            )
        case malformed:
            raise TypeError(f"unsupported metric figure layout {malformed!r}")


def _finite_values(series: MetricSeries) -> tuple[float, ...]:
    finite = []
    for values in (
        series.center_values,
        series.lower_values,
        series.upper_values,
    ):
        match values:
            case None:
                pass
            case _:
                for value in values:
                    match math.isfinite(value):
                        case True:
                            finite.append(value)
                        case False:
                            pass
    match finite:
        case []:
            return (0.0, 1.0)
        case _:
            return tuple(finite)


def _series_bounds(series: MetricSeries) -> tuple[float, float, float, float]:
    finite = _finite_values(series)
    x_minimum = min(series.x_values)
    x_maximum = max(series.x_values)
    y_minimum = min(finite)
    y_maximum = max(finite)
    return (
        x_minimum,
        x_maximum,
        y_minimum,
        y_maximum,
    )


def _series_points(
    x_values: Sequence[float],
    y_values: Sequence[float],
    bounds: tuple[float, float, float, float],
    panel_origin: tuple[int, int],
    panel_size: tuple[int, int],
) -> tuple[tuple[float, float], ...]:
    x_minimum, x_maximum, y_minimum, y_maximum = bounds
    origin_x, origin_y = panel_origin
    width, height = panel_size
    x_span = max(x_maximum - x_minimum, 1.0e-12)
    y_span = max(y_maximum - y_minimum, 1.0e-12)
    points = []
    for x, y in zip(x_values, y_values):
        match math.isfinite(y):
            case True:
                points.append(
                    (
                        origin_x
                        + 42
                        + (x - x_minimum) * (width - 62) / x_span,
                        origin_y
                        + height
                        - 32
                        - (y - y_minimum) * (height - 72) / y_span,
                    )
                )
            case False:
                pass
    return tuple(points)


def _draw_metric_panel(
    draw: ImageDraw.ImageDraw,
    series: MetricSeries,
    panel_origin: tuple[int, int],
    panel_size: tuple[int, int],
    *,
    terminal_index: int | None,
) -> None:
    bounds = _series_bounds(series)
    center = _series_points(
        series.x_values,
        series.center_values,
        bounds,
        panel_origin,
        panel_size,
    )
    match (series.lower_values, series.upper_values):
        case (tuple() as lower_values, tuple() as upper_values):
            lower = _series_points(
                series.x_values,
                lower_values,
                bounds,
                panel_origin,
                panel_size,
            )
            upper = _series_points(
                series.x_values,
                upper_values,
                bounds,
                panel_origin,
                panel_size,
            )
            polygon = (*upper, *reversed(lower))
            match len(polygon) >= 4:
                case True:
                    draw.polygon(polygon, fill=(42, 72, 96))
                case False:
                    pass
        case (None, None):
            pass
        case values:
            raise TypeError(f"incomplete metric interval {values!r}")
    match len(center) > 1:
        case True:
            draw.line(center, fill=(100, 190, 255), width=3)
        case False:
            pass
    for coordinate in center:
        draw.ellipse(
            (
                coordinate[0] - 2,
                coordinate[1] - 2,
                coordinate[0] + 2,
                coordinate[1] + 2,
            ),
            fill=(230, 245, 255),
        )
    match terminal_index:
        case None:
            pass
        case int() as index:
            match index > 0:
                case True:
                    draw.line(
                        center[: index + 1],
                        fill=(255, 180, 70),
                        width=4,
                    )
                case False:
                    pass
            cursor_x = center[index][0]
            draw.line(
                (
                    (cursor_x, panel_origin[1] + 24),
                    (cursor_x, panel_origin[1] + panel_size[1] - 26),
                ),
                fill=(255, 180, 70),
                width=2,
            )
    draw.text(
        (panel_origin[0] + 12, panel_origin[1] + 8),
        series.title,
        fill=(240, 240, 240),
    )
    x_minimum, x_maximum, y_minimum, y_maximum = bounds
    draw.text(
        (panel_origin[0] + 12, panel_origin[1] + panel_size[1] - 20),
        (
            f"{series.x_label} {x_minimum:.5g}..{x_maximum:.5g}; "
            f"value {y_minimum:.5g}..{y_maximum:.5g}"
        ),
        fill=(180, 180, 180),
    )


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    points: tuple[tuple[float, float], ...],
    fill: tuple[int, int, int],
    *,
    width: int = 2,
) -> None:
    for position in range(0, len(points) - 1, 2):
        draw.line((points[position], points[position + 1]), fill=fill, width=width)


def write_png_atomic(path: str | Path, image: Image.Image) -> Path:
    output = Path(path)
    publish_file_atomic(
        output,
        lambda stream: image.save(stream, format="PNG"),
    )
    return output


def write_paired_line_figure(
    path: str | Path,
    series: Sequence[
        tuple[
            Sequence[float | int],
            Sequence[float | int],
            tuple[int, int, int],
        ]
    ],
    *,
    heading: str,
    size: tuple[int, int] = (640, 360),
    margins: tuple[int, int, int, int] = (48, 30, 20, 40),
) -> Path:
    """Render solid reference and dashed comparison lines on one shared panel."""

    width, height = size
    left_margin, top_margin, right_margin, bottom_margin = margins
    left, top = left_margin, top_margin
    right, bottom = width - right_margin, height - bottom_margin
    image = Image.new("RGB", (width, height), (14, 14, 18))
    draw = ImageDraw.Draw(image)
    draw.line(((left, top), (left, bottom), (right, bottom)), fill=(190, 190, 190))
    draw.text((left, 8), heading, fill=(240, 240, 240))
    maximum = max(
        (
            float(value)
            for solid, dashed, _ in series
            for value in (*solid, *dashed)
        ),
        default=0.0,
    )
    maximum = max(maximum, 1.0e-12)
    for solid, dashed, color in series:
        count = max(len(solid) - 1, 1)

        def _paired_points(
            values: Sequence[float | int],
        ) -> tuple[tuple[float, float], ...]:
            return tuple(
                (
                    left + index * (right - left) / count,
                    bottom - float(value) * (bottom - top) / maximum,
                )
                for index, value in enumerate(values)
            )

        draw.line(_paired_points(solid), fill=color, width=3)
        draw_dashed_line(draw, _paired_points(dashed), color)
    return write_png_atomic(path, image)


def write_metric_grid(
    path: str | Path,
    series: Sequence[MetricSeries],
    layout: MetricFigureLayout,
    *,
    heading: str,
) -> Path:
    output = Path(path)
    width = layout.columns * layout.panel_width
    height = 42 + layout.rows * layout.panel_height
    image = Image.new("RGB", (width, height), (14, 14, 18))
    draw = ImageDraw.Draw(image)
    draw.text((12, 12), heading, fill=(255, 255, 255))
    for index, item in enumerate(series):
        row, column = divmod(index, layout.columns)
        _draw_metric_panel(
            draw,
            item,
            (column * layout.panel_width, 42 + row * layout.panel_height),
            (layout.panel_width, layout.panel_height),
            terminal_index=None,
        )
    return write_png_atomic(output, image)


# --- document_presentation ---

class SourceFormArtifactIdentity(NamedTuple):
    """Common identity of one explicitly selected representative artifact."""

    source_case: str
    source_form_functional: str
    presentation_functional: str
    selection: Selection
    selection_replay_seed: int
    representative_source_identities: tuple[int, ...]


class SourceFormImagePresentation(NamedTuple):
    """Exact raster presentation operands; no inactive media fields."""

    maximum_display_side: int
    difference_color: DifferenceColor


class SourceFormVideoPresentation(NamedTuple):
    """Exact time-native video presentation operands."""

    size: int
    frame_rate: int
    difference_color: DifferenceColor


class SourceFormAudioPresentation(NamedTuple):
    """Exact waveform and difference-video presentation operands."""

    sample_rate: int
    difference_video_frame_count: int
    difference_video_size: int
    difference_video_frame_rate: int
    difference_color: DifferenceColor


SourceFormPresentation = (
    SourceFormImagePresentation
    | SourceFormVideoPresentation
    | SourceFormAudioPresentation
)


class SourceFormArtifactArrival(NamedTuple):
    values: NamedTensorArrival
    identity: SourceFormArtifactIdentity
    presentation: SourceFormPresentation


def task_basis_selection_descriptor(
    selection: Selection,
    selection_replay_seed: int,
) -> str:
    """One path-safe descriptor for the active selection execution."""

    from codec.experiment import budget_descriptor, pdf_descriptor

    pdf_name = pdf_descriptor(selection.pdf)
    return (
        f"{pdf_name}_"
        f"{budget_descriptor(selection.budget)}_"
        f"replay_{selection_replay_seed:d}"
    )


def _difference_color(
    color: DifferenceColor,
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    denominator: torch.Tensor | float,
) -> torch.Tensor:
    """Render the exact shared signed-RGB difference law."""

    match color:
        case DifferenceColor(
            gain=gain,
            lane_reduction="mean",
            signed_rgb=("positive", "absolute", "negative"),
            clamp=(lower, upper),
            denominator_law=(
                "unit" | "target_linf_clamped_float32_tiny"
            ),
        ):
            pass
        case unsupported:
            raise TypeError(f"unsupported difference color {unsupported!r}")
    difference = (target - reconstruction) * gain / denominator
    return torch.stack(
        (
            difference.clamp_min(0.0).mean(-1),
            difference.abs().mean(-1),
            (-difference).clamp_min(0.0).mean(-1),
        ),
        dim=-1,
    ).clamp(lower, upper)


def target_amplitude_denominator(target: torch.Tensor) -> torch.Tensor:
    """Maximum absolute target amplitude, clamped to float32 tiny."""

    return target.abs().amax().clamp_min(torch.finfo(torch.float32).tiny)


def _bounded_rgb_raster(
    field: torch.Tensor,
    *,
    maximum_display_side: int,
) -> torch.Tensor:
    """Bound one terminal raster without changing its native aspect ratio."""

    height, width, _ = field.shape
    longest = max(height, width)
    match longest > maximum_display_side:
        case True:
            display_height = max(
                1,
                round(height * maximum_display_side / longest),
            )
            display_width = max(
                1,
                round(width * maximum_display_side / longest),
            )
        case False:
            display_height, display_width = height, width
    raster = field.permute(2, 0, 1)
    match (display_height, display_width) == (height, width):
        case True:
            return raster
        case False:
            return torch_functional.interpolate(
                raster[None],
                size=(display_height, display_width),
                mode="bilinear",
                align_corners=False,
            )[0]


def source_form_image_stream(
    target_fields: tuple[torch.Tensor, ...],
    reconstruction_fields: tuple[torch.Tensor, ...],
    presentation: SourceFormImagePresentation,
) -> tuple[tuple[str, torch.Tensor], ...]:
    """Pack rectangular terminal pages and native-field RGB histograms."""

    maximum_display_side, difference_color = presentation
    target_images = tuple(
        _bounded_rgb_raster(
            field,
            maximum_display_side=maximum_display_side,
        )
        for field in target_fields
    )
    reconstruction_images = tuple(
        _bounded_rgb_raster(
            field,
            maximum_display_side=maximum_display_side,
        )
        for field in reconstruction_fields
    )
    difference_images = tuple(
        _difference_color(
            difference_color,
            target.permute(1, 2, 0),
            reconstruction.permute(1, 2, 0),
            1.0,
        ).permute(2, 0, 1)
        for target, reconstruction in zip(
            target_images,
            reconstruction_images,
            strict=True,
        )
    )
    device = target_images[0].device
    image_shapes = torch.tensor(
        tuple((image.shape[1], image.shape[2]) for image in target_images),
        dtype=torch.int64,
        device=device,
    )
    native_shapes = torch.tensor(
        tuple((field.shape[0], field.shape[1]) for field in target_fields),
        dtype=torch.int64,
        device=device,
    )
    scalar_counts = image_shapes.prod(1) * 3
    scalar_offsets = torch.cat(
        (
            scalar_counts.new_zeros((1,)),
            scalar_counts.cumsum(0),
        )
    )
    return (
        ("source_form_image_native_shapes", native_shapes),
        ("source_form_image_display_shapes", image_shapes),
        ("source_form_image_scalar_offsets", scalar_offsets),
        (
            "target_source_form_images",
            torch.cat(tuple(image.reshape(-1) for image in target_images)).clamp(
                0.0,
                1.0,
            ),
        ),
        (
            "reconstruction_source_form_images",
            torch.cat(
                tuple(image.reshape(-1) for image in reconstruction_images)
            ).clamp(0.0, 1.0),
        ),
        (
            "difference_source_form_images",
            torch.cat(
                tuple(image.reshape(-1) for image in difference_images)
            ).clamp(0.0, 1.0),
        ),
        (
            "rgb_histogram_bin_count",
            torch.tensor(
                [RGB_HISTOGRAM_BIN_COUNT],
                dtype=torch.int64,
                device=device,
            ),
        ),
        (
            "target_rgb_histogram_probability",
            rgb_histogram_probabilities(target_fields),
        ),
        (
            "reconstruction_rgb_histogram_probability",
            rgb_histogram_probabilities(reconstruction_fields),
        ),
    )


def _bounded_source_form_video(
    frames: torch.Tensor,
    *,
    size: int,
) -> torch.Tensor:
    return torch_functional.interpolate(
        frames.permute(0, 3, 1, 2),
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1)


def source_form_video_stream(
    target_frame_documents: tuple[torch.Tensor, ...],
    reconstruction_frame_documents: tuple[torch.Tensor, ...],
    device: torch.device,
    presentation: SourceFormVideoPresentation,
) -> tuple[tuple[str, torch.Tensor], ...]:
    """Retain separate time-native target/reconstruction/difference videos."""

    match presentation:
        case SourceFormVideoPresentation(
            size=size,
            difference_color=difference_color,
        ):
            pass
    target_videos = []
    reconstruction_videos = []
    difference_videos = []
    frame_counts = []
    amplitude_denominators = []
    for target_frames, reconstruction_frames in zip(
        target_frame_documents,
        reconstruction_frame_documents,
        strict=True,
    ):
        target_video = _bounded_source_form_video(target_frames, size=size)
        reconstruction_video = _bounded_source_form_video(
            reconstruction_frames,
            size=size,
        )
        amplitude_denominator = target_amplitude_denominator(target_video)
        difference_video = _difference_color(
            difference_color,
            target_video,
            reconstruction_video,
            amplitude_denominator,
        )
        target_videos.append(
            (target_video / amplitude_denominator).clamp(0.0, 1.0)
        )
        reconstruction_videos.append(
            (reconstruction_video / amplitude_denominator).clamp(0.0, 1.0)
        )
        difference_videos.append(difference_video)
        frame_counts.append(target_video.shape[0])
        amplitude_denominators.append(amplitude_denominator)
    return (
        (
            "frame_counts",
            torch.tensor(frame_counts, dtype=torch.int64, device=device),
        ),
        ("target_source_form_videos", torch.cat(tuple(target_videos))),
        (
            "reconstruction_source_form_videos",
            torch.cat(tuple(reconstruction_videos)),
        ),
        ("difference_source_form_videos", torch.cat(tuple(difference_videos))),
        (
            "source_form_amplitude_denominators",
            torch.stack(tuple(amplitude_denominators)),
        ),
    )


def _waveform_difference_video(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    presentation: SourceFormAudioPresentation,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render a bounded, time-indexed signed waveform-difference video."""

    match presentation:
        case SourceFormAudioPresentation(
            difference_video_frame_count=frame_count,
            difference_video_size=size,
            difference_color=difference_color,
        ):
            pass
    amplitude_denominator = target_amplitude_denominator(target)
    boundaries = torch.linspace(
        0,
        target.shape[0],
        frame_count + 1,
        dtype=torch.float64,
        device=target.device,
    ).floor().to(torch.int64)
    frames = []
    difference = _difference_color(
        difference_color,
        target,
        reconstruction,
        amplitude_denominator,
    )
    for frame in range(frame_count):
        begin = int(boundaries[frame])
        end = int(boundaries[frame + 1])
        match end > begin:
            case True:
                interval = difference[begin:end]
            case False:
                interval = difference[begin : begin + 1]
        colors = interval.transpose(0, 1)[
            None,
            :,
            None,
            :,
        ]
        frames.append(
            torch_functional.interpolate(
                colors,
                size=(size, size),
                mode="bilinear",
                align_corners=False,
            )[0].permute(1, 2, 0).clamp(0.0, 1.0)
        )
    return torch.stack(tuple(frames)), amplitude_denominator


def source_form_audio_stream(
    target_waveforms: tuple[torch.Tensor, ...],
    reconstruction_waveforms: tuple[torch.Tensor, ...],
    device: torch.device,
    presentation: SourceFormAudioPresentation,
) -> tuple[tuple[str, torch.Tensor], ...]:
    """Retain source-form audio and its time-indexed false-colour difference."""

    sample_counts = []
    channel_counts = []
    difference_videos = []
    amplitude_denominators = []
    for target, reconstruction in zip(
        target_waveforms,
        reconstruction_waveforms,
        strict=True,
    ):
        difference_video, amplitude_denominator = _waveform_difference_video(
            target,
            reconstruction,
            presentation,
        )
        sample_counts.append(target.shape[0])
        channel_counts.append(target.shape[1])
        difference_videos.append(difference_video)
        amplitude_denominators.append(amplitude_denominator)
    return (
        (
            "sample_counts",
            torch.tensor(
                sample_counts,
                dtype=torch.int64,
                device=device,
            ),
        ),
        (
            "channel_counts",
            torch.tensor(
                channel_counts,
                dtype=torch.int64,
                device=device,
            ),
        ),
        (
            "target_source_form_waveforms",
            torch.cat(tuple(value.reshape(-1) for value in target_waveforms)),
        ),
        (
            "reconstruction_source_form_waveforms",
            torch.cat(
                tuple(value.reshape(-1) for value in reconstruction_waveforms)
            ),
        ),
        (
            "difference_source_form_videos",
            torch.cat(tuple(difference_videos)),
        ),
        (
            "source_form_amplitude_denominators",
            torch.stack(tuple(amplitude_denominators)),
        ),
    )


def publish_source_form_artifacts(
    device: torch.device,
    selected_documents: torch.Tensor,
    stream: tuple[tuple[str, torch.Tensor], ...],
    identity: SourceFormArtifactIdentity,
    presentation: SourceFormPresentation,
) -> SourceFormArtifactArrival | None:
    """Publish one already-constructed terminal source-form tensor stream."""

    publisher = CudaNamedTensorArrivalPublisher(device)
    arrival = publisher.publish(
        (("representative_document_indices", selected_documents),) + stream
    )
    match arrival:
        case None:
            return None
        case _:
            return SourceFormArtifactArrival(
                arrival,
                identity,
                presentation,
            )


def _write_rgb_plane(
    output_path: Path,
    values: Sequence[float | int],
    *,
    height: int,
    width: int,
) -> None:
    rgb = torch.tensor(values, dtype=torch.float32).view(3, height, width).permute(1, 2, 0)
    pixel_view = _rgb_u8_byte_view(rgb)
    image = Image.frombuffer(
        "RGB",
        (width, height),
        pixel_view.view,
        "raw",
        "RGB",
        0,
        1,
    )
    write_png_atomic(output_path, image)


def _write_rgb_histogram_figure(
    output_path: Path,
    target: Sequence[float | int],
    reconstruction: Sequence[float | int],
    *,
    bin_count: int,
) -> None:
    colors = ((255, 92, 92), (90, 230, 120), (92, 150, 255))
    write_paired_line_figure(
        output_path,
        tuple(
            (
                target[channel * bin_count : (channel + 1) * bin_count],
                reconstruction[channel * bin_count : (channel + 1) * bin_count],
                color,
            )
            for channel, color in enumerate(colors)
        ),
        heading="RGB histogram: target solid, reconstruction dashed",
    )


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
        .contiguous()
    )
    pcm_view = cpu_tensor_byte_view(pcm)
    def write_waveform(output) -> None:
        with wave.open(output, "wb") as waveform:
            waveform.setnchannels(channel_count)
            waveform.setsampwidth(2)
            waveform.setframerate(sample_rate)
            waveform.writeframes(pcm_view.view)

    publish_file_atomic(output_path, write_waveform)


def _consume_image_representative(
    values: Mapping[str, Sequence[float | int]],
    identity: SourceFormArtifactIdentity,
    output: Path,
    position: int,
    prefix: str,
) -> dict[str, object]:
    from codec.experiment import repository_reference

    shape_begin = 2 * position
    native_shape = tuple(
        int(value)
        for value in values["source_form_image_native_shapes"][
            shape_begin : shape_begin + 2
        ]
    )
    display_shape = tuple(
        int(value)
        for value in values["source_form_image_display_shapes"][
            shape_begin : shape_begin + 2
        ]
    )
    begin, end = (
        int(value)
        for value in values["source_form_image_scalar_offsets"][
            position : position + 2
        ]
    )
    paths = {}
    for variant in ("target", "reconstruction", "difference"):
        output_path = output / (
            f"{prefix}_{variant}_{identity.presentation_functional}.png"
        )
        _write_rgb_plane(
            output_path,
            values[f"{variant}_source_form_images"][begin:end],
            height=display_shape[0],
            width=display_shape[1],
        )
        paths[variant] = repository_reference(output_path)
    bin_count = int(values["rgb_histogram_bin_count"][0])
    histogram_scalar_count = 3 * bin_count
    histogram_begin = position * histogram_scalar_count
    histogram_end = histogram_begin + histogram_scalar_count
    histogram_path = output / (
        f"{prefix}_rgb_histogram_{identity.presentation_functional}.png"
    )
    _write_rgb_histogram_figure(
        histogram_path,
        values["target_rgb_histogram_probability"][
            histogram_begin:histogram_end
        ],
        values["reconstruction_rgb_histogram_probability"][
            histogram_begin:histogram_end
        ],
        bin_count=bin_count,
    )
    return {
        "source_form_images": paths,
        "native_shape": list(native_shape),
        "display_shape": list(display_shape),
        "difference_denominator": 1.0,
        "rgb_histogram_figure": repository_reference(histogram_path),
    }


def _consume_video_representative(
    values: Mapping[str, Sequence[float | int]],
    identity: SourceFormArtifactIdentity,
    presentation: SourceFormVideoPresentation,
    output: Path,
    position: int,
    prefix: str,
    frame_cursor: int,
) -> tuple[dict[str, object], int]:
    from codec.experiment import repository_reference

    frame_count = int(values["frame_counts"][position])
    scalar_count = 3 * presentation.size * presentation.size
    begin = frame_cursor * scalar_count
    end = begin + frame_count * scalar_count
    paths = {}
    for variant in ("target", "reconstruction", "difference"):
        output_path = output / (
            f"{prefix}_{variant}_{identity.presentation_functional}.mp4"
        )
        write_rgb_video(
            output_path,
            torch.tensor(
                values[f"{variant}_source_form_videos"][begin:end],
                dtype=torch.float32,
            ).view(
                frame_count,
                presentation.size,
                presentation.size,
                3,
            ),
            rate=presentation.frame_rate,
        )
        paths[variant] = repository_reference(output_path)
    return (
        {
            "source_form_videos": paths,
            "frame_count": frame_count,
            "frame_rate": presentation.frame_rate,
            "difference_denominator": float(
                values["source_form_amplitude_denominators"][position]
            ),
        },
        frame_count,
    )


def _consume_audio_representative(
    values: Mapping[str, Sequence[float | int]],
    identity: SourceFormArtifactIdentity,
    presentation: SourceFormAudioPresentation,
    output: Path,
    position: int,
    prefix: str,
    target_cursor: int,
    reconstruction_cursor: int,
    difference_cursor: int,
) -> tuple[dict[str, object], tuple[int, int, int]]:
    from codec.experiment import repository_reference

    sample_count = int(values["sample_counts"][position])
    channel_count = int(values["channel_counts"][position])
    scalar_count = sample_count * channel_count
    target_path = output / (
        f"{prefix}_target_{identity.presentation_functional}.wav"
    )
    reconstruction_path = output / (
        f"{prefix}_reconstruction_{identity.presentation_functional}.wav"
    )
    _write_waveform(
        target_path,
        values["target_source_form_waveforms"][
            target_cursor : target_cursor + scalar_count
        ],
        channel_count=channel_count,
        sample_rate=presentation.sample_rate,
    )
    _write_waveform(
        reconstruction_path,
        values["reconstruction_source_form_waveforms"][
            reconstruction_cursor : (
                reconstruction_cursor + scalar_count
            )
        ],
        channel_count=channel_count,
        sample_rate=presentation.sample_rate,
    )
    difference_frame_count = presentation.difference_video_frame_count
    difference_scalar_count = (
        difference_frame_count * 3 * presentation.difference_video_size**2
    )
    difference_path = output / (
        f"{prefix}_difference_{identity.presentation_functional}.mp4"
    )
    write_rgb_video(
        difference_path,
        torch.tensor(
            values["difference_source_form_videos"][
                difference_cursor : difference_cursor + difference_scalar_count
            ],
            dtype=torch.float32,
        ).view(
            difference_frame_count,
            presentation.difference_video_size,
            presentation.difference_video_size,
            3,
        ),
        rate=presentation.difference_video_frame_rate,
    )
    return (
        {
            "target_audio": repository_reference(target_path),
            "reconstruction_audio": repository_reference(reconstruction_path),
            "difference_video": repository_reference(difference_path),
            "target_sample_rate": presentation.sample_rate,
            "reconstruction_sample_rate": presentation.sample_rate,
            "target_sample_count": sample_count,
            "reconstruction_sample_count": sample_count,
            "target_channel_count": channel_count,
            "reconstruction_channel_count": channel_count,
            "difference_video_frame_count": difference_frame_count,
            "difference_video_frame_rate": (
                presentation.difference_video_frame_rate
            ),
            "difference_denominator": float(
                values["source_form_amplitude_denominators"][position]
            ),
        },
        (
            scalar_count,
            scalar_count,
            difference_scalar_count,
        ),
    )


def consume_source_form_artifacts(
    arrival: SourceFormArtifactArrival,
    output_directory: str | Path,
) -> dict[str, object]:
    """Write only the explicitly selected representative media and receipt."""

    from codec.experiment import selection_mapping

    values = consume_named_tensor_arrival(arrival.values)
    identity = arrival.identity
    presentation = arrival.presentation
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    target_cursor = 0
    reconstruction_cursor = 0
    frame_cursor = 0
    difference_cursor = 0
    records = []
    selection_descriptor = task_basis_selection_descriptor(
        identity.selection,
        identity.selection_replay_seed,
    )
    for position, source_identity in enumerate(
        identity.representative_source_identities
    ):
        name = f"source_identity_{source_identity}"
        prefix = f"{name}_{selection_descriptor}"
        match presentation:
            case SourceFormImagePresentation():
                media_record = _consume_image_representative(
                    values,
                    identity,
                    output,
                    position,
                    prefix,
                )
            case SourceFormVideoPresentation():
                media_record, frame_advance = _consume_video_representative(
                    values,
                    identity,
                    presentation,
                    output,
                    position,
                    prefix,
                    frame_cursor,
                )
                frame_cursor += frame_advance
            case SourceFormAudioPresentation():
                media_record, advances = _consume_audio_representative(
                    values,
                    identity,
                    presentation,
                    output,
                    position,
                    prefix,
                    target_cursor,
                    reconstruction_cursor,
                    difference_cursor,
                )
                target_cursor += advances[0]
                reconstruction_cursor += advances[1]
                difference_cursor += advances[2]
            case unsupported:
                raise TypeError(
                    f"unsupported explicit presentation {unsupported!r}"
                )
        records.append(
            {
                "case": "source_form_representative_v1",
                "representative": name,
                "source_identity": source_identity,
                "document_index": int(
                    values["representative_document_indices"][position]
                ),
                **media_record,
            }
        )
    return {
        "case": TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT,
        "source_case": identity.source_case,
        "source_form_functional": identity.source_form_functional,
        "presentation_functional": identity.presentation_functional,
        **selection_mapping(
            identity.selection,
            identity.selection_replay_seed,
        ),
        "difference_color": presentation.difference_color._asdict(),
        "representatives": records,
    }


def publish_source_form_evaluation_artifacts(
    device: torch.device,
    selected: torch.Tensor,
    target_fields: tuple[torch.Tensor, ...],
    reconstruction_fields: tuple[torch.Tensor, ...],
    selection: Selection,
    selection_replay_seed: int,
    representative_source_identities: tuple[int, ...],
    source_case_identity: str,
    source_form_functional: str,
    presentation_functional: str,
    presentation: (
        SourceFormImagePresentation
        | SourceFormVideoPresentation
        | SourceFormAudioPresentation
    ),
) -> SourceFormArtifactArrival:
    """Publish one already-selected target/reconstruction pair in its medium."""

    match presentation:
        case SourceFormImagePresentation():
            stream = source_form_image_stream(
                target_fields, reconstruction_fields, presentation
            )
        case SourceFormVideoPresentation():
            stream = source_form_video_stream(
                target_fields, reconstruction_fields, device, presentation
            )
        case SourceFormAudioPresentation():
            stream = source_form_audio_stream(
                target_fields, reconstruction_fields, device, presentation
            )
    return publish_source_form_artifacts(
        device,
        selected,
        stream,
        SourceFormArtifactIdentity(
            source_case_identity,
            source_form_functional,
            presentation_functional,
            selection,
            selection_replay_seed,
            representative_source_identities,
        ),
        presentation,
    )


__all__ = [
    "DifferenceColor",
    "IMAGE_DIFFERENCE_COLOR",
    "MetricFigureLayout",
    "MetricSeries",
    "SourceFormArtifactArrival",
    "SourceFormArtifactIdentity",
    "SourceFormAudioPresentation",
    "SourceFormImagePresentation",
    "SourceFormVideoPresentation",
    "TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT",
    "TASK_BASIS_AUTOEMBEDDING_MODEL_STATE_SCOPE",
    "TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT",
    "TASK_BASIS_CHECKPOINT_FORMAT",
    "TASK_BASIS_EVALUATION_FORMAT",
    "TASK_BASIS_EVALUATION_SERIES_FORMAT",
    "TASK_BASIS_MODEL_STATE_SCOPE",
    "TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT",
    "TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT",
    "TASK_BASIS_TRAINING_TELEMETRY_RELATION_FORMAT",
    "TASK_BASIS_TRAINING_TRAJECTORY_FORMAT",
    "TEMPORAL_DIFFERENCE_COLOR",
    "consume_source_form_artifacts",
    "draw_dashed_line",
    "metric_figure_layout_from_mapping",
    "publish_source_form_artifacts",
    "publish_source_form_evaluation_artifacts",
    "selection_from_value",
    "source_form_audio_stream",
    "source_form_image_stream",
    "source_form_video_stream",
    "task_basis_member",
    "task_basis_member_presentation",
    "task_basis_presentation_source_identities",
    "task_basis_selection_for_step",
    "write_metric_grid",
    "write_paired_line_figure",
    "write_png_atomic",
    "write_rgb_video",
]
