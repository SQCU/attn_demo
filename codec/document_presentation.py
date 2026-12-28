"""Shared terminals for explicitly selected representative presentations.

Source integration selects the synthesis and presentation operation before
calling this module. The operations below receive already-synthesized source
forms; they never infer a renderer from temporal rank, support rank, runtime
scalar width, coefficient addresses, or decoded target metadata.

The retained media are each representative's full source-authored target,
reconstruction,
``4 * (target - reconstruction)`` false-colour report, and for RGB images the
paired per-image channel histograms used by the terminal metric functional.
Coefficient atlases are intentionally absent.
"""

from __future__ import annotations

import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image
import torch
import torch.nn.functional as torch_functional

from codec.metric_figure_rendering import (
    write_paired_line_figure,
    write_png_atomic,
)
from codec.named_tensor_arrival import (
    CudaNamedTensorArrivalPublisher,
    NamedTensorArrival,
    consume_named_tensor_arrival,
)
from src.artifact_publication import publish_file_atomic
from src.data.dataset_service import cpu_tensor_byte_view
from codec.repository_paths import repository_reference
from codec.task_basis_formats import DifferenceColor, TASK_BASIS_SOURCE_FORM_ARTIFACT_FORMAT
from codec.task_basis_selection_serialization import (
    budget_descriptor,
    pdf_descriptor,
    selection_mapping,
)
from src.data.header import (
    Selection,
)
from codec.video_export import write_rgb_video
from codec.image_source_form_metrics import (
    RGB_HISTOGRAM_BIN_COUNT,
    rgb_histogram_probabilities,
)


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
    pixels = (
        torch.tensor(values, dtype=torch.float32)
        .view(3, height, width)
        .permute(1, 2, 0)
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .contiguous()
    )
    pixel_view = cpu_tensor_byte_view(pixels)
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
    "SourceFormArtifactArrival",
    "SourceFormArtifactIdentity",
    "SourceFormAudioPresentation",
    "SourceFormImagePresentation",
    "SourceFormVideoPresentation",
    "consume_source_form_artifacts",
    "publish_source_form_artifacts",
    "publish_source_form_evaluation_artifacts",
    "source_form_audio_stream",
    "source_form_image_stream",
    "source_form_video_stream",
]
