"""Shared terminals for explicitly selected source-form presentations.

Source integration selects the synthesis and presentation operation before
calling this module. The operations below receive already-synthesized source
forms; they never infer a renderer from temporal rank, support rank, runtime
scalar width, coefficient addresses, or decoded target metadata.

The retained media are exactly the selected source-form target,
reconstruction, and ``4 * (target - reconstruction)`` false-colour report.
Coefficient atlases and per-coordinate metric trajectories are intentionally
absent.
"""

from __future__ import annotations

import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image
import torch
import torch.nn.functional as torch_functional
from de_fault_transformer.arrival import Arrival

from codec.named_tensor_arrival import CudaNamedTensorArrivalPublisher
from codec.repository_paths import repository_reference
from codec.task_basis_artifacts import retain_arrived_values
from src.data.header import (
    BasisRejectionPolicy,
    TaskBasisSelection,
    selection_epsilon_and_tail,
)
from src.data.video_export import write_rgb_video


class SourceFormArtifactLayout(NamedTuple):
    """Host-only operands for one explicitly selected presentation."""

    presentation_case: str
    source_form_functional: str
    presentation_functional: str
    policy_name: str
    selection_descriptor: str
    selection_operands: tuple[tuple[str, float], ...]
    representative_names: tuple[str, ...]
    representative_source_identities: tuple[int, ...]
    size: int
    frame_rate: int
    target_sample_rate: int
    reconstruction_sample_rate: int
    difference_video_frame_count: int
    difference_video_size: int
    difference_video_frame_rate: int
    difference_magnification: float


class SourceFormArtifactArrival(NamedTuple):
    values: Arrival[dict[str, tuple[float | int, ...]]]
    layout: SourceFormArtifactLayout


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
                    ("child_logit_tail_mass", tail),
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
    """Positive red, absolute magnitude green, and negative blue."""

    return torch.stack(
        (
            difference.clamp_min(0.0).mean(-1),
            0.35 * difference.abs().mean(-1),
            (-difference).clamp_min(0.0).mean(-1),
        ),
        dim=-1,
    )


def target_amplitude_denominator(target: torch.Tensor) -> torch.Tensor:
    """Maximum absolute target amplitude, clamped to float32 tiny."""

    return target.abs().amax().clamp_min(torch.finfo(torch.float32).tiny)


def selected_packed_document_fields(
    values: torch.Tensor,
    document_offsets: torch.Tensor,
    domain_extents: torch.Tensor,
    channel_counts: torch.Tensor,
    selected_documents: Sequence[int],
) -> tuple[torch.Tensor, ...]:
    """Extract documents using the selected relation's own geometry."""

    fields = []
    for document in selected_documents:
        begin = int(document_offsets[document])
        end = int(document_offsets[document + 1])
        extents = tuple(int(value) for value in domain_extents[document])
        channel_count = int(channel_counts[document])
        fields.append(
            values[begin:end, :channel_count].reshape(
                *extents,
                channel_count,
            )
        )
    return tuple(fields)


def selected_packed_waveforms(
    values: torch.Tensor,
    document_offsets: torch.Tensor,
    channel_counts: torch.Tensor,
    selected_documents: Sequence[int],
) -> tuple[torch.Tensor, ...]:
    """Extract waveforms using the selected relation's own offsets and lanes."""

    waveforms = []
    for document in selected_documents:
        begin = int(document_offsets[document])
        end = int(document_offsets[document + 1])
        channel_count = int(channel_counts[document])
        waveforms.append(values[begin:end, :channel_count])
    return tuple(waveforms)


def _bounded_rgb_rasters(
    fields: tuple[torch.Tensor, ...],
    *,
    size: int,
) -> torch.Tensor:
    rasters = []
    for field in fields:
        raster = field.permute(2, 0, 1)
        rasters.append(
            torch_functional.interpolate(
                raster[None],
                size=(size, size),
                mode="bilinear",
                align_corners=False,
            )[0].permute(1, 2, 0)
        )
    return torch.stack(tuple(rasters))


def source_form_image_stream(
    target_fields: tuple[torch.Tensor, ...],
    reconstruction_fields: tuple[torch.Tensor, ...],
    *,
    size: int,
    difference_magnification: float,
) -> tuple[tuple[str, torch.Tensor], ...]:
    """Bound selected raster forms and retain target/reconstruction/difference."""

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
            "target_source_form_images",
            target_images.permute(0, 3, 1, 2).clamp(0.0, 1.0),
        ),
        (
            "reconstruction_source_form_images",
            reconstruction_images.permute(0, 3, 1, 2).clamp(0.0, 1.0),
        ),
        (
            "difference_source_form_images",
            difference_images.permute(0, 3, 1, 2).clamp(0.0, 1.0),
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
    *,
    size: int,
    difference_magnification: float,
) -> tuple[tuple[str, torch.Tensor], ...]:
    """Retain separate time-native target/reconstruction/difference videos."""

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
        match target_frames.shape[0] == reconstruction_frames.shape[0]:
            case True:
                pass
            case False:
                raise TypeError(
                    "source-form video target and reconstruction have "
                    "different frame counts"
                )
        target_video = _bounded_source_form_video(target_frames, size=size)
        reconstruction_video = _bounded_source_form_video(
            reconstruction_frames,
            size=size,
        )
        amplitude_denominator = target_amplitude_denominator(target_video)
        difference_video = signed_difference_false_color(
            (target_video - reconstruction_video)
            * difference_magnification
            / amplitude_denominator
        ).clamp(0.0, 1.0)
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
    *,
    frame_count: int,
    size: int,
    difference_magnification: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render a bounded, time-indexed signed waveform-difference video."""

    match tuple(target.shape) == tuple(reconstruction.shape):
        case True:
            pass
        case False:
            raise TypeError(
                "waveform target and reconstruction must share source-form "
                "sample and channel extents"
            )
    amplitude_denominator = target_amplitude_denominator(target)
    boundaries = torch.linspace(
        0,
        target.shape[0],
        frame_count + 1,
        dtype=torch.float64,
        device=target.device,
    ).floor().to(torch.int64)
    frames = []
    difference = (
        (target - reconstruction)
        * difference_magnification
        / amplitude_denominator
    )
    for frame in range(frame_count):
        begin = int(boundaries[frame])
        end = int(boundaries[frame + 1])
        match end > begin:
            case True:
                interval = difference[begin:end]
            case False:
                interval = difference[begin : begin + 1]
        colors = signed_difference_false_color(interval).transpose(0, 1)[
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
    *,
    difference_video_frame_count: int,
    difference_video_size: int,
    difference_magnification: float,
) -> tuple[tuple[str, torch.Tensor], ...]:
    """Retain source-form audio and its time-indexed false-colour difference."""

    target_sample_counts = []
    reconstruction_sample_counts = []
    target_channel_counts = []
    reconstruction_channel_counts = []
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
            frame_count=difference_video_frame_count,
            size=difference_video_size,
            difference_magnification=difference_magnification,
        )
        target_sample_counts.append(target.shape[0])
        reconstruction_sample_counts.append(reconstruction.shape[0])
        target_channel_counts.append(target.shape[1])
        reconstruction_channel_counts.append(reconstruction.shape[1])
        difference_videos.append(difference_video)
        amplitude_denominators.append(amplitude_denominator)
    return (
        (
            "target_sample_counts",
            torch.tensor(
                target_sample_counts,
                dtype=torch.int64,
                device=device,
            ),
        ),
        (
            "reconstruction_sample_counts",
            torch.tensor(
                reconstruction_sample_counts,
                dtype=torch.int64,
                device=device,
            ),
        ),
        (
            "target_channel_counts",
            torch.tensor(
                target_channel_counts,
                dtype=torch.int64,
                device=device,
            ),
        ),
        (
            "reconstruction_channel_counts",
            torch.tensor(
                reconstruction_channel_counts,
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


def _artifact_layout(
    *,
    presentation_case: str,
    source_form_functional: str,
    presentation_functional: str,
    selection: TaskBasisSelection,
    representative_source_identities: tuple[int, ...],
    size: int = 0,
    frame_rate: int = 0,
    target_sample_rate: int = 0,
    reconstruction_sample_rate: int = 0,
    difference_video_frame_count: int = 0,
    difference_video_size: int = 0,
    difference_video_frame_rate: int = 0,
    difference_magnification: float,
) -> SourceFormArtifactLayout:
    descriptor, operands = task_basis_selection_descriptor(selection)
    match selection:
        case BasisRejectionPolicy(name=policy_name):
            pass
        case Mapping():
            policy_name = "rejection_sampling"
    return SourceFormArtifactLayout(
        presentation_case=presentation_case,
        source_form_functional=source_form_functional,
        presentation_functional=presentation_functional,
        policy_name=policy_name,
        selection_descriptor=descriptor,
        selection_operands=operands,
        representative_names=tuple(
            f"source_identity_{value}"
            for value in representative_source_identities
        ),
        representative_source_identities=tuple(
            int(value) for value in representative_source_identities
        ),
        size=size,
        frame_rate=frame_rate,
        target_sample_rate=target_sample_rate,
        reconstruction_sample_rate=reconstruction_sample_rate,
        difference_video_frame_count=difference_video_frame_count,
        difference_video_size=difference_video_size,
        difference_video_frame_rate=difference_video_frame_rate,
        difference_magnification=difference_magnification,
    )


def _publish_source_form_stream(
    device: torch.device,
    selected_documents: torch.Tensor,
    stream: tuple[tuple[str, torch.Tensor], ...],
    layout: SourceFormArtifactLayout,
) -> SourceFormArtifactArrival | None:
    publisher = CudaNamedTensorArrivalPublisher(device, torch.float32)
    arrival = publisher.publish(
        (("representative_document_indices", selected_documents),) + stream
    )
    match arrival:
        case None:
            return None
        case _:
            return SourceFormArtifactArrival(arrival, layout)


def publish_source_form_image_artifacts(
    device: torch.device,
    selected_documents: torch.Tensor,
    target_fields: tuple[torch.Tensor, ...],
    reconstruction_fields: tuple[torch.Tensor, ...],
    *,
    selection: TaskBasisSelection,
    representative_source_identities: tuple[int, ...],
    source_form_functional: str,
    presentation_functional: str,
    image_size: int,
    difference_magnification: float,
) -> SourceFormArtifactArrival | None:
    """Publish an explicitly selected image source form."""

    return _publish_source_form_stream(
        device,
        selected_documents,
        source_form_image_stream(
            target_fields,
            reconstruction_fields,
            size=image_size,
            difference_magnification=difference_magnification,
        ),
        _artifact_layout(
            presentation_case="source_form_image_v1",
            source_form_functional=source_form_functional,
            presentation_functional=presentation_functional,
            selection=selection,
            representative_source_identities=representative_source_identities,
            size=image_size,
            difference_magnification=difference_magnification,
        ),
    )


def publish_source_form_video_artifacts(
    device: torch.device,
    selected_documents: torch.Tensor,
    target_frame_documents: tuple[torch.Tensor, ...],
    reconstruction_frame_documents: tuple[torch.Tensor, ...],
    *,
    selection: TaskBasisSelection,
    representative_source_identities: tuple[int, ...],
    source_form_functional: str,
    presentation_functional: str,
    video_size: int,
    video_frame_rate: int,
    difference_magnification: float,
) -> SourceFormArtifactArrival | None:
    """Publish an explicitly selected time-native video source form."""

    return _publish_source_form_stream(
        device,
        selected_documents,
        source_form_video_stream(
            target_frame_documents,
            reconstruction_frame_documents,
            device,
            size=video_size,
            difference_magnification=difference_magnification,
        ),
        _artifact_layout(
            presentation_case="source_form_video_v1",
            source_form_functional=source_form_functional,
            presentation_functional=presentation_functional,
            selection=selection,
            representative_source_identities=representative_source_identities,
            size=video_size,
            frame_rate=video_frame_rate,
            difference_magnification=difference_magnification,
        ),
    )


def publish_source_form_audio_artifacts(
    device: torch.device,
    selected_documents: torch.Tensor,
    target_waveforms: tuple[torch.Tensor, ...],
    reconstruction_waveforms: tuple[torch.Tensor, ...],
    *,
    selection: TaskBasisSelection,
    representative_source_identities: tuple[int, ...],
    source_form_functional: str,
    presentation_functional: str,
    target_sample_rate: int,
    reconstruction_sample_rate: int,
    difference_video_frame_count: int,
    difference_video_size: int,
    difference_video_frame_rate: int,
    difference_magnification: float,
) -> SourceFormArtifactArrival | None:
    """Publish source-form audio and its time-indexed difference video."""

    return _publish_source_form_stream(
        device,
        selected_documents,
        source_form_audio_stream(
            target_waveforms,
            reconstruction_waveforms,
            device,
            difference_video_frame_count=difference_video_frame_count,
            difference_video_size=difference_video_size,
            difference_magnification=difference_magnification,
        ),
        _artifact_layout(
            presentation_case="source_form_audio_v1",
            source_form_functional=source_form_functional,
            presentation_functional=presentation_functional,
            selection=selection,
            representative_source_identities=representative_source_identities,
            target_sample_rate=target_sample_rate,
            reconstruction_sample_rate=reconstruction_sample_rate,
            difference_video_frame_count=difference_video_frame_count,
            difference_video_size=difference_video_size,
            difference_video_frame_rate=difference_video_frame_rate,
            difference_magnification=difference_magnification,
        ),
    )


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


def _consume_image_representative(
    values: Mapping[str, Sequence[float | int]],
    layout: SourceFormArtifactLayout,
    output: Path,
    position: int,
    prefix: str,
) -> dict[str, object]:
    scalar_count = 3 * layout.size * layout.size
    begin = position * scalar_count
    end = begin + scalar_count
    paths = {}
    for variant in ("target", "reconstruction", "difference"):
        output_path = output / (
            f"{prefix}_{variant}_{layout.presentation_functional}.png"
        )
        _write_rgb_plane(
            output_path,
            values[f"{variant}_source_form_images"][begin:end],
            size=layout.size,
        )
        paths[variant] = repository_reference(output_path)
    return {"source_form_images": paths}


def _consume_video_representative(
    values: Mapping[str, Sequence[float | int]],
    layout: SourceFormArtifactLayout,
    output: Path,
    position: int,
    prefix: str,
    frame_cursor: int,
) -> tuple[dict[str, object], int]:
    frame_count = int(values["frame_counts"][position])
    scalar_count = 3 * layout.size * layout.size
    begin = frame_cursor * scalar_count
    end = begin + frame_count * scalar_count
    paths = {}
    for variant in ("target", "reconstruction", "difference"):
        output_path = output / (
            f"{prefix}_{variant}_{layout.presentation_functional}.mp4"
        )
        write_rgb_video(
            output_path,
            torch.tensor(
                values[f"{variant}_source_form_videos"][begin:end],
                dtype=torch.float32,
            ).view(frame_count, layout.size, layout.size, 3),
            rate=layout.frame_rate,
        )
        paths[variant] = repository_reference(output_path)
    return (
        {
            "source_form_videos": paths,
            "frame_count": frame_count,
            "frame_rate": layout.frame_rate,
            "amplitude_denominator": float(
                values["source_form_amplitude_denominators"][position]
            ),
        },
        frame_count,
    )


def _consume_audio_representative(
    values: Mapping[str, Sequence[float | int]],
    layout: SourceFormArtifactLayout,
    output: Path,
    position: int,
    prefix: str,
    target_cursor: int,
    reconstruction_cursor: int,
    difference_cursor: int,
) -> tuple[dict[str, object], tuple[int, int, int]]:
    target_sample_count = int(values["target_sample_counts"][position])
    reconstruction_sample_count = int(
        values["reconstruction_sample_counts"][position]
    )
    target_channel_count = int(values["target_channel_counts"][position])
    reconstruction_channel_count = int(
        values["reconstruction_channel_counts"][position]
    )
    target_scalar_count = target_sample_count * target_channel_count
    reconstruction_scalar_count = (
        reconstruction_sample_count * reconstruction_channel_count
    )
    target_path = output / (
        f"{prefix}_target_{layout.presentation_functional}.wav"
    )
    reconstruction_path = output / (
        f"{prefix}_reconstruction_{layout.presentation_functional}.wav"
    )
    _write_waveform(
        target_path,
        values["target_source_form_waveforms"][
            target_cursor : target_cursor + target_scalar_count
        ],
        channel_count=target_channel_count,
        sample_rate=layout.target_sample_rate,
    )
    _write_waveform(
        reconstruction_path,
        values["reconstruction_source_form_waveforms"][
            reconstruction_cursor : (
                reconstruction_cursor + reconstruction_scalar_count
            )
        ],
        channel_count=reconstruction_channel_count,
        sample_rate=layout.reconstruction_sample_rate,
    )
    difference_frame_count = layout.difference_video_frame_count
    difference_scalar_count = (
        difference_frame_count * 3 * layout.difference_video_size**2
    )
    difference_path = output / (
        f"{prefix}_difference_{layout.presentation_functional}.mp4"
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
            layout.difference_video_size,
            layout.difference_video_size,
            3,
        ),
        rate=layout.difference_video_frame_rate,
    )
    return (
        {
            "target_audio": repository_reference(target_path),
            "reconstruction_audio": repository_reference(reconstruction_path),
            "difference_video": repository_reference(difference_path),
            "target_sample_rate": layout.target_sample_rate,
            "reconstruction_sample_rate": layout.reconstruction_sample_rate,
            "target_sample_count": target_sample_count,
            "reconstruction_sample_count": reconstruction_sample_count,
            "target_channel_count": target_channel_count,
            "reconstruction_channel_count": reconstruction_channel_count,
            "difference_video_frame_count": difference_frame_count,
            "difference_video_frame_rate": layout.difference_video_frame_rate,
            "amplitude_denominator": float(
                values["source_form_amplitude_denominators"][position]
            ),
        },
        (
            target_scalar_count,
            reconstruction_scalar_count,
            difference_scalar_count,
        ),
    )


def consume_source_form_artifacts(
    arrival: SourceFormArtifactArrival,
    output_directory: str | Path,
) -> dict[str, object]:
    """Write only the explicitly selected source-form media and receipt."""

    values = arrival.values.wait_consume(retain_arrived_values)
    layout = arrival.layout
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    target_cursor = 0
    reconstruction_cursor = 0
    frame_cursor = 0
    difference_cursor = 0
    records = []
    for position, name in enumerate(layout.representative_names):
        prefix = artifact_prefix(name, layout.selection_descriptor)
        match layout.presentation_case:
            case "source_form_image_v1":
                media_record = _consume_image_representative(
                    values,
                    layout,
                    output,
                    position,
                    prefix,
                )
            case "source_form_video_v1":
                media_record, frame_advance = _consume_video_representative(
                    values,
                    layout,
                    output,
                    position,
                    prefix,
                    frame_cursor,
                )
                frame_cursor += frame_advance
            case "source_form_audio_v1":
                media_record, advances = _consume_audio_representative(
                    values,
                    layout,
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
                "source_identity": layout.representative_source_identities[
                    position
                ],
                "document_index": int(
                    values["representative_document_indices"][position]
                ),
                **media_record,
            }
        )
    return {
        "case": "source_selected_presentation_artifacts_v1",
        "source_form_functional": layout.source_form_functional,
        "presentation_functional": layout.presentation_functional,
        "policy": layout.policy_name,
        "selection_descriptor": layout.selection_descriptor,
        "selection_operands": {
            name: value for name, value in layout.selection_operands
        },
        "critical_epsilon": dict(layout.selection_operands)[
            "critical_epsilon"
        ],
        "child_logit_tail_mass": dict(layout.selection_operands)[
            "child_logit_tail_mass"
        ],
        "difference_magnification": layout.difference_magnification,
        "difference_law": (
            "four_times_target_minus_reconstruction_"
            "positive_red_absolute_green_negative_blue_v1"
        ),
        "representatives": records,
    }


__all__ = [
    "SourceFormArtifactArrival",
    "SourceFormArtifactLayout",
    "artifact_prefix",
    "consume_source_form_artifacts",
    "publish_source_form_audio_artifacts",
    "publish_source_form_image_artifacts",
    "publish_source_form_video_artifacts",
    "selected_packed_document_fields",
    "selected_packed_waveforms",
    "signed_difference_false_color",
    "source_form_audio_stream",
    "source_form_image_stream",
    "source_form_video_stream",
    "target_amplitude_denominator",
    "task_basis_selection_descriptor",
]
