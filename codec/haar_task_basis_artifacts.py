"""Bounded source-form artifacts for atomic Haar rows."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image
import torch
import torch.nn.functional as F
from de_fault_transformer.arrival import Arrival

from codec.named_tensor_arrival import CudaNamedTensorArrivalPublisher
from codec.repository_paths import repository_reference
from codec.task_basis_artifacts import (
    representative_document_indices,
    task_metric_table,
)
from src.data.haar_source_form import PackedHaarRasterSynthesis
from src.data.task_metric_relation import TaskMetricRelation


class HaarTaskBasisArtifactLayout(NamedTuple):
    policy_name: str
    critical_epsilon: float
    child_logit_tail_mass: float
    representative_names: tuple[str, ...]
    representative_source_identities: tuple[int, ...]
    image_size: int
    difference_magnification: float


class HaarTaskBasisArtifactArrival(NamedTuple):
    values: Arrival[dict[str, tuple[float | int, ...]]]
    layout: HaarTaskBasisArtifactLayout


def _retain_arrived_values(values):
    return values


def _bounded_rgb_rasters(
    fields: PackedHaarRasterSynthesis,
    selected_documents: torch.Tensor,
    *,
    size: int,
) -> torch.Tensor:
    """Select and resize source-declared RGB fields on the device."""

    rasters = []
    for document in selected_documents.tolist():
        height = int(fields.heights[document])
        width = int(fields.widths[document])
        channel_count = int(fields.channel_counts[document])
        match channel_count:
            case 3:
                pass
            case unsupported:
                raise TypeError(
                    "Haar RGB presentation requires a source-declared "
                    f"three-lane raster, received {unsupported!r}"
                )
        begin = int(fields.document_offsets[document])
        end = int(fields.document_offsets[document + 1])
        raster = fields.values[begin:end, :channel_count].reshape(
            height,
            width,
            channel_count,
        ).permute(2, 0, 1)
        rasters.append(
            F.interpolate(
                raster[None],
                size=(size, size),
                mode="bilinear",
                align_corners=False,
            )[0].permute(1, 2, 0)
        )
    return torch.stack(tuple(rasters))


def _artifact_raster_images(
    target: PackedHaarRasterSynthesis,
    reconstruction: PackedHaarRasterSynthesis,
    selected_documents: torch.Tensor,
    *,
    size: int,
    magnification: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Produce target, reconstruction, and 4x false-color difference images."""

    target_images = _bounded_rgb_rasters(target, selected_documents, size=size)
    reconstruction_images = _bounded_rgb_rasters(
        reconstruction,
        selected_documents,
        size=size,
    )
    difference = (target_images - reconstruction_images) * magnification
    difference_images = torch.stack(
        (
            difference.clamp_min(0.0).mean(-1),
            0.35 * difference.abs().mean(-1),
            (-difference).clamp_min(0.0).mean(-1),
        ),
        dim=-1,
    )
    return (
        target_images.permute(0, 3, 1, 2).clamp(0.0, 1.0),
        reconstruction_images.permute(0, 3, 1, 2).clamp(0.0, 1.0),
        difference_images.permute(0, 3, 1, 2).clamp(0.0, 1.0),
    )


def _publish_haar_task_basis_artifacts(
    publisher: CudaNamedTensorArrivalPublisher,
    target_source_form: PackedHaarRasterSynthesis,
    reconstruction_source_form: PackedHaarRasterSynthesis,
    relation: TaskMetricRelation,
    *,
    policy_name: str,
    critical_epsilon: float,
    child_logit_tail_mass: float,
    representative_source_identities: tuple[int, ...],
    image_size: int,
    difference_magnification: float,
) -> HaarTaskBasisArtifactArrival | None:
    selected = representative_document_indices(
        task_metric_table(relation, "document"),
        representative_source_identities,
    )
    target_image, reconstruction_image, difference_image = (
        _artifact_raster_images(
            target_source_form,
            reconstruction_source_form,
            selected,
            size=image_size,
            magnification=difference_magnification,
        )
    )
    arrival = publisher.publish(
        (
            ("representative_document_indices", selected),
            ("target_source_form_image", target_image),
            ("reconstruction_source_form_image", reconstruction_image),
            ("difference_source_form_image", difference_image),
        )
    )
    match arrival:
        case None:
            return None
        case _:
            return HaarTaskBasisArtifactArrival(
                values=arrival,
                layout=HaarTaskBasisArtifactLayout(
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
                    image_size=image_size,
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


def consume_haar_task_basis_artifacts(
    arrival: HaarTaskBasisArtifactArrival,
    output_directory: str | Path,
) -> dict[str, object]:
    values = arrival.values.wait_consume(_retain_arrived_values)
    layout = arrival.layout
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    scalar_count = 3 * layout.image_size * layout.image_size
    representatives = []
    for position, name in enumerate(layout.representative_names):
        prefix = (
            f"{name}_{layout.policy_name}_epsilon_{layout.critical_epsilon:g}"
            f"_tail_{layout.child_logit_tail_mass:g}"
        )
        begin = position * scalar_count
        end = begin + scalar_count
        source_form_paths = {}
        for variant in ("target", "reconstruction", "difference"):
            output_path = output / (
                f"{prefix}_{variant}_raster_amplitude_after_"
                "orthonormal_haar_2d_inverse_synthesis.png"
            )
            _write_rgb_plane(
                output_path,
                values[f"{variant}_source_form_image"][begin:end],
                size=layout.image_size,
            )
            source_form_paths[variant] = repository_reference(output_path)
        representatives.append(
            {
                "case": "haar_task_basis_source_form_representative_v2",
                "representative": name,
                "source_identity": layout.representative_source_identities[
                    position
                ],
                "document_index": int(
                    values["representative_document_indices"][position]
                ),
                "source_form_images": source_form_paths,
            }
        )
    return {
        "case": "haar_task_basis_source_form_artifacts_v2",
        "policy": layout.policy_name,
        "critical_epsilon": layout.critical_epsilon,
        "child_logit_tail_mass": layout.child_logit_tail_mass,
        "source_form_functional": (
            "orthonormal_haar_2d_inverse_synthesis_raster_amplitude"
        ),
        "source_form_color_law": (
            "source_declared_rgb_raster_amplitude_clamped_to_unit_interval"
        ),
        "source_form_difference_law": (
            "magnified_signed_mean_rgb_error_positive_abs_negative"
        ),
        "difference_magnification": layout.difference_magnification,
        "representatives": representatives,
    }


def publish_haar_task_basis_artifacts(
    device: torch.device,
    *args,
    **kwargs,
) -> HaarTaskBasisArtifactArrival | None:
    publisher = CudaNamedTensorArrivalPublisher(device, torch.float32)
    return _publish_haar_task_basis_artifacts(publisher, *args, **kwargs)


__all__ = [
    "HaarTaskBasisArtifactArrival",
    "HaarTaskBasisArtifactLayout",
    "consume_haar_task_basis_artifacts",
    "publish_haar_task_basis_artifacts",
]
