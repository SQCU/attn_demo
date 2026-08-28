"""Bounded coefficient-plane and source-form evidence for atomic Haar rows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image
import torch
import torch.nn.functional as F
from de_fault_transformer.arrival import Arrival
import wavelets

from codec.named_tensor_arrival import CudaNamedTensorArrivalPublisher
from codec.task_basis_artifacts import (
    representative_document_indices,
    task_metric_table,
)
from codec.repository_paths import repository_reference
from src.data.basis_rows import PackedBasisLayout, PackedBasisRows
from src.data.coefficient_population_preconditioning import (
    COEFFICIENT_POPULATION_PRECONDITIONING_LAW,
)
from src.data.haar_task_basis import PackedHaarDocuments
from src.data.haar_source_form import PackedHaarRasterSynthesis
from src.data.task_metric_relation import (
    TaskMetricRelation,
    basis_coefficient_union,
    basis_coefficient_union_population_sigmas,
    basis_rows_population_sigmas,
)


class HaarTaskBasisArtifactLayout(NamedTuple):
    policy_name: str
    critical_epsilon: float
    child_logit_tail_mass: float
    representative_names: tuple[str, ...]
    representative_source_identities: tuple[int, ...]
    atlas_size: int
    error_magnification: float


class HaarTaskBasisArtifactArrival(NamedTuple):
    values: Arrival[dict[str, tuple[float | int, ...]]]
    layout: HaarTaskBasisArtifactLayout


def _retain_arrived_values(values):
    return values


def _signed_false_color(
    values: torch.Tensor,
    valid_counts: torch.Tensor,
    normalization: torch.Tensor,
) -> torch.Tensor:
    lanes = torch.arange(values.shape[1], device=values.device)[None, :]
    live = lanes < valid_counts[:, None]
    normalized = torch.where(
        live,
        values.to(torch.float32) / normalization[:, None],
        torch.zeros_like(values, dtype=torch.float32),
    )
    counts = valid_counts.to(torch.float32).clamp_min(1.0)
    return torch.stack(
        (
            normalized.clamp_min(0.0).sum(1) / counts,
            normalized.abs().sum(1) / counts,
            (-normalized).clamp_min(0.0).sum(1) / counts,
        ),
        dim=1,
    )


def _mallat_atlas(
    heights: torch.Tensor,
    widths: torch.Tensor,
    levels: torch.Tensor,
    addresses: torch.Tensor,
    document_ids: torch.Tensor,
    colors: torch.Tensor,
    selected_documents: torch.Tensor,
    *,
    size: int,
    magnification: float,
) -> torch.Tensor:
    atlases = []
    for document in selected_documents.tolist():
        height = int(heights[document].to("cpu"))
        width = int(widths[document].to("cpu"))
        level_count = int(levels[document].to("cpu"))
        slices = wavelets.band_slices(height, width, level_count)
        plane = torch.zeros(
            height * width,
            3,
            dtype=torch.float32,
            device=colors.device,
        )
        selected = torch.nonzero(document_ids.eq(document)).flatten()
        document_addresses = addresses.index_select(0, selected)
        document_colors = colors.index_select(0, selected)
        for basis_round in range(level_count + 1):
            match basis_round:
                case 0:
                    orientations = (0,)
                case _:
                    orientations = (1, 2, 3)
            for orientation in orientations:
                match basis_round:
                    case 0:
                        band = slices["approx"]
                    case _:
                        band = slices[(
                            ("lh", "hl", "hh")[orientation - 1],
                            basis_round - 1,
                        )]
                active = document_addresses[:, 0].eq(
                    basis_round
                ) & document_addresses[:, 3].eq(orientation)
                local = torch.nonzero(active).flatten()
                coordinates = document_addresses.index_select(0, local)
                destinations = (
                    (coordinates[:, 1] + band[0].start) * width
                    + coordinates[:, 2]
                    + band[1].start
                )
                plane.index_copy_(
                    0,
                    destinations,
                    document_colors.index_select(0, local),
                )
        atlas = plane.view(height, width, 3).permute(2, 0, 1)
        atlases.append(
            F.interpolate(
                atlas[None],
                size=(size, size),
                mode="nearest",
            )[0]
        )
    stacked = torch.stack(atlases)
    return torch.log1p(stacked * magnification) / torch.log1p(
        stacked.new_tensor(magnification)
    )


def _artifact_atlases(
    target: PackedHaarDocuments,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
    selected_documents: torch.Tensor,
    *,
    size: int,
    magnification: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target_rows = target.complete_rows
    target_normalization = basis_rows_population_sigmas(
        target_rows,
        complete_layout,
    )
    reconstruction_normalization = basis_rows_population_sigmas(
        reconstruction,
        complete_layout,
    )
    target_colors = _signed_false_color(
        target_rows.values,
        target_rows.valid_counts,
        target_normalization,
    )
    reconstruction_colors = _signed_false_color(
        reconstruction.values,
        reconstruction.valid_counts,
        reconstruction_normalization,
    )
    union = basis_coefficient_union(
        target_rows,
        reconstruction,
        scalar_capacity=target.channel_capacity,
    )
    difference_values = union.target_values - union.reconstruction_values
    difference_colors = _signed_false_color(
        difference_values,
        union.scalar_counts,
        basis_coefficient_union_population_sigmas(union, complete_layout),
    )
    operands = {
        "selected_documents": selected_documents,
        "size": size,
        "magnification": magnification,
    }
    return (
        _mallat_atlas(
            target.heights,
            target.widths,
            target.levels,
            target_rows.addresses,
            target_rows.document_ids,
            target_colors,
            **operands,
        ),
        _mallat_atlas(
            target.heights,
            target.widths,
            target.levels,
            reconstruction.addresses,
            reconstruction.document_ids,
            reconstruction_colors,
            **operands,
        ),
        _mallat_atlas(
            target.heights,
            target.widths,
            target.levels,
            union.addresses,
            union.document_ids,
            difference_colors,
            **operands,
        ),
    )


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
                    "Haar RGB evidence requires a source-declared three-lane "
                    f"raster presentation, received {unsupported!r}"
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
    """Produce bounded target, reconstruction, and signed-difference images."""

    target_images = _bounded_rgb_rasters(
        target,
        selected_documents,
        size=size,
    )
    reconstruction_images = _bounded_rgb_rasters(
        reconstruction,
        selected_documents,
        size=size,
    )
    difference = target_images - reconstruction_images
    difference_images = torch.stack(
        (
            difference.clamp_min(0.0).mean(-1),
            0.35 * difference.abs().mean(-1),
            (-difference).clamp_min(0.0).mean(-1),
        ),
        dim=-1,
    ) * magnification
    return (
        target_images.permute(0, 3, 1, 2).clamp(0.0, 1.0),
        reconstruction_images.permute(0, 3, 1, 2).clamp(0.0, 1.0),
        difference_images.permute(0, 3, 1, 2).clamp(0.0, 1.0),
    )


def _publish_haar_task_basis_artifacts(
    publisher: CudaNamedTensorArrivalPublisher,
    target: PackedHaarDocuments,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
    target_source_form: PackedHaarRasterSynthesis,
    reconstruction_source_form: PackedHaarRasterSynthesis,
    relation: TaskMetricRelation,
    *,
    policy_name: str,
    critical_epsilon: float,
    child_logit_tail_mass: float,
    representative_source_identities: tuple[int, ...],
    coefficient_atlas_size: int,
    coefficient_error_magnification: float,
) -> HaarTaskBasisArtifactArrival | None:
    document_relation = task_metric_table(relation, "document")
    selected = representative_document_indices(
        document_relation,
        representative_source_identities,
    )
    target_atlas, reconstruction_atlas, difference_atlas = _artifact_atlases(
        target,
        reconstruction,
        complete_layout,
        selected,
        size=coefficient_atlas_size,
        magnification=coefficient_error_magnification,
    )
    target_image, reconstruction_image, difference_image = (
        _artifact_raster_images(
            target_source_form,
            reconstruction_source_form,
            selected,
            size=coefficient_atlas_size,
            magnification=coefficient_error_magnification,
        )
    )
    arrival = publisher.publish(
        (
            ("representative_document_indices", selected),
            ("target_coefficient_plane", target_atlas),
            ("reconstruction_coefficient_plane", reconstruction_atlas),
            ("difference_coefficient_plane", difference_atlas),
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
                    atlas_size=coefficient_atlas_size,
                    error_magnification=coefficient_error_magnification,
                ),
            )


def _write_rgb_plane(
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


def consume_haar_task_basis_artifacts(
    arrival: HaarTaskBasisArtifactArrival,
    output_directory: str | Path,
) -> dict[str, object]:
    values = arrival.values.wait_consume(_retain_arrived_values)
    layout = arrival.layout
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    scalar_count = 3 * layout.atlas_size * layout.atlas_size
    representatives = []
    for position, name in enumerate(layout.representative_names):
        prefix = (
            f"{name}_{layout.policy_name}_epsilon_{layout.critical_epsilon:g}"
            f"_tail_{layout.child_logit_tail_mass:g}"
        )
        paths = {}
        begin = position * scalar_count
        end = begin + scalar_count
        for variant in ("target", "reconstruction", "difference"):
            path = output / f"{prefix}_{variant}_coefficient_plane.png"
            _write_rgb_plane(
                path,
                values[f"{variant}_coefficient_plane"][begin:end],
                size=layout.atlas_size,
            )
            paths[variant] = repository_reference(path)
        source_form_paths = {}
        for variant in ("target", "reconstruction", "difference"):
            path = output / (
                f"{prefix}_{variant}_raster_amplitude_after_"
                "orthonormal_haar_2d_inverse_synthesis.png"
            )
            _write_rgb_plane(
                path,
                values[f"{variant}_source_form_image"][begin:end],
                size=layout.atlas_size,
            )
            source_form_paths[variant] = repository_reference(path)
        representatives.append(
            {
                "case": "haar_task_basis_source_form_representative_v1",
                "representative": name,
                "source_identity": layout.representative_source_identities[
                    position
                ],
                "document_index": int(
                    values["representative_document_indices"][position]
                ),
                "coefficient_planes": paths,
                "source_form_images": source_form_paths,
            }
        )
    return {
        "case": "haar_task_basis_source_form_artifacts_v1",
        "policy": layout.policy_name,
        "critical_epsilon": layout.critical_epsilon,
        "child_logit_tail_mass": layout.child_logit_tail_mass,
        "coordinate_layout": "haar_mallat_coefficient_plane",
        "color_law": (
            "population_sigma_normalized_signed_coefficient_false_color_"
            "positive_abs_negative"
        ),
        "coefficient_plane_normalization": (
            COEFFICIENT_POPULATION_PRECONDITIONING_LAW
        ),
        "source_form_functional": (
            "orthonormal_haar_2d_inverse_synthesis_raster_amplitude"
        ),
        "source_form_color_law": (
            "source_declared_rgb_raster_amplitude_clamped_to_unit_interval"
        ),
        "source_form_difference_law": (
            "magnified_signed_mean_rgb_error_positive_abs_negative"
        ),
        "error_magnification": layout.error_magnification,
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
