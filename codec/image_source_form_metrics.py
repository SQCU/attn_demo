"""Shared terminal metrics over synthesized ragged RGB sampled fields."""

from __future__ import annotations

import torch

from codec.field_temporal_metric_relation import (
    SampledFieldSourceFormFunctional,
    packed_field_source_form_interpretation,
    packed_sampled_field_documents,
)
from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.header import (
    PackedSampledFields,
    PackedScalarLaneToRGBPresentation,
)
from src.data.source_sampling import packed_owner_ids


RGB_HISTOGRAM_BIN_COUNT = 64
IMAGE_METRIC_EPSILON = 1.0e-8
IMAGE_HISTOGRAM_CHUNK_PIXELS = 262144


def sampled_fields_after_scalar_lane_to_rgb(
    fields: PackedSampledFields,
    presentation: PackedScalarLaneToRGBPresentation,
) -> PackedSampledFields:
    """Apply one explicit per-document scalar-lane projection to display RGB."""

    lane_positions = presentation.scalar_lane_positions.to(
        dtype=torch.int64,
        device=fields.values.device,
    )
    doc_ids = packed_owner_ids(
        fields.geometry.document_offsets.to(device=fields.values.device),
        row_count=fields.values.shape[0],
    )
    values = fields.values.gather(1, lane_positions.index_select(0, doc_ids))
    return PackedSampledFields(
        values,
        fields.geometry._replace(
            runtime_scalar_counts=torch.full_like(
                fields.geometry.runtime_scalar_counts,
                3,
            )
        ),
    )


def rgb_histogram_probabilities(
    fields: tuple[torch.Tensor, ...],
    *,
    bin_count: int = RGB_HISTOGRAM_BIN_COUNT,
) -> torch.Tensor:
    """Measure one bounded RGB histogram for every ragged image document."""

    histograms = []
    for field in fields:
        channel_count = field.shape[-1]
        pixels = field.reshape(-1, channel_count)
        counts = torch.zeros(
            (channel_count, bin_count),
            dtype=torch.int64,
            device=field.device,
        )
        for begin in range(0, pixels.shape[0], IMAGE_HISTOGRAM_CHUNK_PIXELS):
            chunk = torch.nan_to_num(
                pixels[
                    begin : begin + IMAGE_HISTOGRAM_CHUNK_PIXELS
                ].to(torch.float32),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
            indices = (chunk * bin_count).to(torch.int64).clamp_max(
                bin_count - 1
            )
            flat_indices = (
                indices
                + torch.arange(
                    channel_count,
                    dtype=torch.int64,
                    device=field.device,
                )[None, :]
                * bin_count
            ).reshape(-1)
            counts.view(-1).scatter_add_(
                0,
                flat_indices,
                torch.ones_like(flat_indices),
            )
        floating_counts = counts.to(torch.float64)
        histograms.append(
            floating_counts
            / floating_counts.sum(-1, keepdim=True).clamp_min(1.0)
        )
    return torch.stack(tuple(histograms))


def _support_kl(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
) -> torch.Tensor:
    present = target.gt(0.0)
    return torch.where(
        present,
        target
        * (
            target.clamp_min(IMAGE_METRIC_EPSILON).log()
            - reconstruction.clamp_min(IMAGE_METRIC_EPSILON).log()
        ),
        0.0,
    ).sum(-1)


def _spatial_correlation_error(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
) -> torch.Tensor:
    target_values = target.reshape(-1, target.shape[-1]).to(torch.float64)
    reconstruction_values = reconstruction.reshape(
        -1, reconstruction.shape[-1]
    ).to(torch.float64)
    target_centered = target_values - target_values.mean(0, keepdim=True)
    reconstruction_centered = (
        reconstruction_values
        - reconstruction_values.mean(0, keepdim=True)
    )
    numerator = (target_centered * reconstruction_centered).sum(0)
    target_energy = target_centered.square().sum(0)
    reconstruction_energy = reconstruction_centered.square().sum(0)
    denominator = (target_energy * reconstruction_energy).sqrt()
    correlation = torch.where(
        denominator.gt(IMAGE_METRIC_EPSILON),
        numerator / denominator.clamp_min(IMAGE_METRIC_EPSILON),
        target_energy.le(IMAGE_METRIC_EPSILON)
        & reconstruction_energy.le(IMAGE_METRIC_EPSILON),
    ).to(torch.float64)
    return 1.0 - correlation.mean()


def _gradient_cosine_error(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
) -> torch.Tensor:
    target_gradient = torch.cat(
        (
            (target[1:] - target[:-1]).reshape(-1),
            (target[:, 1:] - target[:, :-1]).reshape(-1),
        )
    ).to(torch.float64)
    reconstruction_gradient = torch.cat(
        (
            (reconstruction[1:] - reconstruction[:-1]).reshape(-1),
            (reconstruction[:, 1:] - reconstruction[:, :-1]).reshape(-1),
        )
    ).to(torch.float64)
    denominator = (
        target_gradient.square().sum()
        * reconstruction_gradient.square().sum()
    ).sqrt()
    cosine = torch.where(
        denominator.gt(IMAGE_METRIC_EPSILON),
        (target_gradient * reconstruction_gradient).sum()
        / denominator.clamp_min(IMAGE_METRIC_EPSILON),
        target_gradient.square().sum().le(IMAGE_METRIC_EPSILON)
        & reconstruction_gradient.square().sum().le(IMAGE_METRIC_EPSILON),
    ).to(torch.float64)
    return 1.0 - cosine


def _opponent_histogram_probabilities(
    fields: tuple[torch.Tensor, ...],
    *,
    bin_count: int,
) -> torch.Tensor:
    device = fields[0].device
    flat = torch.cat(tuple(field.reshape(-1, 3) for field in fields), dim=0)
    sizes = torch.tensor(
        tuple(field.numel() // 3 for field in fields),
        dtype=torch.int64,
        device=device,
    )
    finite = torch.nan_to_num(
        flat.to(torch.float32),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    ).clamp(0.0, 1.0)
    red, green, blue = finite.unbind(-1)
    red_green = (0.5 * (red - green + 1.0)).clamp(0.0, 1.0)
    blue_green = (0.5 * (blue - green + 1.0)).clamp(0.0, 1.0)
    bins_sq = bin_count * bin_count
    indices = (
        (red_green * bin_count).to(torch.int64).clamp_max(bin_count - 1)
        * bin_count
        + (blue_green * bin_count).to(torch.int64).clamp_max(bin_count - 1)
    )
    doc_ids = torch.repeat_interleave(
        torch.arange(len(fields), dtype=torch.int64, device=device),
        sizes,
    )
    counts = torch.bincount(
        doc_ids * bins_sq + indices,
        minlength=len(fields) * bins_sq,
    ).reshape(len(fields), bins_sq).to(torch.float64)
    return counts / counts.sum(dim=1, keepdim=True).clamp_min(1.0)


def image_source_form_interpretation(
    source_identities: torch.Tensor,
    target: PackedSampledFields,
    reconstruction: PackedSampledFields,
    *,
    functional: SampledFieldSourceFormFunctional,
    rgb_presentation: PackedScalarLaneToRGBPresentation,
) -> TaskBasisInterpretation:
    """Measure spatial and colour fidelity against full source-authored images."""

    target_documents = packed_sampled_field_documents(target)
    reconstruction_documents = packed_sampled_field_documents(reconstruction)
    rgb_target = sampled_fields_after_scalar_lane_to_rgb(
        target,
        rgb_presentation,
    )
    rgb_reconstruction = sampled_fields_after_scalar_lane_to_rgb(
        reconstruction,
        rgb_presentation,
    )
    rgb_target_documents = packed_sampled_field_documents(rgb_target)
    rgb_reconstruction_documents = packed_sampled_field_documents(
        rgb_reconstruction
    )
    spatial_error = torch.stack(
        tuple(
            _spatial_correlation_error(target_field, reconstruction_field)
            for target_field, reconstruction_field in zip(
                target_documents,
                reconstruction_documents,
                strict=True,
            )
        )
    )
    gradient_error = torch.stack(
        tuple(
            _gradient_cosine_error(target_field, reconstruction_field)
            for target_field, reconstruction_field in zip(
                target_documents,
                reconstruction_documents,
                strict=True,
            )
        )
    )
    target_histograms = rgb_histogram_probabilities(rgb_target_documents)
    reconstruction_histograms = rgb_histogram_probabilities(
        rgb_reconstruction_documents
    )
    rgb_kl = _support_kl(
        target_histograms,
        reconstruction_histograms,
    ).mean(-1)
    rgb_w1 = (
        (target_histograms - reconstruction_histograms)
        .cumsum(-1)
        .abs()
        .sum(-1)
        .mean(-1)
        / RGB_HISTOGRAM_BIN_COUNT
    )
    target_chroma = _opponent_histogram_probabilities(
        rgb_target_documents,
        bin_count=RGB_HISTOGRAM_BIN_COUNT,
    )
    reconstruction_chroma = _opponent_histogram_probabilities(
        rgb_reconstruction_documents,
        bin_count=RGB_HISTOGRAM_BIN_COUNT,
    )
    chroma_kl = _support_kl(target_chroma, reconstruction_chroma)
    document_count = source_identities.shape[0]
    match document_count > 1:
        case True:
            mismatch_offset = max(document_count // 2, 1)
            mismatched_rgb_kl = _support_kl(
                target_histograms.roll(mismatch_offset, dims=0),
                reconstruction_histograms,
            ).mean(-1)
            conditioning = (mismatched_rgb_kl - rgb_kl) / torch.maximum(
                torch.maximum(mismatched_rgb_kl, rgb_kl),
                torch.full_like(rgb_kl, IMAGE_METRIC_EPSILON),
            )
        case False:
            conditioning = torch.full_like(rgb_kl, torch.nan)
    suffix = f"after_{functional.basis_name}"
    interpretation = packed_field_source_form_interpretation(
        source_identities,
        target,
        reconstruction,
        functional=functional,
        additional_compatibility=True,
        additional_document_metrics=(
            (f"spatial_correlation_error_{suffix}", spatial_error),
            (f"gradient_cosine_error_{suffix}", gradient_error),
            (f"color_histogram_w1_{suffix}", rgb_w1),
            (f"color_histogram_kl_{suffix}", rgb_kl),
            (f"chroma_histogram_kl_{suffix}", chroma_kl),
            (f"color_histogram_conditioning_{suffix}", conditioning),
        ),
    )
    return interpretation._replace(
        target=rgb_target,
        reconstruction=rgb_reconstruction,
    )


__all__ = [
    "IMAGE_HISTOGRAM_CHUNK_PIXELS",
    "IMAGE_METRIC_EPSILON",
    "RGB_HISTOGRAM_BIN_COUNT",
    "image_source_form_interpretation",
    "rgb_histogram_probabilities",
    "sampled_fields_after_scalar_lane_to_rgb",
]
