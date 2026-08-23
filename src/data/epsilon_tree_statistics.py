"""Cheap coefficient-native statistics for epsilon zero-tree occupancy.

The training data already pays to arrange coefficients into scale-major Morton
rows.  This module measures the target and reconstructed support laws directly
on those rows.  It never exports a raster, constructs a dense support image, or
adds a feature to the codec.  All outputs are terminal training telemetry.
"""

from collections.abc import Mapping, Sequence
from typing import NamedTuple, cast

import torch

from .epsilon_successor import EpsilonSuccessorTargets


class EpsilonTreeDistribution(NamedTuple):
    """Additive sufficient statistics for a distribution of sparse trees."""

    document_count: torch.Tensor
    occupied_row_histogram: torch.Tensor
    occupied_successor_histogram: torch.Tensor
    conditional_arity_histogram: torch.Tensor
    feature_sums: torch.Tensor
    scale_occupied_row_sums: torch.Tensor
    scale_document_counts: torch.Tensor


def _packed_document_ids(document_offsets: torch.Tensor) -> torch.Tensor:
    counts = document_offsets.diff().to(torch.int64)
    return torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=document_offsets.device,
        ),
        counts,
        output_size=int(document_offsets[-1]),
    )


def _histogram(values: torch.Tensor, bins: int) -> torch.Tensor:
    indices = torch.floor(values.clamp(0.0, 1.0) * bins).to(torch.int64)
    return torch.bincount(
        indices.clamp(max=bins - 1),
        minlength=bins,
    ).to(torch.float32)


def _epsilon_index(
    targets: EpsilonSuccessorTargets,
    relative_epsilon: float,
) -> int:
    coordinates = targets.conditions[0, :, 0]
    requested = coordinates.new_tensor(relative_epsilon).log()
    return int((coordinates - requested).abs().argmin())


def reconstructed_epsilon_successor_targets(
    predictions: Sequence[torch.Tensor],
    training_context: Mapping[str, object],
    *,
    relative_epsilons: tuple[float, ...],
    normalization_epsilon: float,
) -> EpsilonSuccessorTargets:
    """Measure the reconstruction with the authoritative target row framing."""

    scale_valid_counts = cast(
        tuple[torch.Tensor, ...],
        training_context["scale_valid_counts"],
    )
    scale_document_offsets = cast(
        tuple[torch.Tensor, ...],
        training_context["scale_document_offsets"],
    )
    scale_sequence_indices = cast(
        tuple[torch.Tensor, ...],
        training_context["scale_sequence_indices"],
    )
    cells_per_patch = cast(
        tuple[int, ...],
        training_context["cells_per_patch"],
    )
    document_offsets = cast(
        torch.Tensor,
        training_context["content_document_offsets"],
    )
    document_count = document_offsets.shape[0] - 1
    device = predictions[0].device
    square_sums = torch.zeros(
        document_count,
        dtype=torch.float32,
        device=device,
    )
    scalar_counts = torch.zeros_like(square_sums)
    for values, valid_counts, offsets in zip(
        predictions,
        scale_valid_counts,
        scale_document_offsets,
        strict=True,
    ):
        row_counts = offsets.diff().to(torch.int64)
        document_ids = torch.repeat_interleave(
            torch.arange(
                document_count,
                dtype=torch.int64,
                device=device,
            ),
            row_counts,
            output_size=values.shape[0],
        )
        valid = (
            torch.arange(values.shape[-1], device=device)[None, :]
            < valid_counts[:, None]
        ).to(torch.float32)
        square_sums.index_add_(
            0,
            document_ids,
            (values.float().square() * valid).sum(dim=-1),
        )
        scalar_counts.index_add_(0, document_ids, valid.sum(dim=-1))
    rms = (
        square_sums / scalar_counts.clamp_min(1.0)
        + normalization_epsilon * normalization_epsilon
    ).sqrt()

    relative = torch.tensor(
        relative_epsilons,
        dtype=torch.float32,
        device=device,
    )
    total_rows = int(document_offsets[-1])
    masks = torch.zeros(
        total_rows,
        relative.shape[0],
        dtype=torch.int64,
        device=device,
    )
    target_validity = torch.zeros(
        total_rows,
        relative.shape[0],
        dtype=torch.bool,
        device=device,
    )
    rate_ids = torch.zeros(total_rows, dtype=torch.int64, device=device)
    weights = torch.tensor((1, 2, 4, 8), dtype=torch.int64, device=device)
    for rate, (values, valid_counts, offsets, sequence_indices, cells) in enumerate(
        zip(
            predictions,
            scale_valid_counts,
            scale_document_offsets,
            scale_sequence_indices,
            cells_per_patch,
            strict=True,
        )
    ):
        valid = (
            torch.arange(values.shape[-1], device=device)[None, :]
            < valid_counts[:, None]
        )
        groups = values.shape[-1] // cells
        child_magnitude = (
            values.float()
            .abs()
            .reshape(values.shape[0], groups, 4, cells // 4)
            .mul(
                valid.reshape(
                    values.shape[0], groups, 4, cells // 4
                )
            )
            .amax(dim=(1, 3))
        )
        row_rms = rms.repeat_interleave(
            offsets.diff().to(torch.int64),
            output_size=values.shape[0],
        )
        live = child_magnitude[:, None, :].gt(
            row_rms[:, None, None] * relative[None, :, None]
        )
        scale_masks = (
            live.to(torch.int64) * weights[None, None, :]
        ).sum(dim=-1)
        row_valid = valid.any(dim=-1, keepdim=True).expand(
            -1,
            relative.shape[0],
        )
        masks.index_copy_(0, sequence_indices, scale_masks)
        target_validity.index_copy_(0, sequence_indices, row_valid)
        rate_ids.index_fill_(0, sequence_indices, rate)
    return EpsilonSuccessorTargets(
        conditions=relative.log()[None, :, None].expand(
            total_rows,
            -1,
            -1,
        ),
        mask_ids=masks,
        validity=target_validity,
        document_offsets=document_offsets,
        positions=cast(torch.Tensor, training_context["content_positions"]),
        rate_ids=rate_ids,
        rate_count=len(predictions),
    )


def epsilon_tree_distribution(
    targets: EpsilonSuccessorTargets,
    *,
    relative_epsilon: float,
    histogram_bins: int,
    document_selection: torch.Tensor | None = None,
) -> EpsilonTreeDistribution:
    """Reduce per-image occupancy, branching, and depth without a raster."""

    epsilon_index = _epsilon_index(targets, relative_epsilon)
    mask_ids = targets.mask_ids[:, epsilon_index]
    validity = targets.validity[:, epsilon_index]
    document_ids = _packed_document_ids(targets.document_offsets)
    document_count = targets.document_offsets.shape[0] - 1
    selected_documents = (
        torch.ones(
            document_count,
            dtype=torch.bool,
            device=mask_ids.device,
        )
        if document_selection is None
        else document_selection.to(device=mask_ids.device, dtype=torch.bool)
    )
    row_selection = selected_documents.index_select(0, document_ids)
    observed = validity & row_selection
    live = mask_ids.ne(0) & observed
    popcount = torch.tensor(
        tuple(int(value).bit_count() for value in range(16)),
        dtype=torch.float32,
        device=mask_ids.device,
    ).index_select(0, mask_ids)

    row_counts = torch.zeros(
        document_count,
        dtype=torch.float32,
        device=mask_ids.device,
    ).index_add(0, document_ids, observed.to(torch.float32))
    live_counts = torch.zeros_like(row_counts).index_add(
        0,
        document_ids,
        live.to(torch.float32),
    )
    successor_counts = torch.zeros_like(row_counts).index_add(
        0,
        document_ids,
        popcount * observed.to(torch.float32),
    )
    occupied_rows = live_counts / row_counts.clamp_min(1.0)
    occupied_successors = successor_counts / (
        4.0 * row_counts.clamp_min(1.0)
    )
    conditional_arity = successor_counts / live_counts.clamp_min(1.0)
    normalized_arity = conditional_arity / 4.0

    scale_live = torch.zeros(
        document_count * targets.rate_count,
        dtype=torch.float32,
        device=mask_ids.device,
    )
    scale_rows = torch.zeros_like(scale_live)
    flat_scale_ids = document_ids * targets.rate_count + targets.rate_ids
    scale_live.index_add_(0, flat_scale_ids, live.to(torch.float32))
    scale_rows.index_add_(0, flat_scale_ids, observed.to(torch.float32))
    scale_live = scale_live.reshape(document_count, targets.rate_count)
    scale_rows = scale_rows.reshape(document_count, targets.rate_count)
    scale_occupancy = scale_live / scale_rows.clamp_min(1.0)
    active_scales = scale_rows.gt(0) & selected_documents[:, None]
    occupied_scales = scale_live.gt(0)
    rate_coordinates = torch.arange(
        targets.rate_count,
        dtype=torch.float32,
        device=mask_ids.device,
    )
    deepest = (
        occupied_scales.to(torch.float32) * rate_coordinates[None, :]
    ).amax(dim=-1) / max(targets.rate_count - 1, 1)

    selected_rows = occupied_rows[selected_documents]
    selected_successors = occupied_successors[selected_documents]
    selected_arity = normalized_arity[selected_documents]
    return EpsilonTreeDistribution(
        document_count=selected_documents.sum().to(torch.float32),
        occupied_row_histogram=_histogram(
            selected_rows,
            histogram_bins,
        ),
        occupied_successor_histogram=_histogram(
            selected_successors,
            histogram_bins,
        ),
        conditional_arity_histogram=_histogram(
            selected_arity,
            histogram_bins,
        ),
        feature_sums=torch.stack(
            (
                selected_rows.sum(),
                selected_successors.sum(),
                conditional_arity[selected_documents].sum(),
                deepest[selected_documents].sum(),
            )
        ),
        scale_occupied_row_sums=(
            scale_occupancy * active_scales.to(scale_occupancy.dtype)
        ).sum(dim=0),
        scale_document_counts=active_scales.sum(dim=0).to(torch.float32),
    )


def add_epsilon_tree_distributions(
    left: EpsilonTreeDistribution,
    right: EpsilonTreeDistribution,
) -> EpsilonTreeDistribution:
    """Combine independently packed observations exactly."""

    return EpsilonTreeDistribution(
        *(left_value + right_value for left_value, right_value in zip(left, right))
    )


def _probability(histogram: torch.Tensor) -> torch.Tensor:
    return histogram / histogram.sum().clamp_min(1.0)


def _jensen_shannon(
    left_histogram: torch.Tensor,
    right_histogram: torch.Tensor,
) -> torch.Tensor:
    left = _probability(left_histogram)
    right = _probability(right_histogram)
    middle = 0.5 * (left + right)
    left_term = torch.where(
        left.gt(0.0),
        left * (left / middle.clamp_min(torch.finfo(left.dtype).tiny)).log(),
        torch.zeros_like(left),
    )
    right_term = torch.where(
        right.gt(0.0),
        right * (right / middle.clamp_min(torch.finfo(right.dtype).tiny)).log(),
        torch.zeros_like(right),
    )
    return 0.5 * (left_term.sum() + right_term.sum())


def _histogram_wasserstein(
    left_histogram: torch.Tensor,
    right_histogram: torch.Tensor,
) -> torch.Tensor:
    left = _probability(left_histogram)
    right = _probability(right_histogram)
    return (left.cumsum(0) - right.cumsum(0)).abs().mean()


def compare_epsilon_tree_distributions(
    target: EpsilonTreeDistribution,
    reconstruction: EpsilonTreeDistribution,
) -> dict[str, object]:
    """Expose interpretable moments and symmetric distribution divergences."""

    target_means = target.feature_sums / target.document_count.clamp_min(1.0)
    reconstruction_means = (
        reconstruction.feature_sums
        / reconstruction.document_count.clamp_min(1.0)
    )
    target_scale = target.scale_occupied_row_sums / (
        target.scale_document_counts.clamp_min(1.0)
    )
    reconstruction_scale = reconstruction.scale_occupied_row_sums / (
        reconstruction.scale_document_counts.clamp_min(1.0)
    )
    return {
        "document_count": target.document_count,
        "target_feature_means": target_means,
        "reconstruction_feature_means": reconstruction_means,
        "target_scale_occupied_row_fraction": target_scale,
        "reconstruction_scale_occupied_row_fraction": reconstruction_scale,
        "scale_occupancy_l1": (target_scale - reconstruction_scale).abs().mean(),
        "occupied_row_js_nats": _jensen_shannon(
            target.occupied_row_histogram,
            reconstruction.occupied_row_histogram,
        ),
        "occupied_row_wasserstein": _histogram_wasserstein(
            target.occupied_row_histogram,
            reconstruction.occupied_row_histogram,
        ),
        "occupied_successor_js_nats": _jensen_shannon(
            target.occupied_successor_histogram,
            reconstruction.occupied_successor_histogram,
        ),
        "conditional_arity_js_nats": _jensen_shannon(
            target.conditional_arity_histogram,
            reconstruction.conditional_arity_histogram,
        ),
        "target_occupied_row_histogram": _probability(
            target.occupied_row_histogram
        ),
        "reconstruction_occupied_row_histogram": _probability(
            reconstruction.occupied_row_histogram
        ),
    }


__all__ = [
    "EpsilonTreeDistribution",
    "add_epsilon_tree_distributions",
    "compare_epsilon_tree_distributions",
    "epsilon_tree_distribution",
    "reconstructed_epsilon_successor_targets",
]
