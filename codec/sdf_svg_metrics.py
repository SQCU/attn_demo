"""Signed-distance and vector-contour transport metrics for image codecs.

This is an evaluation metric, not an image featurizer used by a codec.  Each
target image defines several scalar colour fields and absolute iso-values.  The
same fields and iso-values are then applied to its reconstruction:

    RGB field -> binary sublevel volume -> signed distance field -> SVG contour

The numeric report keeps the failure modes separate:

* contour W1 compares the arclength measures of vectorized zero contours;
* volume W1 compares the filled-region measures;
* perimeter and area mismatches retain mass information discarded by balanced
  Wasserstein distances;
* SDF L1 measures signed interior/exterior displacement directly.

All coordinates are normalized by the image's longest side.  Identity therefore
scores exactly zero (up to floating-point roundoff) at every resolution and
aspect ratio, while a missing foreground receives explicit empty-measure
penalties instead of being mistaken for a contour with zero cost.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.ndimage import distance_transform_edt, grey_closing, uniform_filter
from scipy.stats import wasserstein_distance


_BASE_LOWER_IS_BETTER = {
    "sdf_svg_transport_distance",
    "sdf_svg_contour_transport",
    "sdf_svg_contour_w1",
    "sdf_svg_perimeter_mismatch",
    "sdf_svg_volume_transport",
    "sdf_svg_volume_w1",
    "sdf_svg_area_mismatch",
    "sdf_svg_sdf_l1",
}
LOWER_IS_BETTER = _BASE_LOWER_IS_BETTER | {
    f"boundary_{name}" for name in _BASE_LOWER_IS_BETTER
} | {
    f"texture_{name}" for name in _BASE_LOWER_IS_BETTER
} | {
    f"texture_envelope_{name}" for name in _BASE_LOWER_IS_BETTER
} | {
    f"texture_region_{name}" for name in _BASE_LOWER_IS_BETTER
} | {
    f"texture_partition_{name}" for name in _BASE_LOWER_IS_BETTER
} | {
    f"texture_structure_{name}" for name in _BASE_LOWER_IS_BETTER
}


@dataclass
class GeometrySlice:
    """One target-defined scalar iso-surface and its reconstruction."""

    name: str
    threshold: float
    target_mask: np.ndarray
    reconstruction_mask: np.ndarray
    target_sdf: np.ndarray
    reconstruction_sdf: np.ndarray
    target_segments: np.ndarray
    reconstruction_segments: np.ndarray
    statistics: dict[str, float]


@dataclass
class ImageGeometry:
    """Complete SDF/vector evaluation for one reconstruction pair."""

    height: int
    width: int
    slices: list[GeometrySlice]
    statistics: dict[str, float]

    def representative_slice(self) -> GeometrySlice:
        """Choose a non-degenerate foreground slice for a diagnostic figure."""
        if not self.slices:
            raise ValueError("image geometry has no scalar slices")

        def score(item: GeometrySlice) -> tuple[float, float]:
            foreground = float(item.target_mask.mean())
            nontrivial = 1.0 - abs(2.0 * foreground - 1.0)
            preference = 1.0 if item.name.startswith("foreground") else 0.0
            return preference + nontrivial, -abs(foreground - 0.35)

        return max(self.slices, key=score)

    def representative_boundary_slice(self) -> GeometrySlice:
        """Choose a non-degenerate normalized colour-boundary slice."""
        boundary = [
            item for item in self.slices if item.name.startswith("boundary_")
        ]
        if not boundary:
            return self.representative_slice()

        def score(item: GeometrySlice) -> tuple[float, float]:
            support = float(item.target_mask.mean())
            return 1.0 - abs(2.0 * support - 1.0), -abs(support - 0.1)

        return max(boundary, key=score)

    def representative_texture_slice(self) -> GeometrySlice:
        """Choose a non-degenerate multiscale texture-support slice."""
        texture = [
            item
            for item in self.slices
            if item.name.startswith("texture_rgb_radius")
        ]
        if not texture:
            return self.representative_boundary_slice()

        def score(item: GeometrySlice) -> tuple[int, float, float]:
            support = float(item.target_mask.mean())
            radius = int(
                item.name.split("radius", 1)[1].split("_level", 1)[0]
            )
            return (
                radius,
                1.0 - abs(2.0 * support - 1.0),
                -abs(support - 0.25),
            )

        return max(texture, key=score)

    def representative_texture_envelope_slice(self) -> GeometrySlice:
        """Choose the joint carrier-scale-invariant texture envelope."""
        envelope = [
            item
            for item in self.slices
            if item.name.startswith("texture_envelope_")
        ]
        if not envelope:
            return self.representative_texture_slice()

        def score(item: GeometrySlice) -> tuple[float, float]:
            support = float(item.target_mask.mean())
            return 1.0 - abs(2.0 * support - 1.0), -abs(support - 0.25)

        return max(envelope, key=score)

    def representative_texture_region_slice(self) -> GeometrySlice:
        """Choose the carrier-period-tolerant texture-region slice."""
        region = [
            item
            for item in self.slices
            if item.name.startswith("texture_region_")
        ]
        if not region:
            return self.representative_texture_envelope_slice()

        def score(item: GeometrySlice) -> tuple[float, float]:
            support = float(item.target_mask.mean())
            return 1.0 - abs(2.0 * support - 1.0), -abs(support - 0.25)

        return max(region, key=score)

    def representative_texture_partition_slice(self) -> GeometrySlice:
        """Choose the image-scale-adaptive texture-partition slice."""
        partition = [
            item
            for item in self.slices
            if item.name.startswith("texture_partition_")
        ]
        if not partition:
            return self.representative_texture_region_slice()

        def score(item: GeometrySlice) -> tuple[float, float]:
            support = float(item.target_mask.mean())
            return 1.0 - abs(2.0 * support - 1.0), -abs(support - 0.25)

        return max(partition, key=score)

    def representative_texture_structure_slice(self) -> GeometrySlice:
        """Choose a large-window local-structure coordinate slice."""
        structure = [
            item
            for item in self.slices
            if item.name.startswith("texture_structure_")
        ]
        if not structure:
            return self.representative_texture_partition_slice()

        def score(item: GeometrySlice) -> tuple[float, float]:
            support = float(item.target_mask.mean())
            return 1.0 - abs(2.0 * support - 1.0), -abs(support - 0.5)

        return max(structure, key=score)


@dataclass(frozen=True)
class TargetGeometrySlice:
    """One reusable target scalar iso-surface."""

    name: str
    threshold: float
    mask: np.ndarray
    sdf: np.ndarray
    segments: np.ndarray


@dataclass(frozen=True)
class TargetImageGeometry:
    """Target-only geometry shared by every reconstruction rate."""

    image: np.ndarray
    border: np.ndarray
    fields: dict[str, np.ndarray]
    slices: tuple[TargetGeometrySlice, ...]
    texture_radii: tuple[int, ...]


def _as_hwc(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("one image must have rank three")
    if values.shape[0] == 3:
        values = np.moveaxis(values, 0, -1)
    if values.shape[-1] != 3:
        raise ValueError("one image must have three colour channels")
    return np.clip(values, 0.0, 1.0)


def _border_colour(target: np.ndarray) -> np.ndarray:
    border = np.concatenate(
        (
            target[0],
            target[-1],
            target[1:-1, 0],
            target[1:-1, -1],
        ),
        axis=0,
    )
    return np.median(border, axis=0)


def _scalar_fields(
    image: np.ndarray,
    *,
    target_border: np.ndarray,
    texture_radii: tuple[int, ...],
    field_names: tuple[str, ...] | None,
) -> dict[str, np.ndarray]:
    red, green, blue = np.moveaxis(image, -1, 0)
    basic = {
        "foreground": np.linalg.norm(
            image - target_border[None, None, :],
            axis=-1,
        ) / math.sqrt(3.0),
        "luma": 0.2126 * red + 0.7152 * green + 0.0722 * blue,
        "red_green": 0.5 * (red - green),
        "blue_yellow": 0.5 * blue - 0.25 * (red + green),
        "boundary_rgb": _normalized_colour_boundary(image),
    }
    configured_texture_names = tuple(
        f"texture_rgb_radius{radius}" for radius in texture_radii
    )
    requested = (
        set(basic)
        | set(configured_texture_names)
        | {
            "texture_envelope_rgb",
            "texture_region_rgb",
            "texture_partition_rgb",
            "texture_structure_axis",
            "texture_structure_diagonal",
        }
        if field_names is None
        else set(field_names)
    )
    fields = {
        name: value for name, value in basic.items() if name in requested
    }
    requested_texture_radii = {
        int(name.rsplit("radius", 1)[1])
        for name in requested
        if name.startswith("texture_rgb_radius")
    }
    need_configured_texture = bool(
        requested
        & {
            "texture_envelope_rgb",
            "texture_region_rgb",
            "texture_partition_rgb",
        }
    )
    if need_configured_texture:
        requested_texture_radii.update(texture_radii)
    partition_radii = _texture_partition_radii(
        image.shape[:2],
        texture_radii,
    )
    if "texture_partition_rgb" in requested:
        requested_texture_radii.update(partition_radii)
    texture_fields = {
        f"texture_rgb_radius{radius}": _normalized_texture_energy(
            image,
            radius,
        )
        for radius in sorted(requested_texture_radii)
    }
    fields.update(
        {
            name: value
            for name, value in texture_fields.items()
            if name in requested
        }
    )
    if "texture_envelope_rgb" in requested:
        fields["texture_envelope_rgb"] = np.maximum.reduce(tuple(
            texture_fields[f"texture_rgb_radius{radius}"]
            for radius in texture_radii
        ))
    if "texture_region_rgb" in requested:
        fields["texture_region_rgb"] = _texture_region_occupancy(
            texture_fields,
            texture_radii,
        )
    if "texture_partition_rgb" in requested:
        fields["texture_partition_rgb"] = _texture_region_occupancy(
            texture_fields,
            partition_radii,
        )
    if requested & {
        "texture_structure_axis",
        "texture_structure_diagonal",
    }:
        structure_axis, structure_diagonal = _texture_structure_coordinates(
            image,
            partition_radii[-1],
        )
        if "texture_structure_axis" in requested:
            fields["texture_structure_axis"] = structure_axis
        if "texture_structure_diagonal" in requested:
            fields["texture_structure_diagonal"] = structure_diagonal
    return fields


def _texture_partition_radii(
    shape: tuple[int, int],
    texture_radii: tuple[int, ...],
) -> tuple[int, ...]:
    """Extend metric scales through one quarter of the shorter image side.

    Fixed pixel radii measure carrier-frequency acquisition. They cannot answer
    the separate support question once a reconstructed block is wider than the
    largest window: its constant interior disappears before closing can fill
    it. The partition field retains every configured radius and adds a dyadic
    image-relative tail. Historical texture fields remain unchanged.
    """
    limit = max(1, min(int(shape[0]), int(shape[1])) // 4)
    radii = set(int(radius) for radius in texture_radii)
    radius = 1
    while radius <= limit:
        radii.add(radius)
        radius *= 2
    return tuple(sorted(radii))


def _normalized_colour_boundary(image: np.ndarray) -> np.ndarray:
    """Amplitude-invariant local RGB boundary strength.

    Histogram metrics retain colour magnitude and proportion.  This field asks
    the complementary spatial question: where does colour change?  Each edge
    contributes to both adjacent cells, and independent robust normalization
    lets a dim but correctly placed boundary remain visible while constant
    monochrome output remains an exact zero field.
    """
    horizontal = np.linalg.norm(image[:, 1:] - image[:, :-1], axis=-1)
    vertical = np.linalg.norm(image[1:] - image[:-1], axis=-1)
    strength = np.zeros(image.shape[:2], dtype=np.float32)
    np.maximum(strength[:, :-1], horizontal, out=strength[:, :-1])
    np.maximum(strength[:, 1:], horizontal, out=strength[:, 1:])
    np.maximum(strength[:-1], vertical, out=strength[:-1])
    np.maximum(strength[1:], vertical, out=strength[1:])
    scale = float(np.quantile(strength, 0.98))
    if scale <= 1e-12:
        return strength
    return np.clip(strength / scale, 0.0, 1.0)


def _normalized_texture_energy(
    image: np.ndarray,
    radius: int,
) -> np.ndarray:
    """Return amplitude-invariant RGB texture support at one spatial scale.

    A local RGB jump field describes every edge independently.  That loses the
    region semantics visible in coarse and blocky reconstructions: a textured
    patch is represented by a cloud of internal edges, while its enclosing
    boundary is absent.  Local second central moments instead fill the region
    in which colour varies.  Thresholding that scalar support and taking its
    SDF therefore exposes the boundary between smooth and textured regions.

    Target and reconstruction fields are normalized independently so the
    geometry metric remains complementary to the colour-amplitude metrics.
    Exact monochrome output still has zero support at every scale.
    """
    window = 2 * int(radius) + 1
    mean = uniform_filter(
        image,
        size=(window, window, 1),
        mode="reflect",
    )
    second_moment = uniform_filter(
        image * image,
        size=(window, window, 1),
        mode="reflect",
    )
    channel_variance = np.maximum(second_moment - mean * mean, 0.0)
    energy = np.sqrt(channel_variance.sum(axis=-1)).astype(
        np.float32,
        copy=False,
    )
    scale = float(np.quantile(energy, 0.98))
    if scale <= 1e-12:
        return energy
    return np.clip(energy / scale, 0.0, 1.0)


def _texture_structure_coordinates(
    image: np.ndarray,
    radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Describe coarse local texture orientation without its carrier period.

    Texture support is a scalar and consequently cannot distinguish two
    textured regions with equal variance.  This large-window RGB structure
    tensor supplies two signed coordinates of the local gradient covariance:

        axis     = (E[dx^2] - E[dy^2]) / E[|gradient|^2]
        diagonal = 2 E[dx dy] / E[|gradient|^2]

    Multiplication by normalized gradient energy sends smooth regions to the
    origin.  The window spans one quarter of the shorter metric dimension, so
    fine and blocky realizations of the same oriented region approach the same
    coordinates while a genuine partition between textures remains.  Existing
    per-radius fields retain accountability for the carrier-frequency error.
    """
    dx = np.zeros_like(image, dtype=np.float32)
    dy = np.zeros_like(image, dtype=np.float32)
    dx[:, :-1] = image[:, 1:] - image[:, :-1]
    dy[:-1] = image[1:] - image[:-1]
    xx = np.square(dx).sum(axis=-1)
    yy = np.square(dy).sum(axis=-1)
    xy = (dx * dy).sum(axis=-1)
    window = 2 * int(radius) + 1
    xx = uniform_filter(xx, size=window, mode="reflect")
    yy = uniform_filter(yy, size=window, mode="reflect")
    xy = uniform_filter(xy, size=window, mode="reflect")
    trace = np.maximum(xx + yy, 0.0)
    scale = float(np.quantile(trace, 0.98))
    if scale <= 1e-12:
        empty = np.zeros(image.shape[:2], dtype=np.float32)
        return empty, empty.copy()
    reliability = np.clip(trace / scale, 0.0, 1.0)
    denominator = np.maximum(trace, scale * 1e-6)
    axis = reliability * (xx - yy) / denominator
    diagonal = reliability * (2.0 * xy) / denominator
    return (
        np.clip(axis, -1.0, 1.0).astype(np.float32, copy=False),
        np.clip(diagonal, -1.0, 1.0).astype(np.float32, copy=False),
    )


def _texture_region_occupancy(
    texture_fields: dict[str, np.ndarray],
    texture_radii: tuple[int, ...],
) -> np.ndarray:
    """Fill carrier-phase gaps without erasing the texture-region boundary.

    The historical texture envelope takes a pointwise maximum across local
    variance scales.  A coarse carrier can still leave periodic holes in that
    envelope because the interior of each reconstructed block is locally
    constant.  Grey closing each scale with its own analysis window fills
    those carrier-sized holes while leaving a straight smooth/textured region
    boundary in place.  Taking the union only after closing makes the field
    tolerant to carrier period without making it tolerant to misplaced or
    globally hallucinated texture.

    This is terminal evaluation geometry.  It is never supplied to a codec.
    """
    closed = tuple(
        grey_closing(
            texture_fields[f"texture_rgb_radius{radius}"],
            size=(2 * int(radius) + 1, 2 * int(radius) + 1),
            mode="reflect",
        ).astype(np.float32, copy=False)
        for radius in texture_radii
    )
    return np.maximum.reduce(closed).astype(np.float32, copy=False)


def _thresholds(
    target: np.ndarray,
    fractions: tuple[float, ...],
    *,
    eps: float,
) -> tuple[float, ...]:
    low, high = np.quantile(target, (0.02, 0.98))
    if high - low <= eps:
        return (float(0.5 * (low + high)),)
    return tuple(float(low + fraction * (high - low)) for fraction in fractions)


def signed_distance(mask: np.ndarray) -> np.ndarray:
    """Return an SDF normalized to ``[-1, 1]`` by the raster diagonal."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("an SDF mask must be two-dimensional")
    if not mask.any():
        return np.ones(mask.shape, dtype=np.float32)
    if mask.all():
        return -np.ones(mask.shape, dtype=np.float32)
    outside = distance_transform_edt(~mask)
    inside = distance_transform_edt(mask)
    diagonal = math.hypot(*mask.shape)
    return np.clip((outside - inside) / diagonal, -1.0, 1.0).astype(
        np.float32
    )


def marching_squares_segments(sdf: np.ndarray) -> np.ndarray:
    """Vectorize the SDF zero sublevel boundary in source-pixel coordinates.

    A binary SDF's zero set lies on pixel-cell boundaries.  Extracting all
    horizontal and vertical sign changes in two array operations is the exact
    polygonization of that raster volume and avoids a Python loop over cells.
    The historical function name is retained for callers that used the earlier
    interpolating implementation.
    """
    sdf = np.asarray(sdf, dtype=np.float32)
    if sdf.ndim != 2:
        raise ValueError("marching squares expects a two-dimensional SDF")
    mask = sdf < 0.0
    if not mask.any():
        return np.empty((0, 2, 2), dtype=np.float32)

    height, width = mask.shape
    padded_x = np.pad(mask, ((0, 0), (1, 1)), constant_values=False)
    vertical = padded_x[:, 1:] != padded_x[:, :-1]
    rows, columns = np.nonzero(vertical)
    vertical_segments = np.stack(
        (
            np.stack((columns, rows), axis=-1),
            np.stack((columns, rows + 1), axis=-1),
        ),
        axis=1,
    )

    padded_y = np.pad(mask, ((1, 1), (0, 0)), constant_values=False)
    horizontal = padded_y[1:] != padded_y[:-1]
    rows, columns = np.nonzero(horizontal)
    horizontal_segments = np.stack(
        (
            np.stack((columns, rows), axis=-1),
            np.stack((columns + 1, rows), axis=-1),
        ),
        axis=1,
    )
    return np.concatenate(
        (vertical_segments, horizontal_segments),
        axis=0,
    ).astype(np.float32, copy=False)


@lru_cache(maxsize=16)
def _directions(count: int) -> np.ndarray:
    if count < 2:
        raise ValueError("sliced transport needs at least two directions")
    angles = (np.arange(count, dtype=np.float64) + 0.5) * (math.pi / count)
    return np.stack((np.cos(angles), np.sin(angles)), axis=-1)


@lru_cache(maxsize=16)
def _normalized_grid(height: int, width: int) -> np.ndarray:
    longest = float(max(height, width))
    yy, xx = np.meshgrid(
        (np.arange(height, dtype=np.float64) + 0.5) / longest,
        (np.arange(width, dtype=np.float64) + 0.5) / longest,
        indexing="ij",
    )
    return np.stack((xx, yy), axis=-1)


def _normalized_segments(
    segments: np.ndarray,
    height: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not len(segments):
        return np.empty((0, 2), dtype=np.float64), np.empty(0)
    longest = float(max(height, width))
    normalized = segments.astype(np.float64, copy=True)
    normalized[..., 0] = normalized[..., 0] / longest
    normalized[..., 1] = normalized[..., 1] / longest
    vectors = normalized[:, 1] - normalized[:, 0]
    lengths = np.linalg.norm(vectors, axis=-1)
    valid = lengths > 1e-12
    return normalized[valid].mean(axis=1), lengths[valid]


def _sliced_w1(
    first_points: np.ndarray,
    second_points: np.ndarray,
    *,
    first_weights: np.ndarray | None,
    second_weights: np.ndarray | None,
    directions: int,
) -> float:
    if not len(first_points) and not len(second_points):
        return 0.0
    if not len(first_points) or not len(second_points):
        return 1.0
    distances = [
        wasserstein_distance(
            (
                first_points[:, 0] * direction[0]
                + first_points[:, 1] * direction[1]
            ),
            (
                second_points[:, 0] * direction[0]
                + second_points[:, 1] * direction[1]
            ),
            u_weights=first_weights,
            v_weights=second_weights,
        )
        for direction in _directions(directions)
    ]
    # With longest-side coordinates the maximum possible Euclidean distance is
    # at most sqrt(2); use the same normalization for every aspect ratio.
    return float(np.mean(distances) / math.sqrt(2.0))


def _slice_statistics(
    target_mask: np.ndarray,
    reconstruction_mask: np.ndarray,
    target_sdf: np.ndarray,
    reconstruction_sdf: np.ndarray,
    target_segments: np.ndarray,
    reconstruction_segments: np.ndarray,
    *,
    directions: int,
) -> dict[str, float]:
    height, width = target_mask.shape
    target_points, target_lengths = _normalized_segments(
        target_segments,
        height,
        width,
    )
    reconstruction_points, reconstruction_lengths = _normalized_segments(
        reconstruction_segments,
        height,
        width,
    )
    contour_w1 = _sliced_w1(
        target_points,
        reconstruction_points,
        first_weights=target_lengths if len(target_lengths) else None,
        second_weights=(
            reconstruction_lengths if len(reconstruction_lengths) else None
        ),
        directions=directions,
    )
    target_perimeter = float(target_lengths.sum())
    reconstruction_perimeter = float(reconstruction_lengths.sum())
    perimeter_mismatch = abs(
        target_perimeter - reconstruction_perimeter
    ) / max(target_perimeter + reconstruction_perimeter, 1e-12)

    grid = _normalized_grid(height, width)
    target_volume = grid[target_mask]
    reconstruction_volume = grid[reconstruction_mask]
    volume_w1 = _sliced_w1(
        target_volume,
        reconstruction_volume,
        first_weights=None,
        second_weights=None,
        directions=directions,
    )
    target_area = float(target_mask.mean())
    reconstruction_area = float(reconstruction_mask.mean())
    area_mismatch = abs(target_area - reconstruction_area)
    sdf_l1 = float(np.abs(target_sdf - reconstruction_sdf).mean() * 0.5)

    contour_transport = 0.5 * (contour_w1 + perimeter_mismatch)
    volume_transport = 0.5 * (volume_w1 + area_mismatch)
    transport = (contour_transport + volume_transport + sdf_l1) / 3.0
    return {
        "sdf_svg_transport_distance": transport,
        "sdf_svg_contour_transport": contour_transport,
        "sdf_svg_contour_w1": contour_w1,
        "sdf_svg_perimeter_mismatch": perimeter_mismatch,
        "sdf_svg_volume_transport": volume_transport,
        "sdf_svg_volume_w1": volume_w1,
        "sdf_svg_area_mismatch": area_mismatch,
        "sdf_svg_sdf_l1": sdf_l1,
    }


def prepare_target_geometry(
    target: np.ndarray,
    *,
    level_fractions: tuple[float, ...] = (0.25, 0.5, 0.75),
    texture_radii: tuple[int, ...] = (1, 2, 4, 8),
    field_names: tuple[str, ...] | None = None,
    eps: float = 1e-6,
) -> TargetImageGeometry:
    """Prepare target geometry once for every reconstruction rate."""

    if not level_fractions or any(
        not 0.0 < fraction < 1.0 for fraction in level_fractions
    ):
        raise ValueError("SDF level fractions must lie strictly between zero and one")
    target = _as_hwc(target)
    border = _border_colour(target)
    target_fields = _scalar_fields(
        target,
        target_border=border,
        texture_radii=texture_radii,
        field_names=field_names,
    )
    slices = []
    for field_name, target_field in target_fields.items():
        for level_index, threshold in enumerate(
            _thresholds(target_field, level_fractions, eps=eps)
        ):
            target_mask = target_field >= threshold
            target_sdf = signed_distance(target_mask)
            target_segments = marching_squares_segments(target_sdf)
            slices.append(
                TargetGeometrySlice(
                    name=f"{field_name}_level{level_index}",
                    threshold=threshold,
                    mask=target_mask,
                    sdf=target_sdf,
                    segments=target_segments,
                )
            )

    return TargetImageGeometry(
        image=target,
        border=border,
        fields=target_fields,
        slices=tuple(slices),
        texture_radii=texture_radii,
    )


def analyze_prepared_image_geometry(
    reconstruction: np.ndarray,
    target: TargetImageGeometry,
    *,
    directions: int = 16,
) -> ImageGeometry:
    """Evaluate one reconstruction against reusable target geometry."""

    reconstruction = _as_hwc(reconstruction)
    if reconstruction.shape != target.image.shape:
        raise ValueError("reconstruction and target shapes must match")
    height, width = target.image.shape[:2]
    reconstruction_fields = _scalar_fields(
        reconstruction,
        target_border=target.border,
        texture_radii=target.texture_radii,
        field_names=tuple(target.fields),
    )
    slices = []
    for target_slice in target.slices:
        field_name = target_slice.name.rsplit("_level", 1)[0]
        reconstruction_mask = (
            reconstruction_fields[field_name] >= target_slice.threshold
        )
        reconstruction_sdf = signed_distance(reconstruction_mask)
        reconstruction_segments = marching_squares_segments(
            reconstruction_sdf
        )
        statistics = _slice_statistics(
            target_slice.mask,
            reconstruction_mask,
            target_slice.sdf,
            reconstruction_sdf,
            target_slice.segments,
            reconstruction_segments,
            directions=directions,
        )
        slices.append(
            GeometrySlice(
                name=target_slice.name,
                threshold=target_slice.threshold,
                target_mask=target_slice.mask,
                reconstruction_mask=reconstruction_mask,
                target_sdf=target_slice.sdf,
                reconstruction_sdf=reconstruction_sdf,
                target_segments=target_slice.segments,
                reconstruction_segments=reconstruction_segments,
                statistics=statistics,
            )
        )

    ordinary = [
        item
        for item in slices
        if not item.name.startswith(
            ("boundary_", "texture_", "texture_envelope_")
        )
    ]
    boundary = [
        item for item in slices if item.name.startswith("boundary_")
    ]
    texture = [
        item
        for item in slices
        if item.name.startswith("texture_rgb_radius")
    ]
    texture_envelope = [
        item
        for item in slices
        if item.name.startswith("texture_envelope_")
    ]
    texture_region = [
        item
        for item in slices
        if item.name.startswith("texture_region_")
    ]
    texture_partition = [
        item
        for item in slices
        if item.name.startswith("texture_partition_")
    ]
    texture_structure = [
        item
        for item in slices
        if item.name.startswith("texture_structure_")
    ]
    means = {
        name: float(np.mean([item.statistics[name] for item in ordinary]))
        for name in sorted(_BASE_LOWER_IS_BETTER)
    }
    means.update(
        {
            f"boundary_{name}": float(
                np.mean([item.statistics[name] for item in boundary])
            )
            for name in sorted(_BASE_LOWER_IS_BETTER)
        }
    )
    means.update(
        {
            f"texture_{name}": float(
                np.mean([item.statistics[name] for item in texture])
            )
            for name in sorted(_BASE_LOWER_IS_BETTER)
        }
    )
    means.update(
        {
            f"texture_envelope_{name}": float(
                np.mean(
                    [item.statistics[name] for item in texture_envelope]
                )
            )
            for name in sorted(_BASE_LOWER_IS_BETTER)
        }
    )
    means.update(
        {
            f"texture_region_{name}": float(
                np.mean([item.statistics[name] for item in texture_region])
            )
            for name in sorted(_BASE_LOWER_IS_BETTER)
        }
    )
    means.update(
        {
            f"texture_partition_{name}": float(
                np.mean(
                    [item.statistics[name] for item in texture_partition]
                )
            )
            for name in sorted(_BASE_LOWER_IS_BETTER)
        }
    )
    means.update(
        {
            f"texture_structure_{name}": float(
                np.mean(
                    [item.statistics[name] for item in texture_structure]
                )
            )
            for name in sorted(_BASE_LOWER_IS_BETTER)
        }
    )
    means["sdf_svg_slice_count"] = float(len(ordinary))
    return ImageGeometry(
        height=height,
        width=width,
        slices=slices,
        statistics=means,
    )


def analyze_image_geometry(
    reconstruction: np.ndarray,
    target: np.ndarray,
    *,
    level_fractions: tuple[float, ...] = (0.25, 0.5, 0.75),
    texture_radii: tuple[int, ...] = (1, 2, 4, 8),
    directions: int = 16,
    eps: float = 1e-6,
) -> ImageGeometry:
    """Evaluate one reconstruction and retain its vectorized diagnostic data."""

    return analyze_prepared_image_geometry(
        reconstruction,
        prepare_target_geometry(
            target,
            level_fractions=level_fractions,
            texture_radii=texture_radii,
            eps=eps,
        ),
        directions=directions,
    )


def evaluate_geometry_batch(
    reconstructions: np.ndarray,
    targets: np.ndarray,
    *,
    level_fractions: tuple[float, ...] = (0.25, 0.5, 0.75),
    texture_radii: tuple[int, ...] = (1, 2, 4, 8),
    directions: int = 16,
    workers: int = 0,
) -> dict[str, np.ndarray]:
    """Evaluate ``[rate, image, 3, H, W]`` reconstructions on CPU.

    The caller should downsample and transfer one stacked tensor from the
    accelerator before invoking this function.  CPU work is parallelized only
    after that transfer, avoiding a device synchronization per metric.
    """
    reconstructions = np.asarray(reconstructions, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    if reconstructions.ndim != 5 or targets.ndim != 4:
        raise ValueError(
            "expected reconstructions [rate,image,3,H,W] and targets [image,3,H,W]"
        )
    if reconstructions.shape[1:] != targets.shape:
        raise ValueError("reconstruction and target batch shapes must agree")

    rates, images = reconstructions.shape[:2]

    def evaluate(index: tuple[int, int]) -> tuple[int, int, dict[str, float]]:
        rate, image = index
        result = analyze_image_geometry(
            reconstructions[rate, image],
            targets[image],
            level_fractions=level_fractions,
            texture_radii=texture_radii,
            directions=directions,
        )
        return rate, image, result.statistics

    indices = [(rate, image) for rate in range(rates) for image in range(images)]
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(evaluate, indices))
    else:
        results = [evaluate(index) for index in indices]

    names = sorted(LOWER_IS_BETTER)
    values = {
        name: np.zeros((rates, images), dtype=np.float64)
        for name in names
    }
    slice_counts = np.zeros((rates, images), dtype=np.float64)
    for rate, image, statistics in results:
        for name in names:
            values[name][rate, image] = statistics[name]
        slice_counts[rate, image] = statistics["sdf_svg_slice_count"]
    values["sdf_svg_slice_count"] = slice_counts
    return values


def evaluate_geometry_ragged(
    reconstructions: Sequence[Sequence[np.ndarray]],
    targets: Sequence[np.ndarray],
    *,
    level_fractions: tuple[float, ...],
    texture_radii: tuple[int, ...],
    field_names: tuple[str, ...] | None = None,
    directions: int,
    workers: int,
    eps: float,
) -> dict[str, np.ndarray]:
    """Evaluate native-shape terminal exports without rectangular stacking."""

    target_images = tuple(
        np.asarray(target, dtype=np.float32) for target in targets
    )
    reconstruction_rates = tuple(
        tuple(
            np.asarray(reconstruction, dtype=np.float32)
            for reconstruction in rate
        )
        for rate in reconstructions
    )
    rates = len(reconstruction_rates)
    images = len(target_images)
    prepared_targets = tuple(
        prepare_target_geometry(
            target,
            level_fractions=level_fractions,
            texture_radii=texture_radii,
            field_names=field_names,
            eps=eps,
        )
        for target in target_images
    )

    def evaluate(index: tuple[int, int]) -> tuple[int, int, dict[str, float]]:
        rate, image = index
        result = analyze_prepared_image_geometry(
            reconstruction_rates[rate][image],
            prepared_targets[image],
            directions=directions,
        )
        return rate, image, result.statistics

    indices = [(rate, image) for rate in range(rates) for image in range(images)]
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(evaluate, indices))
    else:
        results = [evaluate(index) for index in indices]

    names = sorted(LOWER_IS_BETTER)
    values = {
        name: np.zeros((rates, images), dtype=np.float64)
        for name in names
    }
    slice_counts = np.zeros((rates, images), dtype=np.float64)
    for rate, image, statistics in results:
        for name in names:
            values[name][rate, image] = statistics[name]
        slice_counts[rate, image] = statistics["sdf_svg_slice_count"]
    values["sdf_svg_slice_count"] = slice_counts
    return values


def _segments_path(segments: np.ndarray) -> str:
    coordinates = np.rint(segments).astype(np.int32, copy=False)
    return " ".join(
        f"M{first[0]} {first[1]}L{second[0]} {second[1]}"
        for first, second in coordinates
    )


def write_contour_svg(
    destination: str | Path,
    geometry: ImageGeometry,
    *,
    title: str = "SDF-derived SVG contours",
) -> None:
    """Write the representative vector contour used by the evidence panel."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    width = geometry.width
    height = geometry.height
    view_width = 2 * width
    rows = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {view_width} {height + 20}" '
            'shape-rendering="geometricPrecision">'
        ),
        f"<title>{title}</title>",
        f'<rect width="{view_width}" height="{height + 20}" fill="#111"/>',
        '<text x="4" y="14" fill="#8ff" font-size="11">target</text>',
        (
            f'<text x="{width + 4}" y="14" fill="#f8f" '
            'font-size="11">reconstruction</text>'
        ),
        f'<g transform="translate(0 20)">',
    ]
    item = geometry.representative_slice()
    if len(item.target_segments):
        rows.append(
            '<path d="'
            + _segments_path(item.target_segments)
            + '" fill="none" stroke="#55ffff" stroke-width="0.7"/>'
        )
    rows.append("</g>")
    rows.append(f'<g transform="translate({width} 20)">')
    if len(item.reconstruction_segments):
        rows.append(
            '<path d="'
            + _segments_path(item.reconstruction_segments)
            + '" fill="none" stroke="#ff55ff" stroke-width="0.7"/>'
        )
    rows.extend(("</g>", "</svg>"))
    destination.write_text("\n".join(rows) + "\n")


def mean_geometry_statistics(
    values: dict[str, np.ndarray],
) -> list[dict[str, float]]:
    """Reduce per-image geometry arrays to one report row per token rate."""
    if not values:
        return []
    rates = next(iter(values.values())).shape[0]
    return [
        {
            name: float(metric_values[rate].mean())
            for name, metric_values in sorted(values.items())
        }
        for rate in range(rates)
    ]
