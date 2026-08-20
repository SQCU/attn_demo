"""Dyadic Morton gauge: exact integer address transport for image motion.

This is the exactly-transportable transform subgroup of
`docs/gauged-temporal-execution-entailment.md`: integer translations, axis
flips, quarter turns, and dyadic rescale act on sparse coefficient
addresses by integer arithmetic, without rasters, masks, or host loops
over rows.  A transform is exact for a row exactly when its translation is
divisible by the row's cell size; rows failing that predicate are reported
so their energy is charged to innovation rather than silently mislocated.

Addresses are (level, y, x) cell coordinates with level 0 the coarsest
single cell and cell extent ``2 ** level`` per axis at unit finest cells.
"""

from typing import NamedTuple

import torch


class DyadicGauge(NamedTuple):
    """One transform: quarter turns, per-axis flips, then translation.

    ``rotate_quarters`` counts counterclockwise quarter turns in {0,1,2,3}.
    ``flip_y``/``flip_x`` reflect after rotation.  ``translate_y`` and
    ``translate_x`` are finest-cell integer offsets applied last.
    """

    rotate_quarters: int
    flip_y: bool
    flip_x: bool
    translate_y: int
    translate_x: int


IDENTITY_GAUGE = DyadicGauge(0, False, False, 0, 0)


def compose(second: DyadicGauge, first: DyadicGauge) -> DyadicGauge:
    """Return the gauge applying ``first`` then ``second``.

    Composition is computed by acting on affine generators; the result is
    again a member of the finite-parameter family.
    """

    matrix_first = _matrix(first)
    matrix_second = _matrix(second)
    a = matrix_second[0][0] * matrix_first[0][0] + matrix_second[0][1] * matrix_first[1][0]
    b = matrix_second[0][0] * matrix_first[0][1] + matrix_second[0][1] * matrix_first[1][1]
    c = matrix_second[1][0] * matrix_first[0][0] + matrix_second[1][1] * matrix_first[1][0]
    d = matrix_second[1][0] * matrix_first[0][1] + matrix_second[1][1] * matrix_first[1][1]
    ty = (
        matrix_second[0][0] * first.translate_y
        + matrix_second[0][1] * first.translate_x
        + second.translate_y
    )
    tx = (
        matrix_second[1][0] * first.translate_y
        + matrix_second[1][1] * first.translate_x
        + second.translate_x
    )
    return _from_matrix(((a, b), (c, d)), ty, tx)


def _matrix(gauge: DyadicGauge) -> tuple[tuple[int, int], tuple[int, int]]:
    rotations = (
        ((1, 0), (0, 1)),
        ((0, -1), (1, 0)),
        ((-1, 0), (0, -1)),
        ((0, 1), (-1, 0)),
    )
    a, b = rotations[gauge.rotate_quarters % 4][0]
    c, d = rotations[gauge.rotate_quarters % 4][1]
    if gauge.flip_y:
        a, b = -a, -b
    if gauge.flip_x:
        c, d = -c, -d
    return ((a, b), (c, d))


def _from_matrix(
    matrix: tuple[tuple[int, int], tuple[int, int]],
    translate_y: int,
    translate_x: int,
) -> DyadicGauge:
    for quarters in range(4):
        for flip_y in (False, True):
            for flip_x in (False, True):
                candidate = DyadicGauge(
                    quarters,
                    flip_y,
                    flip_x,
                    0,
                    0,
                )
                if _matrix(candidate) == matrix:
                    return DyadicGauge(
                        quarters,
                        flip_y,
                        flip_x,
                        translate_y,
                        translate_x,
                    )
    raise ValueError("matrix outside the dyadic gauge family")


class TransportedAddresses(NamedTuple):
    """Gauge-transported cell addresses with exactness and bounds flags."""

    levels: torch.Tensor
    y: torch.Tensor
    x: torch.Tensor
    exact: torch.Tensor
    in_bounds: torch.Tensor


def transport_addresses(
    gauge: DyadicGauge,
    levels: torch.Tensor,
    y: torch.Tensor,
    x: torch.Tensor,
    finest_level: int,
) -> TransportedAddresses:
    """Transport (level, y, x) cell addresses along the gauge.

    Rotation and flips act on cell coordinates within each level's extent.
    Translation is exact for a row iff the finest-cell offsets are
    divisible by the row's cell size ``2 ** (finest_level - level)``; other
    rows keep a floor-divided address and are flagged inexact so callers
    charge them to innovation.
    """

    matrix = _matrix(gauge)
    extents = torch.pow(
        torch.tensor(2, dtype=torch.int64, device=levels.device),
        levels,
    )
    maxima = extents - 1
    rotated_y = matrix[0][0] * y + matrix[0][1] * x
    rotated_x = matrix[1][0] * y + matrix[1][1] * x
    # Reflection offsets key on the matrix row sign so that coordinate zero
    # under negation lands on the cube boundary rather than staying fixed.
    row_y_negative = (matrix[0][0] + matrix[0][1]) < 0
    row_x_negative = (matrix[1][0] + matrix[1][1]) < 0
    placed_y = rotated_y + (maxima if row_y_negative else 0)
    placed_x = rotated_x + (maxima if row_x_negative else 0)
    cell_size = torch.pow(
        torch.tensor(2, dtype=torch.int64, device=levels.device),
        finest_level - levels,
    )
    shift_y = torch.div(
        torch.tensor(
            gauge.translate_y,
            dtype=torch.int64,
            device=levels.device,
        ),
        cell_size,
        rounding_mode="floor",
    )
    shift_x = torch.div(
        torch.tensor(
            gauge.translate_x,
            dtype=torch.int64,
            device=levels.device,
        ),
        cell_size,
        rounding_mode="floor",
    )
    exact = (
        torch.remainder(gauge.translate_y, cell_size) == 0
    ) & (
        torch.remainder(gauge.translate_x, cell_size) == 0
    )
    final_y = placed_y + shift_y
    final_x = placed_x + shift_x
    in_bounds = (
        (final_y >= 0)
        & (final_y <= maxima)
        & (final_x >= 0)
        & (final_x <= maxima)
    )
    return TransportedAddresses(
        levels=levels,
        y=final_y,
        x=final_x,
        exact=exact,
        in_bounds=in_bounds,
    )


def morton_interleave(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Interleave two int64 coordinate tensors into Morton ordinals."""

    result = torch.zeros_like(y)
    for bit in range(32):
        result = result | (((y >> bit) & 1) << (2 * bit + 1))
        result = result | (((x >> bit) & 1) << (2 * bit))
    return result


def morton_deinterleave(
    ordinals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split Morton ordinals into (y, x) int64 coordinate tensors."""

    y = torch.zeros_like(ordinals)
    x = torch.zeros_like(ordinals)
    for bit in range(32):
        y = y | (((ordinals >> (2 * bit + 1)) & 1) << bit)
        x = x | (((ordinals >> (2 * bit)) & 1) << bit)
    return y, x
