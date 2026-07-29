"""Matrix-free products of learned Householder reflectors.

For reflector directions ``v_i``, define

``H_i = I - 2 u_i u_i.T`` with ``u_i = v_i / ||v_i||``.

The represented operator is the ordered product

``Q = H_0 H_1 ... H_(r - 1)``.

This module stores only the ``[r, dimension]`` constructor parameters. It
never constructs ``Q`` on the forward, inverse, right-multiply, or
left-multiply paths. Reflector panels are reduced to compact WY factors while
both their coordinates and the operand rows are streamed in caller-selected
tiles. Workspace therefore depends on the tile plan rather than on a dense
``dimension x dimension`` allocation.

Consumers that genuinely require matrix entries can request an individual
tile or iterate over all tiles. Those paths synthesize selected identity rows
and immediately discard them after their requested column tiles have been
consumed.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import torch

from .reversible import ReversibleModule


@dataclass(frozen=True)
class HouseholderTilePlan:
    """Explicit workspace bounds for streamed reflector application.

    ``value_rows`` bounds the number of flattened operand rows handled
    together. ``coordinates`` bounds the width loaded from every reflector
    panel. ``reflectors`` bounds the number of directions reduced to one
    compact WY factor.

    No dimension threshold is hidden in the operator. The caller chooses a
    plan appropriate to its accelerator, dtype, and surrounding live state.
    """

    value_rows: int
    coordinates: int
    reflectors: int

    def __post_init__(self) -> None:
        for name, value in (
            ("value_rows", self.value_rows),
            ("coordinates", self.coordinates),
            ("reflectors", self.reflectors),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"Householder tile {name} must be an integer")
            if value <= 0:
                raise ValueError(f"Householder tile {name} must be positive")


class HouseholderMatrixTile(NamedTuple):
    """One materialized tile of a streamed Householder product."""

    row_start: int
    row_stop: int
    column_start: int
    column_stop: int
    values: torch.Tensor


def paired_identity_reflectors(directions: torch.Tensor) -> torch.Tensor:
    """Create independently learnable reflector pairs whose product is identity.

    Adjacent returned rows initially contain the same direction, so each
    ``H(v) H(v)`` pair is algebraically identity. Once copied into one
    parameter tensor, the two rows are independent and can move apart during
    optimization.
    """

    if directions.ndim != 2 or directions.shape[-1] <= 0:
        raise ValueError(
            "identity directions must have shape [pairs, dimension]"
        )
    if not directions.is_floating_point() or directions.is_complex():
        raise TypeError("Householder directions must be real floating tensors")
    return directions.repeat_interleave(2, dim=0)


class StreamingHouseholder(ReversibleModule):
    """A tiled, matrix-free, exactly orthogonal learned linear operator.

    Tensors are treated as row vectors along their final dimension:

    ``forward(values) == values @ Q``
    ``inverse(values) == values @ Q.T``

    ``right_multiply`` and ``left_multiply`` expose the same operation for
    rectangular operands. During gradient-enabled application, learnable
    directions share the operand device so tiled gradient accumulation stays
    inside one accelerator runtime. No-gradient inference may instead copy
    direction tiles from another device for explicit parameter offload.

    A zero direction is interpreted as an identity reflector. Nonzero
    directions are normalized during application, so their scale is not a
    learned degree of freedom and cannot change the operator condition number.
    """

    def __init__(
        self,
        reflectors: torch.Tensor,
        *,
        tiles: HouseholderTilePlan,
        accumulation_dtype: torch.dtype,
        learnable: bool,
    ) -> None:
        super().__init__()
        reflectors = torch.as_tensor(reflectors)
        if reflectors.ndim != 2 or reflectors.shape[-1] <= 0:
            raise ValueError(
                "reflectors must have shape [count, dimension]"
            )
        if not reflectors.is_floating_point() or reflectors.is_complex():
            raise TypeError("Householder reflectors must be real and floating")
        if not isinstance(tiles, HouseholderTilePlan):
            raise TypeError("tiles must be a HouseholderTilePlan")
        accumulation_probe = torch.empty((), dtype=accumulation_dtype)
        if (
            not accumulation_probe.is_floating_point()
            or accumulation_probe.is_complex()
        ):
            raise TypeError(
                "Householder accumulation dtype must be real and floating"
            )
        if not isinstance(learnable, bool):
            raise TypeError("learnable must be a bool")

        stored = reflectors.detach().clone()
        if learnable:
            self.reflectors = torch.nn.Parameter(stored)
        else:
            self.register_buffer("reflectors", stored)

        self.dimension = int(reflectors.shape[-1])
        self.reflector_count = int(reflectors.shape[0])
        self.value_tile_rows = int(tiles.value_rows)
        self.coordinate_tile_width = int(tiles.coordinates)
        self.reflector_panel_size = int(tiles.reflectors)
        self.accumulation_dtype = accumulation_dtype
        self.learnable = learnable

    @classmethod
    def identity_initialized(
        cls,
        dimension: int,
        reflector_count: int,
        *,
        tiles: HouseholderTilePlan,
        accumulation_dtype: torch.dtype,
        parameter_dtype: torch.dtype,
        initialization_seed: int,
        learnable: bool,
        device: torch.device | str | None = None,
    ) -> StreamingHouseholder:
        """Construct a deterministic identity product with live directions.

        The reflector count is even because adjacent independently stored
        directions begin equal. Randomness chooses only a tangent direction;
        the represented operator itself is exactly identity for every seed.
        """

        if dimension <= 0:
            raise ValueError("Householder dimension must be positive")
        if reflector_count <= 0 or reflector_count % 2:
            raise ValueError(
                "identity initialization needs a positive even reflector count"
            )
        if initialization_seed < 0:
            raise ValueError(
                "Householder initialization seed cannot be negative"
            )
        parameter_probe = torch.empty((), dtype=parameter_dtype)
        if (
            not parameter_probe.is_floating_point()
            or parameter_probe.is_complex()
        ):
            raise TypeError(
                "Householder parameter dtype must be real and floating"
            )

        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(initialization_seed))
        directions = torch.empty(
            reflector_count // 2,
            int(dimension),
            dtype=parameter_dtype,
            device="cpu",
        )
        torch.nn.init.normal_(
            directions,
            mean=0.0,
            std=float(dimension) ** -0.5,
            generator=generator,
        )
        reflectors = paired_identity_reflectors(directions).to(device=device)
        return cls(
            reflectors,
            tiles=tiles,
            accumulation_dtype=accumulation_dtype,
            learnable=learnable,
        )

    def _parameter_tile(
        self,
        panel: torch.Tensor,
        start: int,
        stop: int,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        return panel[:, start:stop].to(
            device=device,
            dtype=self.accumulation_dtype,
            non_blocking=True,
        )

    def _panel_factors(
        self,
        panel: torch.Tensor,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return row normalizers and the compact WY triangular factor."""

        gram: torch.Tensor | None = None
        for start in range(0, self.dimension, self.coordinate_tile_width):
            stop = min(start + self.coordinate_tile_width, self.dimension)
            tile = self._parameter_tile(
                panel,
                start,
                stop,
                device=device,
            )
            contribution = tile @ tile.transpose(0, 1)
            gram = (
                contribution
                if gram is None
                else gram + contribution
            )
        if gram is None:
            raise RuntimeError("a Householder operator needs coordinates")

        squared_norms = torch.diagonal(gram)
        active = squared_norms != 0
        safe_squared_norms = torch.where(
            active,
            squared_norms,
            torch.ones_like(squared_norms),
        )
        inverse_norms = torch.rsqrt(safe_squared_norms) * active.to(
            gram.dtype
        )
        normalized_gram = (
            gram
            * inverse_norms.unsqueeze(0)
            * inverse_norms.unsqueeze(1)
        )
        taus = 2.0 * active.to(gram.dtype)
        triangular = self._compact_wy_factor(normalized_gram, taus)
        return inverse_norms, triangular

    @staticmethod
    def _compact_wy_factor(
        normalized_gram: torch.Tensor,
        taus: torch.Tensor,
    ) -> torch.Tensor:
        """Build ``T`` such that a reflector panel is ``I - V T V.T``."""

        panel_size = normalized_gram.shape[0]
        if panel_size == 0:
            return normalized_gram.new_empty((0, 0))

        triangular = taus[0].reshape(1, 1)
        for index in range(1, panel_size):
            cross = normalized_gram[:index, index]
            upper = -taus[index] * (triangular @ cross)
            top = torch.cat(
                (triangular, upper.unsqueeze(1)),
                dim=1,
            )
            bottom = torch.cat(
                (
                    normalized_gram.new_zeros((1, index)),
                    taus[index].reshape(1, 1),
                ),
                dim=1,
            )
            triangular = torch.cat((top, bottom), dim=0)
        return triangular

    def _apply_panel_to_rows(
        self,
        rows: torch.Tensor,
        panel: torch.Tensor,
        inverse_norms: torch.Tensor,
        triangular: torch.Tensor,
    ) -> torch.Tensor:
        output_rows: list[torch.Tensor] = []
        for row_start in range(0, rows.shape[0], self.value_tile_rows):
            row_stop = min(
                row_start + self.value_tile_rows,
                rows.shape[0],
            )
            row_tile = rows[row_start:row_stop]

            projection: torch.Tensor | None = None
            for start in range(
                0,
                self.dimension,
                self.coordinate_tile_width,
            ):
                stop = min(
                    start + self.coordinate_tile_width,
                    self.dimension,
                )
                directions = self._parameter_tile(
                    panel,
                    start,
                    stop,
                    device=rows.device,
                )
                directions = directions * inverse_norms.unsqueeze(1)
                values = row_tile[:, start:stop].to(
                    dtype=self.accumulation_dtype
                )
                contribution = values @ directions.transpose(0, 1)
                projection = (
                    contribution
                    if projection is None
                    else projection + contribution
                )
            if projection is None:
                raise RuntimeError("a Householder operator needs coordinates")

            weights = projection @ triangular
            output_coordinates: list[torch.Tensor] = []
            for start in range(
                0,
                self.dimension,
                self.coordinate_tile_width,
            ):
                stop = min(
                    start + self.coordinate_tile_width,
                    self.dimension,
                )
                directions = self._parameter_tile(
                    panel,
                    start,
                    stop,
                    device=rows.device,
                )
                directions = directions * inverse_norms.unsqueeze(1)
                values = row_tile[:, start:stop].to(
                    dtype=self.accumulation_dtype
                )
                output_coordinates.append(
                    values - weights @ directions
                )
            output_rows.append(torch.cat(output_coordinates, dim=1))
        return torch.cat(output_rows, dim=0)

    def _panels(self, *, inverse: bool) -> Iterator[torch.Tensor]:
        if inverse:
            for stop in range(
                self.reflector_count,
                0,
                -self.reflector_panel_size,
            ):
                start = max(0, stop - self.reflector_panel_size)
                yield self.reflectors[start:stop].flip(0)
            return

        for start in range(
            0,
            self.reflector_count,
            self.reflector_panel_size,
        ):
            stop = min(
                start + self.reflector_panel_size,
                self.reflector_count,
            )
            yield self.reflectors[start:stop]

    def right_multiply(
        self,
        values: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor:
        """Apply ``Q`` or ``Q.T`` to row vectors without constructing either."""

        if values.ndim == 0 or values.shape[-1] != self.dimension:
            raise ValueError(
                "right Householder operand must end in the operator dimension"
            )
        if not values.is_floating_point() or values.is_complex():
            raise TypeError(
                "right Householder operand must be real and floating"
            )
        if not isinstance(inverse, bool):
            raise TypeError("inverse must be a bool")
        if self.reflector_count == 0 or values.numel() == 0:
            return values
        if (
            self.learnable
            and torch.is_grad_enabled()
            and self.reflectors.device != values.device
        ):
            raise RuntimeError(
                "learnable Householder reflectors and operands must share "
                "one device; only no-gradient inference parameters may be "
                "streamed across devices"
            )

        original_shape = values.shape
        original_dtype = values.dtype
        rows = values.reshape(-1, self.dimension)
        with torch.autocast(device_type=values.device.type, enabled=False):
            for panel in self._panels(inverse=inverse):
                inverse_norms, triangular = self._panel_factors(
                    panel,
                    device=values.device,
                )
                rows = self._apply_panel_to_rows(
                    rows,
                    panel,
                    inverse_norms,
                    triangular,
                )
        return rows.to(dtype=original_dtype).reshape(original_shape)

    def left_multiply(
        self,
        values: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor:
        """Apply ``Q`` or ``Q.T`` on the penultimate dimension."""

        if values.ndim < 2 or values.shape[-2] != self.dimension:
            raise ValueError(
                "left Householder operand must have the operator dimension "
                "in its penultimate axis"
            )
        transposed = values.transpose(-1, -2)
        multiplied = self.right_multiply(
            transposed,
            inverse=not inverse,
        )
        return multiplied.transpose(-1, -2)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.right_multiply(values)

    def inverse(self, values: torch.Tensor) -> torch.Tensor:
        return self.right_multiply(values, inverse=True)

    def matrix_rows(
        self,
        row_start: int,
        row_stop: int,
        *,
        inverse: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Construct selected complete rows of ``Q`` or ``Q.T``."""

        if not 0 <= row_start < row_stop <= self.dimension:
            raise ValueError("matrix row bounds lie outside the operator")
        resolved_dtype = self.reflectors.dtype if dtype is None else dtype
        resolved_device = self.reflectors.device if device is None else device
        rows = torch.zeros(
            row_stop - row_start,
            self.dimension,
            dtype=resolved_dtype,
            device=resolved_device,
        )
        local_rows = torch.arange(
            row_stop - row_start,
            dtype=torch.long,
            device=resolved_device,
        )
        global_rows = torch.arange(
            row_start,
            row_stop,
            dtype=torch.long,
            device=resolved_device,
        )
        rows[local_rows, global_rows] = 1
        return self.right_multiply(rows, inverse=inverse)

    def matrix_tile(
        self,
        row_start: int,
        row_stop: int,
        column_start: int,
        column_stop: int,
        *,
        inverse: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> HouseholderMatrixTile:
        """Construct exactly one matrix tile without allocating the matrix."""

        if not 0 <= column_start < column_stop <= self.dimension:
            raise ValueError("matrix column bounds lie outside the operator")
        rows = self.matrix_rows(
            row_start,
            row_stop,
            inverse=inverse,
            dtype=dtype,
            device=device,
        )
        return HouseholderMatrixTile(
            row_start=row_start,
            row_stop=row_stop,
            column_start=column_start,
            column_stop=column_stop,
            values=rows[:, column_start:column_stop].clone(),
        )

    def iter_matrix_tiles(
        self,
        *,
        row_tile_size: int,
        column_tile_size: int,
        inverse: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> Iterator[HouseholderMatrixTile]:
        """Yield matrix tiles while retaining at most one complete row tile."""

        if row_tile_size <= 0 or column_tile_size <= 0:
            raise ValueError("matrix tile dimensions must be positive")
        for row_start in range(0, self.dimension, row_tile_size):
            row_stop = min(row_start + row_tile_size, self.dimension)
            rows = self.matrix_rows(
                row_start,
                row_stop,
                inverse=inverse,
                dtype=dtype,
                device=device,
            )
            for column_start in range(
                0,
                self.dimension,
                column_tile_size,
            ):
                column_stop = min(
                    column_start + column_tile_size,
                    self.dimension,
                )
                yield HouseholderMatrixTile(
                    row_start=row_start,
                    row_stop=row_stop,
                    column_start=column_start,
                    column_stop=column_stop,
                    values=rows[:, column_start:column_stop].clone(),
                )

    def extra_repr(self) -> str:
        return (
            f"dimension={self.dimension}, "
            f"reflector_count={self.reflector_count}, "
            f"value_tile_rows={self.value_tile_rows}, "
            f"coordinate_tile_width={self.coordinate_tile_width}, "
            f"reflector_panel_size={self.reflector_panel_size}, "
            f"accumulation_dtype={self.accumulation_dtype}, "
            f"learnable={self.learnable}"
        )
