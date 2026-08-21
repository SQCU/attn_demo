"""Sparse cubical boundary and Hodge programs for H3 behavior tapes.

Model execution is deliberately absent.  These routines consume the compact
cube, agreement, route, or effect relations emitted by the measurement graph.
The four-step masked-trajectory cube is small enough for exact eigensolves;
larger declared complexes use the same sparse boundary application in fixed
Krylov schedules.
"""

from __future__ import annotations

from itertools import product
from typing import NamedTuple

import torch


class H3CubicalCochainComplex(NamedTuple):
    """Oriented cells and boundary matrices for one complete mask cube."""

    cells: tuple[torch.Tensor, ...]
    boundaries: tuple[torch.Tensor, ...]


class H3HodgeSpectrum(NamedTuple):
    """Exact small-complex spectrum with direct eigenpair residuals."""

    eigenvalues: torch.Tensor
    eigenvectors: torch.Tensor
    residual_norms: torch.Tensor


def construct_h3_mask_cube_complex(
    window_length: int,
    *,
    device: torch.device,
) -> H3CubicalCochainComplex:
    """Construct the oriented cell complex of a k <= 4 replacement cube."""

    cell_codes = tuple(
        tuple(
            code
            for code in product((0, 1, 2), repeat=window_length)
            if sum(value == 2 for value in code) == degree
        )
        for degree in range(window_length + 1)
    )
    cells = tuple(
        torch.tensor(codes, dtype=torch.int8, device=device)
        for codes in cell_codes
    )
    boundaries = []
    for degree, codes in enumerate(cell_codes):
        if degree == 0:
            indices = torch.empty(2, 0, dtype=torch.int64, device=device)
            values = torch.empty(0, dtype=torch.float32, device=device)
            boundaries.append(
                torch.sparse_coo_tensor(
                    indices,
                    values,
                    size=(0, len(codes)),
                    device=device,
                ).coalesce()
            )
            continue
        lower_index = {
            code: index for index, code in enumerate(cell_codes[degree - 1])
        }
        rows = []
        columns = []
        coefficients = []
        for column, code in enumerate(codes):
            free_coordinates = tuple(
                index for index, value in enumerate(code) if value == 2
            )
            for orientation, coordinate in enumerate(free_coordinates):
                low = tuple(
                    0 if index == coordinate else value
                    for index, value in enumerate(code)
                )
                high = tuple(
                    1 if index == coordinate else value
                    for index, value in enumerate(code)
                )
                sign = 1.0 if orientation % 2 == 0 else -1.0
                rows.extend((lower_index[high], lower_index[low]))
                columns.extend((column, column))
                coefficients.extend((sign, -sign))
        boundaries.append(
            torch.sparse_coo_tensor(
                torch.tensor(
                    (rows, columns), dtype=torch.int64, device=device
                ),
                torch.tensor(coefficients, dtype=torch.float32, device=device),
                size=(len(cell_codes[degree - 1]), len(codes)),
                device=device,
            ).coalesce()
        )
    terminal_indices = torch.empty(2, 0, dtype=torch.int64, device=device)
    terminal_values = torch.empty(0, dtype=torch.float32, device=device)
    boundaries.append(
        torch.sparse_coo_tensor(
            terminal_indices,
            terminal_values,
            size=(len(cell_codes[-1]), 0),
            device=device,
        ).coalesce()
    )
    return H3CubicalCochainComplex(cells, tuple(boundaries))


def h3_hodge_laplacian_apply(
    complex: H3CubicalCochainComplex,
    degree: int,
    cochains: torch.Tensor,
) -> torch.Tensor:
    """Apply lower plus upper sparse Hodge energy in one declared degree."""

    lower = complex.boundaries[degree]
    lower_energy = torch.sparse.mm(
        lower.transpose(0, 1),
        torch.sparse.mm(lower, cochains),
    )
    upper = complex.boundaries[degree + 1]
    upper_energy = torch.sparse.mm(
        upper,
        torch.sparse.mm(upper.transpose(0, 1), cochains),
    )
    return lower_energy + upper_energy


def h3_small_complex_hodge_spectrum(
    complex: H3CubicalCochainComplex,
    degree: int,
) -> H3HodgeSpectrum:
    """Diagonalize one bounded Hodge operator and report its own residual."""

    cell_count = complex.cells[degree].shape[0]
    identity = torch.eye(cell_count, dtype=torch.float32, device=complex.cells[degree].device)
    laplacian = h3_hodge_laplacian_apply(complex, degree, identity)
    laplacian = 0.5 * (laplacian + laplacian.transpose(0, 1))
    eigenvalues, eigenvectors = torch.linalg.eigh(laplacian)
    residual = laplacian @ eigenvectors - eigenvectors * eigenvalues[None, :]
    return H3HodgeSpectrum(
        eigenvalues,
        eigenvectors,
        residual.norm(dim=0),
    )


def h3_hodge_heat_trace(
    spectrum: H3HodgeSpectrum,
    diffusion_times: torch.Tensor,
) -> torch.Tensor:
    """Evaluate all exact small-complex heat traces from one spectrum."""

    return torch.exp(
        -diffusion_times[:, None] * spectrum.eigenvalues[None, :]
    ).sum(dim=1)


def h3_near_harmonic_dimensions(
    spectrum: H3HodgeSpectrum,
    energy_tolerances: torch.Tensor,
) -> torch.Tensor:
    """Count near-harmonic modes without misnaming them exact cohomology."""

    return (
        spectrum.eigenvalues[None, :] <= energy_tolerances[:, None]
    ).sum(dim=1)


__all__ = [
    "H3CubicalCochainComplex",
    "H3HodgeSpectrum",
    "construct_h3_mask_cube_complex",
    "h3_hodge_heat_trace",
    "h3_hodge_laplacian_apply",
    "h3_near_harmonic_dimensions",
    "h3_small_complex_hodge_spectrum",
]
