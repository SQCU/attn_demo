"""Outlier-triggered gradient geometry for experiment telemetry."""

from __future__ import annotations

from collections.abc import Iterable
import math

import torch
from torch import nn

from src.terminal_host import terminal_host_scalar, terminal_host_values


def _semantic_group(parameter_name: str) -> str:
    parts = parameter_name.split(".")
    if "layers" in parts:
        layer = parts.index("layers")
        return ".".join(parts[: min(layer + 3, len(parts))])
    return ".".join(parts[: min(2, len(parts))])


@torch.no_grad()
def gradient_geometry_report(
    named_parameters: Iterable[tuple[str, nn.Parameter]],
    gradients: Iterable[torch.Tensor],
    *,
    maximum_parameters: int,
    maximum_groups: int,
) -> dict[str, object]:
    """Describe dominant parameter gradients after rank synchronization."""

    named = tuple(
        (name, parameter)
        for name, parameter in named_parameters
        if parameter.requires_grad
    )
    values = tuple(gradients)
    names = tuple(name for name, _ in named)
    parameters = tuple(parameter for _, parameter in named)
    norms = torch.stack(
        tuple(torch.linalg.vector_norm(value) for value in values)
    ).float()
    energies = norms.square()
    total_energy = energies.sum()
    selected = torch.topk(
        energies,
        k=min(maximum_parameters, len(values)),
        sorted=True,
    ).indices
    selected_indices = terminal_host_values(selected)
    statistic_rows = []
    for index in selected_indices:
        gradient = values[index].detach().float().reshape(-1)
        parameter = parameters[index].detach().float().reshape(-1)
        gradient_norm = norms[index]
        parameter_norm = torch.linalg.vector_norm(parameter)
        statistic_rows.append(
            torch.stack(
                (
                    gradient.mean(),
                    gradient.abs().mean(),
                    gradient.square().mean().sqrt(),
                    gradient.abs().max(),
                    (gradient > 0).float().mean(),
                    (gradient == 0).float().mean(),
                    (gradient * parameter).sum()
                    / (
                        gradient_norm * parameter_norm
                        + torch.finfo(torch.float32).tiny
                    ),
                )
            )
        )
    statistics = (
        terminal_host_values(torch.stack(tuple(statistic_rows)))
    )
    energy_values = terminal_host_values(energies)
    total = float(terminal_host_scalar(total_energy))

    group_energy: dict[str, float] = {}
    group_coordinates: dict[str, int] = {}
    for name, parameter, energy in zip(names, parameters, energy_values):
        group = _semantic_group(name)
        group_energy[group] = group_energy.get(group, 0.0) + float(energy)
        group_coordinates[group] = (
            group_coordinates.get(group, 0) + parameter.numel()
        )
    dominant_groups = sorted(
        group_energy,
        key=group_energy.get,
        reverse=True,
    )[:maximum_groups]

    return {
        "gradient_norm": math.sqrt(total),
        "parameters": [
            {
                "name": names[index],
                "coordinates": parameters[index].numel(),
                "energy_fraction": float(energy_values[index]) / total,
                "mean": row[0],
                "absolute_mean": row[1],
                "rms": row[2],
                "maximum_absolute": row[3],
                "positive_fraction": row[4],
                "zero_fraction": row[5],
                "parameter_cosine": row[6],
            }
            for index, row in zip(selected_indices, statistics)
        ],
        "groups": [
            {
                "name": group,
                "coordinates": group_coordinates[group],
                "energy_fraction": group_energy[group] / total,
                "rms": math.sqrt(
                    group_energy[group] / group_coordinates[group]
                ),
            }
            for group in dominant_groups
        ],
    }


__all__ = ["gradient_geometry_report"]
