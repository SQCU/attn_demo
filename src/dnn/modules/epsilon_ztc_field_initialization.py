"""Shared target statistics for continuous epsilon-ZTC initialization."""

from __future__ import annotations

import torch


def epsilon_ztc_target_initial_field(
    log_critical_epsilon: torch.Tensor,
    validity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a finite four-edge field center and observed scalar spread.

    Some sparse scale prefixes have no geometrically valid observations for
    one or more child slots.  Such absent slots carry no target information;
    they inherit the median over all observed edges rather than contributing
    an empty-set NaN or a sentinel to the initialization.
    """

    observed = validity & torch.isfinite(log_critical_epsilon)
    nan = log_critical_epsilon.new_full((), torch.nan)
    masked = torch.where(observed, log_critical_epsilon, nan)
    global_location = torch.nan_to_num(
        torch.nanmedian(masked), nan=0.0, posinf=4.0, neginf=-12.0
    )
    child_location = torch.nanmedian(masked, dim=0).values
    location = torch.where(
        torch.isfinite(child_location), child_location, global_location
    ).clamp(-12.0, 4.0)

    centered = torch.where(
        observed,
        log_critical_epsilon - global_location,
        torch.zeros_like(log_critical_epsilon),
    )
    count = observed.sum().clamp_min(1).to(torch.float32)
    spread = torch.sqrt(centered.float().square().sum() / count).clamp_min(
        1.0e-3
    )
    field = torch.cat((location, location.new_full((4,), 4.0).log()))
    return field, spread


__all__ = ["epsilon_ztc_target_initial_field"]
