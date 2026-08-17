"""Optimizer construction and scheduling for SIT training entrypoints."""

from __future__ import annotations

import math


def learning_rate(optimizer, configuration, update_attempt: int) -> float:
    values = configuration["optimizer"]
    maximum = float(values["learning_rate"])
    total = int(values["onecycle_total_updates"])
    warmup_fraction = float(values["onecycle_pct_start"])
    initial = maximum / float(values["onecycle_div_factor"])
    final = initial / float(values["onecycle_final_div_factor"])
    coordinate = min(max(update_attempt / max(total, 1), 0.0), 1.0)
    if coordinate < warmup_fraction:
        progress = coordinate / max(warmup_fraction, 1.0e-12)
        result = initial + 0.5 * (maximum - initial) * (
            1.0 - math.cos(math.pi * progress)
        )
    else:
        progress = min(
            (coordinate - warmup_fraction)
            / max(1.0 - warmup_fraction, 1.0e-12),
            1.0,
        )
        result = final + 0.5 * (maximum - final) * (
            1.0 + math.cos(math.pi * progress)
        )
    for group in optimizer.param_groups:
        group["lr"] = result * float(group["lr_multiplier"])
    return result


def optimizer_parameter_groups(model, configuration):
    """Compose configured prefix-local rate multipliers into AdamW groups."""

    multipliers = {
        str(prefix): float(multiplier)
        for prefix, multiplier in configuration.get(
            "learning_rate_multiplier_by_parameter_prefix", {}
        ).items()
    }
    grouped = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        multiplier = math.prod(
            value
            for prefix, value in multipliers.items()
            if name.startswith(prefix)
        )
        grouped.setdefault(multiplier, []).append(parameter)
    return tuple(
        {
            "params": tuple(parameters),
            "lr_multiplier": multiplier,
        }
        for multiplier, parameters in grouped.items()
    )


__all__ = ["learning_rate", "optimizer_parameter_groups"]
