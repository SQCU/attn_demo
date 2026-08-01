"""Checkpoint-indexed curriculum for learned routed interactions."""

from __future__ import annotations

from collections.abc import Mapping
import random
from typing import Any


def routed_interaction_fraction(
    configuration: Mapping[str, Any] | None,
    *,
    examples_seen: int,
    microbatch_index: int = 0,
    jitter: bool,
) -> float | None:
    """Return the configured interaction fraction at one training position."""

    if configuration is None:
        return None
    anneal_examples = int(configuration["anneal_examples"])
    progress = min(1.0, max(0.0, examples_seen / anneal_examples))
    initial = float(configuration["initial_fraction"])
    final = float(configuration["final_fraction"])
    fraction = initial + (final - initial) * progress
    if jitter:
        seed = (
            int(configuration["seed"])
            + examples_seen * 1_000_003
            + microbatch_index * 97_409
        )
        fraction += random.Random(seed).uniform(
            -float(configuration["jitter_fraction"]),
            float(configuration["jitter_fraction"]),
        )
    return min(1.0, max(0.0, fraction))


__all__ = ["routed_interaction_fraction"]
