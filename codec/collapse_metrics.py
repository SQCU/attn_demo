"""Terminal measures that expose empty and input-independent codec outputs.

These measures operate only on exported CPU NumPy images.  They are not
training features and cannot feed values back into a codec.

The central colour measure is a target-to-reconstruction support KL in an
opponent-colour space.  A reconstruction receives a large penalty whenever a
colour bin carrying target probability has no reconstructed probability.  In
particular, an all-black reconstruction of a non-black chromatic image pays
approximately ``-log(epsilon)`` on every missing target-supported bin rather
than receiving the modest transport cost assigned by a normalized W1 metric.

Two margins make the failure mode explicit:

* recovery from black compares the reconstruction's support KL with the exact
  black-null KL for the same target;
* input conditioning compares the paired support KL with the KL obtained after
  pairing each reconstruction with a different target.

Positive margins mean that the output is respectively better than black and
better than an input-independent output.  The joint gate is the smaller of
the two margins, so an energetic but unconditional noise field cannot pass.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _opponent(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clipped = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    red, green, blue = clipped[0], clipped[1], clipped[2]
    luminance = 0.25 * red + 0.5 * green + 0.25 * blue
    red_green = np.clip(0.5 * (red - green + 1.0), 0.0, 1.0)
    blue_green = np.clip(0.5 * (blue - green + 1.0), 0.0, 1.0)
    return luminance, red_green, blue_green


def _histogram(values: np.ndarray, bins: int) -> np.ndarray:
    indices = np.minimum((values.reshape(-1) * bins).astype(np.int64), bins - 1)
    counts = np.bincount(indices, minlength=bins).astype(np.float64)
    return counts / max(float(counts.sum()), 1.0)


def _chroma_histogram(
    red_green: np.ndarray,
    blue_green: np.ndarray,
    bins: int,
) -> np.ndarray:
    first = np.minimum((red_green.reshape(-1) * bins).astype(np.int64), bins - 1)
    second = np.minimum((blue_green.reshape(-1) * bins).astype(np.int64), bins - 1)
    indices = first * bins + second
    counts = np.bincount(indices, minlength=bins * bins).astype(np.float64)
    return counts / max(float(counts.sum()), 1.0)


def _distributions(values: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    luminance, red_green, blue_green = _opponent(values)
    return (
        _histogram(luminance, bins),
        _chroma_histogram(red_green, blue_green, bins),
    )


def _support_kl(target: np.ndarray, reconstruction: np.ndarray, eps: float) -> float:
    target_probability = target[target > 0.0]
    reconstruction_probability = reconstruction[target > 0.0]
    return float(
        np.sum(
            target_probability
            * (
                np.log(target_probability)
                - np.log(np.maximum(reconstruction_probability, eps))
            )
        )
    )


def _mass_recalled(target: np.ndarray, reconstruction: np.ndarray) -> float:
    return float(target[reconstruction > 0.0].sum())


def _pair_statistics(
    reconstruction: np.ndarray,
    target: np.ndarray,
    *,
    bins: int,
    eps: float,
) -> dict[str, float]:
    target_luminance, target_chroma = _distributions(target, bins)
    reconstruction_luminance, reconstruction_chroma = _distributions(
        reconstruction,
        bins,
    )
    black_luminance, black_chroma = _distributions(
        np.zeros_like(target),
        bins,
    )
    luminance_kl = _support_kl(
        target_luminance,
        reconstruction_luminance,
        eps,
    )
    chroma_kl = _support_kl(
        target_chroma,
        reconstruction_chroma,
        eps,
    )
    black_luminance_kl = _support_kl(
        target_luminance,
        black_luminance,
        eps,
    )
    black_chroma_kl = _support_kl(
        target_chroma,
        black_chroma,
        eps,
    )
    support_kl = luminance_kl + chroma_kl
    black_support_kl = black_luminance_kl + black_chroma_kl
    return {
        "luminance_support_kl": luminance_kl,
        "chroma_support_kl": chroma_kl,
        "color_support_kl": support_kl,
        "black_color_support_kl": black_support_kl,
        "color_support_recovery_from_black": (
            black_support_kl - support_kl
        ) / max(black_support_kl, eps),
        "luminance_target_mass_recalled": _mass_recalled(
            target_luminance,
            reconstruction_luminance,
        ),
        "chroma_target_mass_recalled": _mass_recalled(
            target_chroma,
            reconstruction_chroma,
        ),
    }


def conditional_color_support_measurements(
    reconstructions: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    *,
    bins: int,
    eps: float,
    acceptance_margin: float,
) -> dict[str, np.ndarray]:
    """Return one support-sensitive measurement column per document."""

    count = len(targets)
    shift = max(1, count // 2)
    paired_rows = []
    mismatched_kl = []
    document_margins = []
    for index, (reconstruction, target) in enumerate(
        zip(reconstructions, targets)
    ):
        paired = _pair_statistics(
            reconstruction,
            target,
            bins=bins,
            eps=eps,
        )
        mismatched = _pair_statistics(
            reconstruction,
            targets[(index + shift) % count],
            bins=bins,
            eps=eps,
        )["color_support_kl"]
        conditioning = (mismatched - paired["color_support_kl"]) / max(
            mismatched,
            paired["color_support_kl"],
            eps,
        )
        joint_margin = min(
            paired["color_support_recovery_from_black"],
            conditioning,
        ) - acceptance_margin
        paired_rows.append(paired)
        mismatched_kl.append(mismatched)
        document_margins.append(joint_margin)

    output = {
        name: np.asarray([row[name] for row in paired_rows], dtype=np.float64)
        for name in paired_rows[0]
    }
    output["mismatched_color_support_kl"] = np.asarray(
        mismatched_kl,
        dtype=np.float64,
    )
    output["document_color_support_input_conditioning"] = np.asarray(
        [
            (mismatched - paired["color_support_kl"])
            / max(mismatched, paired["color_support_kl"], eps)
            for paired, mismatched in zip(
                paired_rows,
                mismatched_kl,
                strict=True,
            )
        ],
        dtype=np.float64,
    )
    output["document_color_support_gate_margin"] = np.asarray(
        document_margins,
        dtype=np.float64,
    )
    output["allblack_or_unconditional_collapse"] = (
        output["document_color_support_gate_margin"] <= 0.0
    ).astype(np.float64)
    return output


def color_support_population_statistics(
    measurements: dict[str, np.ndarray],
    *,
    eps: float,
    acceptance_margin: float,
) -> dict[str, float]:
    """Return the population view derived from retained document columns."""

    output = {
        name: float(column.mean())
        for name, column in measurements.items()
        if name
        not in {
            "document_color_support_input_conditioning",
            "document_color_support_gate_margin",
            "allblack_or_unconditional_collapse",
            "mismatched_color_support_kl",
        }
    }
    mean_mismatched = float(
        measurements["mismatched_color_support_kl"].mean()
    )
    aggregate_conditioning = (
        mean_mismatched - output["color_support_kl"]
    ) / max(
        mean_mismatched,
        output["color_support_kl"],
        eps,
    )
    output.update(
        {
            "mismatched_color_support_kl": mean_mismatched,
            "color_support_input_conditioning": aggregate_conditioning,
            "mean_document_color_support_gate_margin": float(
                measurements["document_color_support_gate_margin"].mean()
            ),
            "conditional_color_support_gate_margin": float(
                min(
                    output["color_support_recovery_from_black"],
                    aggregate_conditioning,
                )
                - acceptance_margin
            ),
            "allblack_or_unconditional_collapse_fraction": float(
                measurements["allblack_or_unconditional_collapse"].mean()
            ),
        }
    )
    return output


def conditional_color_support_statistics(
    reconstructions: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    *,
    bins: int,
    eps: float,
    acceptance_margin: float,
) -> dict[str, float]:
    """Measure documents once, then derive the compatibility population view."""

    return color_support_population_statistics(
        conditional_color_support_measurements(
            reconstructions,
            targets,
            bins=bins,
            eps=eps,
            acceptance_margin=acceptance_margin,
        ),
        eps=eps,
        acceptance_margin=acceptance_margin,
    )


__all__ = [
    "color_support_population_statistics",
    "conditional_color_support_measurements",
    "conditional_color_support_statistics",
]
