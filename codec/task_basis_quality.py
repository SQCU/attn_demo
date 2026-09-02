"""One literal parser for retained task-basis quality metric names."""

from __future__ import annotations

from typing import Literal


QualityMetricCase = Literal[
    "mse",
    "channel_histogram_kl",
    "spatial",
    "color_distribution",
]


def quality_metric_case(
    name: str,
    *,
    required: bool = True,
) -> QualityMetricCase | None:
    """Classify one admitted quality metric, optionally returning no match."""

    match name, tuple(name.split("_")):
        case "total_coefficient_mse", _:
            return "mse"
        case _, ("error", "after", *_, "mse"):
            return "mse"
        case "coefficient_histogram_kl", _:
            return "channel_histogram_kl"
        case _, ("channel", "histogram", "kl", "after", *_):
            return "channel_histogram_kl"
        case _, ("spatial", "correlation", "error", "after", *_):
            return "spatial"
        case _, ("gradient", "cosine", "error", "after", *_):
            return "spatial"
        case _, (
            "color" | "chroma",
            "histogram",
            "kl" | "w1" | "conditioning",
            "after",
            *_,
        ):
            return "color_distribution"
        case unsupported:
            match required:
                case False:
                    return None
                case True:
                    raise ValueError(
                        "ordinary evaluation retained a disallowed quality "
                        f"metric: {unsupported!r}"
                    )


__all__ = ["QualityMetricCase", "quality_metric_case"]
