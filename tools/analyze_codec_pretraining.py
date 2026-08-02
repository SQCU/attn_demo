"""Analyze strict codec recovery, token rate, and training speed over time.

This tool consumes a ``trajectory.json`` report. Its checkpoint rows point at
the complete strict ``eval.json`` reports; those reports are loaded so that
every evaluated token budget, rather than only the full-rate summary, is
analyzed.

The headline quantities are distributional colour recovery and SDF→SVG
contour/volume recovery.  Raster MSE, PSNR, and SSIM are deliberately neither
read nor plotted.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
import json
import math
from pathlib import Path
from typing import Any


STRICT_METRICS = {
    "color_histogram_conditioning": "higher",
    "color_histogram_recovery_fraction": "higher",
    "color_histogram_w1": "lower",
    "sdf_svg_recovery_fraction": "higher",
    "sdf_svg_transport_distance": "lower",
    "texture_sdf_svg_transport_distance": "lower",
    "sdf_svg_contour_recovery_fraction": "higher",
    "sdf_svg_contour_transport": "lower",
    "sdf_svg_volume_recovery_fraction": "higher",
    "sdf_svg_volume_transport": "lower",
    "texture_sdf_svg_recovery_fraction": "higher",
}

TRAINING_LOSS_METRICS = (
    "loss",
    "structural_loss",
    "reconstruction_loss",
    "commitment_loss",
    "codebook_loss",
    "relative_quantization_error",
)

COARSE_RECOVERY_METRICS = (
    "color_histogram_conditioning",
    "color_histogram_recovery_fraction",
    "sdf_svg_contour_recovery_fraction",
    "sdf_svg_volume_recovery_fraction",
)

FINE_RECOVERY_METRICS = (
    "sdf_svg_contour_recovery_fraction",
    "sdf_svg_volume_recovery_fraction",
    "sdf_svg_recovery_fraction",
)

_THROUGHPUT_MARKERS = (
    "throughput",
    "per_second",
    "batches_per",
    "batch_per",
    "steps_per",
    "images_per",
    "samples_per",
    "tokens_per",
)
_COUNTER_NAMES = {
    "nfe",
    "nfes",
    "training_nfe",
    "training_nfes",
    "function_evaluations",
    "batches",
    "microbatches",
}
_BATCH_MARKERS = (
    "critical_batch",
    "gradient_noise",
    "noise_scale",
    "effective_batch",
    "batch_size",
    "microbatch",
    "gradient_accumulation",
)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _rounded(value: float | None, digits: int = 9) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _walk_numeric(
    value: Any,
    *,
    prefix: str = "",
) -> Iterable[tuple[str, float]]:
    """Yield finite scalar leaves without expanding bulky metric arrays."""
    if not isinstance(value, Mapping):
        return
    for raw_name, child in value.items():
        name = str(raw_name)
        path = f"{prefix}.{name}" if prefix else name
        if name in {
            "image_statistics_by_budget",
            "raster_space_by_budget",
            "definition_space_by_budget",
            "strict_image_evaluation",
        }:
            continue
        number = _number(child)
        if number is not None:
            yield path, number
        elif isinstance(child, Mapping):
            yield from _walk_numeric(child, prefix=path)


def _diagnostics(*sources: Mapping[str, Any]) -> tuple[dict, dict, dict]:
    throughput: dict[str, float] = {}
    batches: dict[str, float] = {}
    counters: dict[str, float] = {}
    for source in sources:
        for path, value in _walk_numeric(source):
            leaf = path.rsplit(".", 1)[-1].lower()
            lowered = path.lower()
            if any(marker in lowered for marker in _THROUGHPUT_MARKERS):
                throughput[path] = value
            if any(marker in lowered for marker in _BATCH_MARKERS):
                batches[path] = value
            if leaf in _COUNTER_NAMES:
                counters[path] = value
    return throughput, batches, counters


def _resolve_report(
    trajectory_path: Path,
    record: Mapping[str, Any],
) -> tuple[dict, str]:
    for key in ("strict_report", "eval_report", "report_data"):
        value = record.get(key)
        if isinstance(value, Mapping):
            return dict(value), f"embedded:{key}"

    value = record.get("report")
    if not isinstance(value, str):
        if "image_statistics_by_budget" in record:
            return dict(record), "embedded:checkpoint"
        raise ValueError(
            f"{trajectory_path}: checkpoint has no complete strict eval report"
        )
    raw_path = Path(value).expanduser()
    if raw_path.is_absolute():
        candidates = [raw_path]
        parts = raw_path.parts
        if "trajectory" in parts:
            marker = len(parts) - 1 - tuple(reversed(parts)).index(
                "trajectory"
            )
            candidates.append(
                trajectory_path.parent.joinpath(*parts[marker + 1 :])
            )
        candidates.append(
            trajectory_path.parent / raw_path.parent.name / raw_path.name
        )
    else:
        candidates = [trajectory_path.parent / raw_path, raw_path]
    for candidate in candidates:
        if candidate.is_file():
            resolved = candidate.resolve()
            return json.loads(resolved.read_text()), str(resolved)
    raise FileNotFoundError(
        f"{trajectory_path}: cannot resolve checkpoint report {value!r}"
    )


def _shape(report: Mapping[str, Any]) -> tuple[int, int] | None:
    value = report.get("evaluation_shape")
    if not isinstance(value, list) or len(value) != 2:
        return None
    height, width = (int(value[0]), int(value[1]))
    if height < 1 or width < 1:
        return None
    return height, width


def _budget_token_profile(
    report: Mapping[str, Any],
    budget: int,
) -> dict[str, Any]:
    overall = report.get("tokens", {})
    if not isinstance(overall, Mapping):
        overall = {}
    candidates = (
        report.get("tokens_by_budget"),
        report.get("token_statistics_by_budget"),
        overall.get("by_budget"),
    )
    budget_profile: Mapping[str, Any] = {}
    for candidate in candidates:
        if isinstance(candidate, Mapping):
            value = candidate.get(str(budget), candidate.get(budget))
            if isinstance(value, Mapping):
                budget_profile = value
                break

    protocol = report.get("training_protocol", {})
    vocabulary: Mapping[str, Any] = {}
    if isinstance(protocol, Mapping):
        candidate = protocol.get("token_vocabulary")
        if isinstance(candidate, Mapping):
            vocabulary = candidate

    def first_number(*values: Any) -> float | None:
        for value in values:
            number = _number(value)
            if number is not None:
                return number
        return None

    entropy_bits = first_number(
        budget_profile.get("unigram_bits"),
        budget_profile.get("entropy_bits"),
        overall.get("unigram_bits"),
    )
    fixed_bits = first_number(
        budget_profile.get("log2_vocab"),
        overall.get("log2_vocab"),
        vocabulary.get("bits_per_token"),
    )
    fixed_bytes_per_token = first_number(
        budget_profile.get("bytes_per_token"),
        vocabulary.get("bytes_per_token"),
    )
    if fixed_bytes_per_token is None and fixed_bits is not None:
        fixed_bytes_per_token = fixed_bits / 8.0
    if fixed_bits is None and fixed_bytes_per_token is not None:
        fixed_bits = fixed_bytes_per_token * 8.0

    top_mass = first_number(
        budget_profile.get("top10_mass"),
        overall.get("top10_mass"),
    )
    types = first_number(
        budget_profile.get("types"),
        overall.get("types"),
    )
    vocabulary_size = first_number(
        budget_profile.get("vocabulary_size"),
        overall.get("vocabulary_size"),
        vocabulary.get("rows"),
    )
    entropy_efficiency = (
        entropy_bits / fixed_bits
        if entropy_bits is not None
        and fixed_bits is not None
        and fixed_bits > 0.0
        else None
    )
    return {
        "entropy_bits_per_token": _rounded(entropy_bits),
        "fixed_width_bits_per_token": _rounded(fixed_bits),
        "fixed_width_bytes_per_token": _rounded(fixed_bytes_per_token),
        "entropy_efficiency": _rounded(entropy_efficiency),
        "top10_mass": _rounded(top_mass),
        "observed_types": int(types) if types is not None else None,
        "vocabulary_size": (
            int(vocabulary_size) if vocabulary_size is not None else None
        ),
    }


def _rate_row(
    report: Mapping[str, Any],
    budget: int,
    metrics: Mapping[str, Any],
) -> dict[str, Any]:
    missing = [name for name in STRICT_METRICS if _number(metrics.get(name)) is None]
    if missing:
        raise ValueError(
            f"budget {budget} is not a strict eval; missing {', '.join(missing)}"
        )
    shape = _shape(report)
    pixels = shape[0] * shape[1] if shape is not None else None
    token_profile = _budget_token_profile(report, budget)
    entropy_bits = token_profile["entropy_bits_per_token"]
    fixed_bits = token_profile["fixed_width_bits_per_token"]
    entropy_bytes = (
        budget * entropy_bits / 8.0 if entropy_bits is not None else None
    )
    fixed_bytes = budget * fixed_bits / 8.0 if fixed_bits is not None else None
    strict_values = {
        name: _rounded(_number(metrics[name]), 6)
        for name in STRICT_METRICS
    }
    preferred_bytes = entropy_bytes if entropy_bytes is not None else fixed_bytes
    return {
        "tokens": budget,
        "rate": {
            "entropy_coded_bytes_estimate": _rounded(entropy_bytes),
            "fixed_width_bitpacked_bytes": _rounded(fixed_bytes),
            "entropy_bits_per_pixel": _rounded(
                entropy_bits * budget / pixels
                if entropy_bits is not None and pixels is not None
                else None
            ),
            "fixed_width_bits_per_pixel": _rounded(
                fixed_bits * budget / pixels
                if fixed_bits is not None and pixels is not None
                else None
            ),
        },
        "token_concentration": token_profile,
        "metrics": strict_values,
        "recovery_per_transmitted_byte": {
            "byte_model": (
                "entropy_coded_estimate"
                if entropy_bytes is not None
                else "fixed_width_bitpacked"
                if fixed_bytes is not None
                else None
            ),
            **{
                name: _rounded(
                    strict_values[name] / preferred_bytes
                    if preferred_bytes is not None and preferred_bytes > 0.0
                    else None
                )
                for name in COARSE_RECOVERY_METRICS
            },
        },
    }


def _dynamics(
    times: list[float],
    values: list[float],
    orientation: str,
) -> dict[str, Any]:
    if len(times) != len(values):
        raise ValueError("learning-dynamics times and values must align")
    unique = {}
    for seconds, value in zip(times, values):
        unique[float(seconds)] = float(value)
    points = sorted(unique.items())
    if len(points) < 2:
        raise ValueError("learning dynamics need at least two wallclock points")
    times = [point[0] for point in points]
    values = [point[1] for point in points]
    sign = 1.0 if orientation == "higher" else -1.0
    interval_slopes: list[float | None] = []
    for left in range(len(times) - 1):
        duration = times[left + 1] - times[left]
        interval_slopes.append(
            None
            if duration <= 0.0
            else sign * (values[left + 1] - values[left]) / duration
        )
    curvature: list[float | None] = []
    for center in range(1, len(times) - 1):
        left_duration = times[center] - times[center - 1]
        right_duration = times[center + 1] - times[center]
        span = times[center + 1] - times[center - 1]
        if min(left_duration, right_duration, span) <= 0.0:
            curvature.append(None)
            continue
        left_slope = sign * (
            values[center] - values[center - 1]
        ) / left_duration
        right_slope = sign * (
            values[center + 1] - values[center]
        ) / right_duration
        curvature.append(2.0 * (right_slope - left_slope) / span)

    total_duration = times[-1] - times[0]
    valid_slopes = [value for value in interval_slopes if value is not None]
    return {
        "orientation": orientation,
        "observations": len(values),
        "curvature_available": len(values) >= 3,
        "net_oriented_improvement": _rounded(
            sign * (values[-1] - values[0])
        ),
        "mean_oriented_improvement_per_second": _rounded(
            sign * (values[-1] - values[0]) / total_duration
            if total_duration > 0.0
            else None
        ),
        "mean_oriented_improvement_per_minute": _rounded(
            60.0 * sign * (values[-1] - values[0]) / total_duration
            if total_duration > 0.0
            else None
        ),
        "latest_oriented_improvement_per_second": _rounded(
            valid_slopes[-1] if valid_slopes else None
        ),
        "latest_oriented_improvement_per_minute": _rounded(
            60.0 * valid_slopes[-1] if valid_slopes else None
        ),
        "interval_oriented_improvement_per_second": [
            _rounded(value) for value in interval_slopes
        ],
        "interval_oriented_improvement_per_minute": [
            _rounded(None if value is None else 60.0 * value)
            for value in interval_slopes
        ],
        "curvature_per_second2": [
            _rounded(value, 12) for value in curvature
        ],
        "curvature_per_minute2": [
            _rounded(None if value is None else 3600.0 * value, 9)
            for value in curvature
        ],
    }


def _coefficient_of_variation(values: list[float]) -> float | None:
    if not values:
        return None
    mean = sum(values) / len(values)
    if mean == 0.0:
        return None
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance) / abs(mean)


def _jpeg_equivalent_rate(
    examples_per_second: float,
    mean_bytes_per_image: float,
) -> dict[str, float]:
    bytes_per_minute = examples_per_second * 60.0 * mean_bytes_per_image
    return {
        "bytes_per_minute": _rounded(bytes_per_minute, 3),
        "decimal_mb_per_minute": _rounded(bytes_per_minute / 1_000_000.0),
        "mib_per_minute": _rounded(bytes_per_minute / 2**20),
    }


def _training_metric_dynamics(
    rows: list[Mapping[str, Any]],
    metric: str,
) -> dict[str, Any]:
    points = []
    for row in rows:
        seconds = _number(row.get("seconds"))
        value = _number(row.get(metric))
        if seconds is not None and value is not None:
            points.append((seconds, value))
    points.sort()
    # One synchronized interval should own one timestamp. Retain the last row
    # if a legacy stream accidentally repeated it.
    unique = {}
    for seconds, value in points:
        unique[seconds] = value
    points = sorted(unique.items())
    if len(points) < 3:
        return {
            "orientation": "lower",
            "observations": len(points),
            "available": False,
            "reason": "at least three finite wallclock observations are required",
        }
    times = [point[0] for point in points]
    values = [point[1] for point in points]
    result = _dynamics(times, values, "lower")
    result["available"] = True
    return result


def analyze_training_log(
    training_log: str | Path,
) -> dict[str, Any]:
    """Measure optimizer stability and JPEG-equivalent input per wallclock."""

    path = Path(training_log).expanduser().resolve()
    records = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"{path}: empty training telemetry")
    initial = next(
        (record for record in records if record.get("phase") == "initial"),
        None,
    )
    final = next(
        (
            record
            for record in reversed(records)
            if record.get("phase") == "final"
        ),
        None,
    )
    train_rows = [
        record for record in records if record.get("phase") == "train"
    ]
    if initial is None or final is None or not train_rows:
        raise ValueError(
            f"{path}: training log needs initial, train, and final records"
        )

    exchange = initial.get("jpeg_rate_exchange")
    if not isinstance(exchange, Mapping):
        exchange = final.get("jpeg_rate_exchange")
    if not isinstance(exchange, Mapping):
        raise ValueError(f"{path}: missing measured JPEG exchange rates")
    jpeg_bytes = {}
    for label, key in (
        ("jpeg_q2", "jpeg_q2_mean_bytes"),
        ("jpeg_q80", "jpeg_q80_mean_bytes"),
    ):
        value = _number(exchange.get(key))
        if value is None or value <= 0.0:
            raise ValueError(f"{path}: invalid {key}")
        jpeg_bytes[label] = value

    state = final.get("throughput_state")
    if not isinstance(state, Mapping):
        raise ValueError(f"{path}: missing final throughput_state")
    active_seconds = _number(state.get("active_train_seconds"))
    attempted_examples = _number(state.get("examples"))
    attempted_updates = _number(state.get("optimizer_attempts"))
    finite_updates = _number(state.get("optimizer_updates"))
    if (
        active_seconds is None
        or active_seconds <= 0.0
        or attempted_examples is None
        or attempted_updates is None
        or finite_updates is None
    ):
        raise ValueError(f"{path}: incomplete final throughput counters")

    applied_examples = _number(state.get("applied_examples"))
    applied_examples_source = "throughput_state.applied_examples"
    if applied_examples is None:
        # Backward-compatible exact reconstruction for logs whose synchronized
        # rows all used one effective batch within each interval.
        applied_examples = sum(
            int(row.get("interval_finite_updates", 0))
            * int(row.get("effective_batch", 0))
            for row in train_rows
        )
        applied_examples_source = (
            "sum(interval_finite_updates * interval_effective_batch)"
        )
    raw_examples_per_second = attempted_examples / active_seconds
    applied_examples_per_second = applied_examples / active_seconds

    interval_points = []
    cumulative_attempts = 0
    cumulative_finite = 0
    cumulative_clipped = 0
    for row in train_rows:
        seconds = _number(row.get("seconds"))
        raw_rate = _number(row.get("training_examples_per_second"))
        attempts = int(row.get("interval_updates", 0))
        finite = int(row.get("interval_finite_updates", 0))
        clipped = int(row.get("interval_clipped_updates", 0))
        finite_rate = _number(
            row.get("finite_update_training_examples_per_second")
        )
        if finite_rate is None and raw_rate is not None and attempts > 0:
            finite_rate = raw_rate * finite / attempts
        cumulative_attempts += attempts
        cumulative_finite += finite
        cumulative_clipped += clipped
        interval_points.append(
            {
                "wallclock_seconds": _rounded(seconds),
                "wallclock_minutes": _rounded(
                    None if seconds is None else seconds / 60.0
                ),
                "step": int(row.get("step", 0)),
                "effective_batch": int(row.get("effective_batch", 0)),
                "attempted_updates": attempts,
                "finite_updates": finite,
                "clipped_updates": clipped,
                "cumulative_finite_update_fraction": _rounded(
                    cumulative_finite / cumulative_attempts
                    if cumulative_attempts
                    else None
                ),
                "cumulative_clipped_update_fraction": _rounded(
                    cumulative_clipped / cumulative_attempts
                    if cumulative_attempts
                    else None
                ),
                "training_examples_per_second": _rounded(raw_rate),
                "finite_update_training_examples_per_second": _rounded(
                    finite_rate
                ),
                "jpeg_equivalent_input": {
                    label: {
                        "raw": (
                            None
                            if raw_rate is None
                            else _jpeg_equivalent_rate(raw_rate, mean_bytes)
                        ),
                        "finite_update": (
                            None
                            if finite_rate is None
                            else _jpeg_equivalent_rate(
                                finite_rate,
                                mean_bytes,
                            )
                        ),
                    }
                    for label, mean_bytes in jpeg_bytes.items()
                },
                "losses": {
                    name: _rounded(_number(row.get(name)))
                    for name in TRAINING_LOSS_METRICS
                },
                "gradient_norm_mean": _rounded(
                    _number(row.get("gradient_norm_mean"))
                ),
                "gradient_norm_max": _rounded(
                    _number(row.get("gradient_norm_max"))
                ),
                "interval_update_health": row.get(
                    "interval_update_health",
                    [],
                ),
            }
        )

    clipped_updates = sum(
        int(row.get("interval_clipped_updates", 0))
        for row in train_rows
    )
    raw_interval_rates = [
        value
        for value in (
            _number(row.get("training_examples_per_second"))
            for row in train_rows
        )
        if value is not None
    ]
    losses = [
        value
        for value in (_number(row.get("loss")) for row in train_rows)
        if value is not None
    ]
    critical_reports = final.get("critical_batch_by_rate_bin")
    identifiable_bins = 0
    total_bins = 0
    if isinstance(critical_reports, list):
        total_bins = len(critical_reports)
        identifiable_bins = sum(
            bool(report.get("identifiable"))
            for report in critical_reports
            if isinstance(report, Mapping)
        )

    return {
        "source": str(path),
        "seed": int(final.get("seed", initial.get("seed", 0))),
        "parameters": int(initial.get("parameters", 0)),
        "configured_learning_rate": _rounded(
            _number(initial.get("learning_rate"))
        ),
        "bf16": bool(initial.get("bf16")),
        "training_minutes": _rounded(
            _number(final.get("seconds")) / 60.0
            if _number(final.get("seconds")) is not None
            else None
        ),
        "active_training_minutes": _rounded(active_seconds / 60.0),
        "steps": int(final.get("step", 0)),
        "images_seen": int(final.get("images_seen", attempted_examples)),
        "failure": final.get("failure"),
        "jpeg_exchange": {
            "measurement_views": exchange.get("measurement_views"),
            "jpeg_encoder": exchange.get("jpeg_encoder"),
            "mean_bytes_per_image": {
                label: _rounded(value)
                for label, value in jpeg_bytes.items()
            },
        },
        "jpeg_equivalent_input_per_minute": {
            label: {
                "raw_attempted": _jpeg_equivalent_rate(
                    raw_examples_per_second,
                    mean_bytes,
                ),
                "finite_update": _jpeg_equivalent_rate(
                    applied_examples_per_second,
                    mean_bytes,
                ),
            }
            for label, mean_bytes in jpeg_bytes.items()
        },
        "training_velocity": {
            "attempted_images_per_second": _rounded(
                raw_examples_per_second
            ),
            "finite_update_images_per_second": _rounded(
                applied_examples_per_second
            ),
            "attempted_images_per_minute": _rounded(
                raw_examples_per_second * 60.0
            ),
            "finite_update_images_per_minute": _rounded(
                applied_examples_per_second * 60.0
            ),
            "finite_optimizer_updates_per_minute": _rounded(
                finite_updates * 60.0 / active_seconds
            ),
        },
        "stability": {
            "attempted_updates": int(attempted_updates),
            "finite_updates": int(finite_updates),
            "finite_update_fraction": _rounded(
                finite_updates / attempted_updates
                if attempted_updates
                else None
            ),
            "attempted_examples": int(attempted_examples),
            "applied_examples": int(applied_examples),
            "applied_examples_source": applied_examples_source,
            "clipped_updates_observed_in_train_rows": clipped_updates,
            "clipped_update_fraction_observed_in_train_rows": _rounded(
                clipped_updates / attempted_updates
                if attempted_updates
                else None
            ),
            "nonfinite_gradient_intervals": sum(
                row.get("gradient_norm_max") is None
                for row in interval_points
            ),
            "throughput_coefficient_of_variation": _rounded(
                _coefficient_of_variation(raw_interval_rates)
            ),
            "training_loss_coefficient_of_variation": _rounded(
                _coefficient_of_variation(losses)
            ),
            "critical_batch_identifiable_rate_bins": identifiable_bins,
            "critical_batch_total_rate_bins": total_bins,
            "gradient_failure_reports": [
                row["gradient_failure_report"]
                for row in train_rows
                if isinstance(row.get("gradient_failure_report"), Mapping)
            ],
        },
        "loss_descent": {
            name: _training_metric_dynamics(train_rows, name)
            for name in TRAINING_LOSS_METRICS
        },
        "intervals": interval_points,
    }


def _common_counter(
    checkpoints: list[dict[str, Any]],
    names: set[str],
) -> str | None:
    common: set[str] | None = None
    for checkpoint in checkpoints:
        keys = {
            path
            for path in checkpoint["counters"]
            if path.rsplit(".", 1)[-1].lower() in names
        }
        common = keys if common is None else common & keys
    if not common:
        return None
    for path in sorted(common):
        values = [checkpoint["counters"][path] for checkpoint in checkpoints]
        if all(right >= left for left, right in zip(values, values[1:])):
            return path
    return None


def _rate_marginals(
    final_rates: Mapping[str, Mapping[str, Any]],
    budgets: list[int],
) -> list[dict[str, Any]]:
    rows = []
    for lower, upper in zip(budgets, budgets[1:]):
        left = final_rates[str(lower)]
        right = final_rates[str(upper)]
        left_entropy = left["rate"]["entropy_coded_bytes_estimate"]
        right_entropy = right["rate"]["entropy_coded_bytes_estimate"]
        left_fixed = left["rate"]["fixed_width_bitpacked_bytes"]
        right_fixed = right["rate"]["fixed_width_bitpacked_bytes"]
        if left_entropy is not None and right_entropy is not None:
            byte_model = "entropy_coded_estimate"
            byte_delta = right_entropy - left_entropy
        elif left_fixed is not None and right_fixed is not None:
            byte_model = "fixed_width_bitpacked"
            byte_delta = right_fixed - left_fixed
        else:
            byte_model = None
            byte_delta = None
        rows.append(
            {
                "lower_tokens": lower,
                "upper_tokens": upper,
                "byte_model": byte_model,
                "additional_transmitted_bytes": _rounded(byte_delta),
                "marginal_oriented_improvement_per_byte": {
                    metric: _rounded(
                        (
                            (1.0 if orientation == "higher" else -1.0)
                            * (
                                right["metrics"][metric]
                                - left["metrics"][metric]
                            )
                            / byte_delta
                        )
                        if byte_delta is not None and byte_delta > 0.0
                        else None
                    )
                    for metric, orientation in STRICT_METRICS.items()
                },
            }
        )
    return rows


def _attach_interval_throughput(checkpoints: list[dict[str, Any]]) -> None:
    nfe_path = _common_counter(
        checkpoints,
        {"nfe", "nfes", "training_nfe", "training_nfes", "function_evaluations"},
    )
    batch_path = _common_counter(checkpoints, {"batches", "microbatches"})
    for index, checkpoint in enumerate(checkpoints):
        if index == 0:
            checkpoint["interval_throughput_from_previous"] = None
            continue
        previous = checkpoints[index - 1]
        duration = checkpoint["wallclock_seconds"] - previous["wallclock_seconds"]
        row: dict[str, float | None] = {
            "optimizer_steps_per_second": None,
            "images_per_second": None,
        }
        if duration > 0.0:
            row["optimizer_steps_per_second"] = _rounded(
                (checkpoint["steps"] - previous["steps"]) / duration
            )
            if (
                checkpoint["images_seen"] is not None
                and previous["images_seen"] is not None
            ):
                row["images_per_second"] = _rounded(
                    (checkpoint["images_seen"] - previous["images_seen"])
                    / duration
                )
            if nfe_path is not None:
                row["nfes_per_second"] = _rounded(
                    (
                        checkpoint["counters"][nfe_path]
                        - previous["counters"][nfe_path]
                    )
                    / duration
                )
            if batch_path is not None:
                row["batches_per_second"] = _rounded(
                    (
                        checkpoint["counters"][batch_path]
                        - previous["counters"][batch_path]
                    )
                    / duration
                )
        checkpoint["interval_throughput_from_previous"] = row


def analyze_trajectory(
    trajectory_path: str | Path,
    *,
    label: str | None = None,
) -> dict[str, Any]:
    path = Path(trajectory_path).expanduser().resolve()
    trajectory = json.loads(path.read_text())
    raw_checkpoints = trajectory.get("checkpoints")
    if not isinstance(raw_checkpoints, list) or len(raw_checkpoints) < 3:
        raise ValueError(f"{path}: pretraining analysis requires >=3 checkpoints")

    checkpoints = []
    for raw_record in raw_checkpoints:
        if not isinstance(raw_record, Mapping):
            raise ValueError(f"{path}: checkpoint rows must be JSON objects")
        report, report_source = _resolve_report(path, raw_record)
        statistics = report.get("image_statistics_by_budget")
        if not isinstance(statistics, Mapping) or not statistics:
            raise ValueError(
                f"{report_source}: missing strict image_statistics_by_budget"
            )
        rates = {}
        for raw_budget, metric_values in statistics.items():
            if not isinstance(metric_values, Mapping):
                continue
            budget = int(raw_budget)
            if budget < 1:
                raise ValueError(f"{report_source}: token budgets must be positive")
            rates[str(budget)] = _rate_row(report, budget, metric_values)
        if not rates:
            raise ValueError(f"{report_source}: no usable token budgets")

        steps = int(report.get("steps", raw_record.get("steps", 0)))
        seconds = _number(
            report.get(
                "training_seconds",
                raw_record.get("training_seconds"),
            )
        )
        if seconds is None or seconds < 0.0:
            raise ValueError(f"{report_source}: invalid training wallclock")
        images_seen_value = report.get(
            "images_seen",
            raw_record.get("images_seen"),
        )
        images_seen = (
            int(images_seen_value)
            if _number(images_seen_value) is not None
            else None
        )
        throughput, batches, counters = _diagnostics(raw_record, report)
        shape = _shape(report)
        checkpoints.append(
            {
                "report": report_source,
                "steps": steps,
                "images_seen": images_seen,
                "wallclock_seconds": seconds,
                "evaluation_shape": list(shape) if shape is not None else None,
                "aspect_ratio_width_over_height": _rounded(
                    shape[1] / shape[0] if shape is not None else None
                ),
                "rates": rates,
                "reported_throughput": {
                    name: _rounded(value)
                    for name, value in sorted(throughput.items())
                },
                "batch_and_noise_scale_diagnostics": {
                    name: _rounded(value)
                    for name, value in sorted(batches.items())
                },
                "counters": {
                    name: _rounded(value)
                    for name, value in sorted(counters.items())
                },
            }
        )

    checkpoints.sort(key=lambda row: (row["wallclock_seconds"], row["steps"]))
    _attach_interval_throughput(checkpoints)

    budget_sets = [
        {int(value) for value in checkpoint["rates"]}
        for checkpoint in checkpoints
    ]
    comparable_budgets = sorted(set.intersection(*budget_sets))
    if not comparable_budgets:
        raise ValueError(f"{path}: checkpoints share no evaluation token budget")
    times = [float(checkpoint["wallclock_seconds"]) for checkpoint in checkpoints]
    if len(set(times)) < 2:
        raise ValueError(f"{path}: need >=2 distinct wallclock observations")

    dynamics = {}
    for budget in comparable_budgets:
        row = {}
        for metric, orientation in STRICT_METRICS.items():
            values = [
                float(checkpoint["rates"][str(budget)]["metrics"][metric])
                for checkpoint in checkpoints
            ]
            row[metric] = _dynamics(times, values, orientation)
        dynamics[str(budget)] = row

    low_budget = comparable_budgets[0]
    full_budget = comparable_budgets[-1]
    final_checkpoint = checkpoints[-1]
    final_rates = {
        str(budget): final_checkpoint["rates"][str(budget)]
        for budget in comparable_budgets
    }
    shapes = sorted(
        {
            tuple(checkpoint["evaluation_shape"])
            for checkpoint in checkpoints
            if checkpoint["evaluation_shape"] is not None
        }
    )
    default_label = trajectory.get("scheme") or path.parent.name or path.stem
    return {
        "label": label or str(default_label),
        "source": str(path),
        "scheme": trajectory.get("scheme"),
        "config": trajectory.get("config"),
        "rate_metadata": {
            "comparable_token_budgets": comparable_budgets,
            "low_token_budget": low_budget,
            "full_token_budget": full_budget,
            "evaluation_shapes": [list(shape) for shape in shapes],
            "rectangular_evaluation_supported": any(
                height != width for height, width in shapes
            ),
            "byte_accounting": {
                "entropy_coded": (
                    "budget * measured unigram entropy / 8; an estimate unless "
                    "the report contains budget-specific token entropy"
                ),
                "fixed_width_bitpacked": (
                    "budget * log2(vocabulary size) / 8"
                ),
            },
        },
        "checkpoints": checkpoints,
        "learning_dynamics_by_budget": dynamics,
        "final_rate_frontier": final_rates,
        "summary": {
            "low_token_coarse_recovery": {
                name: final_rates[str(low_budget)]["metrics"][name]
                for name in COARSE_RECOVERY_METRICS
            },
            "full_rate_fine_recovery": {
                name: final_rates[str(full_budget)]["metrics"][name]
                for name in FINE_RECOVERY_METRICS
            },
            "low_token_coarse_learning_dynamics": {
                name: dynamics[str(low_budget)][name]
                for name in COARSE_RECOVERY_METRICS
            },
            "full_rate_fine_learning_dynamics": {
                name: dynamics[str(full_budget)][name]
                for name in FINE_RECOVERY_METRICS
            },
            "final_marginal_recovery_per_byte": _rate_marginals(
                final_rates,
                comparable_budgets,
            ),
        },
    }


def build_analysis(
    trajectory_paths: list[str | Path],
    *,
    labels: list[str] | None = None,
    training_logs: list[str | Path] | None = None,
) -> dict[str, Any]:
    if not trajectory_paths:
        raise ValueError("at least one trajectory is required")
    if labels is not None and len(labels) != len(trajectory_paths):
        raise ValueError("--label count must match --trajectory count")
    if training_logs is not None and len(training_logs) != len(
        trajectory_paths
    ):
        raise ValueError(
            "--training-log count must match --trajectory count"
        )
    trajectories = [
        analyze_trajectory(
            path,
            label=None if labels is None else labels[index],
        )
        for index, path in enumerate(trajectory_paths)
    ]
    if training_logs is not None:
        for index, trajectory in enumerate(trajectories):
            training = analyze_training_log(training_logs[index])
            trajectory["training_wallclock"] = training
            final_checkpoint = trajectory["checkpoints"][-1]
            if training["steps"] != final_checkpoint["steps"]:
                raise ValueError(
                    "training log and strict trajectory final steps differ: "
                    f"{training['steps']} != {final_checkpoint['steps']}"
                )
    return {
        "version": 1,
        "purpose": (
            "strict recovery gained per wallclock second and transmitted "
            "byte across the codec pretraining trajectory"
        ),
        "metric_orientation": STRICT_METRICS,
        "excluded_headline_metrics": ["mse", "psnr", "ssim", "ms_ssim"],
        "trajectories": trajectories,
        "figures": {
            "recovery_trajectory_png": "recovery_trajectory.png",
            "recovery_trajectory_svg": "recovery_trajectory.svg",
            "final_rate_frontier_png": "final_rate_frontier.png",
            "final_rate_frontier_svg": "final_rate_frontier.svg",
            "performance_trajectory_png": "performance_trajectory.png",
            "performance_trajectory_svg": "performance_trajectory.svg",
            "training_wallclock_png": "training_wallclock.png",
            "training_wallclock_svg": "training_wallclock.svg",
        },
    }


def _matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "pretraining plots require `uv sync --extra viz`"
        ) from error
    return plt


def _plot_recovery(destination: Path, trajectories: list[dict]) -> None:
    plt = _matplotlib()
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    panels = (
        (
            axes[0, 0],
            "low_token_budget",
            (
                ("color_histogram_conditioning", "hist conditioning"),
                ("color_histogram_recovery_fraction", "colour recovery"),
            ),
            "low-token colour recovery",
        ),
        (
            axes[0, 1],
            "low_token_budget",
            (
                ("sdf_svg_contour_recovery_fraction", "contour"),
                ("sdf_svg_volume_recovery_fraction", "volume"),
            ),
            "low-token geometry recovery",
        ),
        (
            axes[1, 0],
            "full_token_budget",
            (
                ("sdf_svg_contour_recovery_fraction", "contour"),
                ("sdf_svg_volume_recovery_fraction", "volume"),
                ("sdf_svg_recovery_fraction", "combined"),
            ),
            "full-rate fine recovery",
        ),
        (
            axes[1, 1],
            "full_token_budget",
            (
                ("color_histogram_recovery_fraction", "colour"),
                ("sdf_svg_recovery_fraction", "geometry"),
            ),
            "full-rate conditional recovery",
        ),
    )
    styles = ("-", "--", ":")
    for axis, budget_key, metrics, title in panels:
        for trajectory in trajectories:
            budget = trajectory["rate_metadata"][budget_key]
            times = [
                checkpoint["wallclock_seconds"]
                for checkpoint in trajectory["checkpoints"]
            ]
            for index, (metric, metric_label) in enumerate(metrics):
                values = [
                    checkpoint["rates"][str(budget)]["metrics"][metric]
                    for checkpoint in trajectory["checkpoints"]
                ]
                axis.plot(
                    times,
                    values,
                    linestyle=styles[index],
                    marker="o",
                    linewidth=2,
                    label=f"{trajectory['label']} · {metric_label}",
                )
        axis.axhline(0.0, color="black", linewidth=0.7, alpha=0.5)
        axis.set_title(title)
        axis.set_xlabel("training wallclock seconds")
        axis.set_ylabel("recovery fraction / conditioning")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7)
    figure.suptitle(
        "Strict colour and SDF→SVG recovery over pretraining",
        fontsize=14,
    )
    figure.savefig(destination.with_suffix(".png"), dpi=160)
    figure.savefig(destination.with_suffix(".svg"))
    plt.close(figure)


def _frontier_x(rate_row: Mapping[str, Any]) -> tuple[float | None, str]:
    rate = rate_row["rate"]
    entropy = rate.get("entropy_coded_bytes_estimate")
    if entropy is not None:
        return float(entropy), "estimated entropy-coded bytes"
    fixed = rate.get("fixed_width_bitpacked_bytes")
    if fixed is not None:
        return float(fixed), "fixed-width bitpacked bytes"
    return None, "token count (byte rate unavailable)"


def _plot_rate_frontier(destination: Path, trajectories: list[dict]) -> None:
    plt = _matplotlib()
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    x_labels = set()
    for trajectory in trajectories:
        budgets = trajectory["rate_metadata"]["comparable_token_budgets"]
        rates = trajectory["final_rate_frontier"]
        x_values = []
        label = ""
        for budget in budgets:
            value, label = _frontier_x(rates[str(budget)])
            if value is None:
                value = float(budget)
            x_values.append(value)
        x_labels.add(label)
        for metric, metric_label, style in (
            ("color_histogram_conditioning", "hist conditioning", "-"),
            ("color_histogram_recovery_fraction", "colour recovery", "--"),
        ):
            axes[0].plot(
                x_values,
                [rates[str(budget)]["metrics"][metric] for budget in budgets],
                marker="o",
                linestyle=style,
                linewidth=2,
                label=f"{trajectory['label']} · {metric_label}",
            )
        for metric, metric_label, style in (
            ("sdf_svg_contour_recovery_fraction", "contour", "-"),
            ("sdf_svg_volume_recovery_fraction", "volume", "--"),
            ("sdf_svg_recovery_fraction", "combined", ":"),
        ):
            axes[1].plot(
                x_values,
                [rates[str(budget)]["metrics"][metric] for budget in budgets],
                marker="o",
                linestyle=style,
                linewidth=2,
                label=f"{trajectory['label']} · {metric_label}",
            )
    x_label = next(iter(x_labels)) if len(x_labels) == 1 else "transmitted bytes"
    for axis, title in zip(
        axes,
        ("final colour rate frontier", "final SDF→SVG rate frontier"),
    ):
        axis.axhline(0.0, color="black", linewidth=0.7, alpha=0.5)
        axis.set_title(title)
        axis.set_xlabel(x_label)
        axis.set_ylabel("conditional recovery")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7)
    figure.suptitle(
        "Final strict recovery per transmitted token byte",
        fontsize=14,
    )
    figure.savefig(destination.with_suffix(".png"), dpi=160)
    figure.savefig(destination.with_suffix(".svg"))
    plt.close(figure)


def _series_for_path(
    checkpoints: list[dict],
    section: str,
    path: str,
) -> list[float | None]:
    return [
        checkpoint[section].get(path)
        for checkpoint in checkpoints
    ]


def _plot_performance(destination: Path, trajectories: list[dict]) -> None:
    plt = _matplotlib()
    figure, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for trajectory in trajectories:
        checkpoints = trajectory["checkpoints"]
        times = [checkpoint["wallclock_seconds"] for checkpoint in checkpoints]
        interval_times = times[1:]
        for name, label, style in (
            ("optimizer_steps_per_second", "optimizer steps/s", "-"),
            ("images_per_second", "images/s", "--"),
            ("nfes_per_second", "NFEs/s", ":"),
            ("batches_per_second", "batches/s", "-."),
        ):
            values = [
                checkpoint["interval_throughput_from_previous"].get(name)
                if checkpoint["interval_throughput_from_previous"] is not None
                else None
                for checkpoint in checkpoints[1:]
            ]
            points = [
                (time, value)
                for time, value in zip(interval_times, values)
                if value is not None
            ]
            if points:
                axes[0].plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    marker="o",
                    linestyle=style,
                    label=f"{trajectory['label']} · {label}",
                )
        throughput_paths = sorted(
            set().union(
                *(
                    set(checkpoint["reported_throughput"])
                    for checkpoint in checkpoints
                )
            )
        )
        for path in throughput_paths[:4]:
            values = _series_for_path(
                checkpoints,
                "reported_throughput",
                path,
            )
            points = [
                (time, value)
                for time, value in zip(times, values)
                if value is not None
            ]
            if points:
                axes[0].plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    marker="x",
                    linestyle=":",
                    label=f"{trajectory['label']} · {path.rsplit('.', 1)[-1]}",
                )

        batch_paths = sorted(
            set().union(
                *(
                    set(checkpoint["batch_and_noise_scale_diagnostics"])
                    for checkpoint in checkpoints
                )
            )
        )
        for path in batch_paths[:4]:
            values = _series_for_path(
                checkpoints,
                "batch_and_noise_scale_diagnostics",
                path,
            )
            points = [
                (time, value)
                for time, value in zip(times, values)
                if value is not None
            ]
            if points:
                axes[1].plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    marker="o",
                    label=f"{trajectory['label']} · {path.rsplit('.', 1)[-1]}",
                )

        full_budget = trajectory["rate_metadata"]["full_token_budget"]
        entropy_efficiency = [
            checkpoint["rates"][str(full_budget)]["token_concentration"][
                "entropy_efficiency"
            ]
            for checkpoint in checkpoints
        ]
        top10 = [
            checkpoint["rates"][str(full_budget)]["token_concentration"][
                "top10_mass"
            ]
            for checkpoint in checkpoints
        ]
        for values, label, style in (
            (entropy_efficiency, "entropy / fixed bits", "-"),
            (top10, "top-10 token mass", "--"),
        ):
            points = [
                (time, value)
                for time, value in zip(times, values)
                if value is not None
            ]
            if points:
                axes[2].plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    marker="o",
                    linestyle=style,
                    label=f"{trajectory['label']} · {label}",
                )

    for axis, title, ylabel in (
        (axes[0], "measured interval throughput", "work per second"),
        (axes[1], "critical-batch / noise-scale reports", "reported value"),
        (axes[2], "token concentration", "fraction"),
    ):
        axis.set_title(title)
        axis.set_xlabel("training wallclock seconds")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        handles, _ = axis.get_legend_handles_labels()
        if handles:
            axis.legend(fontsize=7)
        else:
            axis.text(
                0.5,
                0.5,
                "not reported",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
    figure.suptitle(
        "Wallclock efficiency, batch scale, and token concentration",
        fontsize=14,
    )
    figure.savefig(destination.with_suffix(".png"), dpi=160)
    figure.savefig(destination.with_suffix(".svg"))
    plt.close(figure)


def _plot_training_wallclock(
    destination: Path,
    trajectories: list[dict],
) -> None:
    plt = _matplotlib()
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
        constrained_layout=True,
    )
    batch_axis = axes[1, 1].twinx()
    plotted = False
    for trajectory in trajectories:
        training = trajectory.get("training_wallclock")
        if not isinstance(training, Mapping):
            continue
        intervals = training.get("intervals", [])
        if not intervals:
            continue
        plotted = True
        label = trajectory["label"]
        times = [row["wallclock_minutes"] for row in intervals]

        for metric, metric_label, style in (
            ("loss", "total", "-"),
            ("structural_loss", "structural", "--"),
            ("reconstruction_loss", "pixel reconstruction", ":"),
        ):
            points = [
                (time, row["losses"].get(metric))
                for time, row in zip(times, intervals)
                if time is not None and row["losses"].get(metric) is not None
            ]
            if points:
                axes[0, 0].plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    linestyle=style,
                    linewidth=1.7,
                    label=f"{label} · {metric_label}",
                )

        for jpeg_label, color in (
            ("jpeg_q2", "tab:blue"),
            ("jpeg_q80", "tab:orange"),
        ):
            for rate_kind, style in (
                ("raw", "-"),
                ("finite_update", "--"),
            ):
                points = []
                for time, row in zip(times, intervals):
                    rate = row["jpeg_equivalent_input"][jpeg_label][rate_kind]
                    if time is not None and rate is not None:
                        points.append((time, rate["mib_per_minute"]))
                if points:
                    axes[0, 1].plot(
                        [point[0] for point in points],
                        [point[1] for point in points],
                        color=color,
                        linestyle=style,
                        linewidth=1.7,
                        label=(
                            f"{label} · {jpeg_label.replace('_', ' ').upper()} "
                            f"· {'raw' if rate_kind == 'raw' else 'finite'}"
                        ),
                    )

        for key, metric_label, style in (
            (
                "cumulative_finite_update_fraction",
                "finite updates",
                "-",
            ),
            (
                "cumulative_clipped_update_fraction",
                "clipped updates",
                "--",
            ),
        ):
            points = [
                (time, row.get(key))
                for time, row in zip(times, intervals)
                if time is not None and row.get(key) is not None
            ]
            if points:
                axes[1, 0].plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    linestyle=style,
                    linewidth=1.7,
                    label=f"{label} · {metric_label}",
                )

        for key, metric_label, style in (
            ("training_examples_per_second", "attempted images/s", "-"),
            (
                "finite_update_training_examples_per_second",
                "finite-update images/s",
                "--",
            ),
        ):
            points = [
                (time, row.get(key))
                for time, row in zip(times, intervals)
                if time is not None and row.get(key) is not None
            ]
            if points:
                axes[1, 1].plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    linestyle=style,
                    linewidth=1.7,
                    label=f"{label} · {metric_label}",
                )
        batch_axis.step(
            times,
            [row["effective_batch"] for row in intervals],
            where="post",
            linestyle=":",
            alpha=0.65,
            label=f"{label} · effective batch",
        )

    if not plotted:
        for axis in axes.flat:
            axis.text(
                0.5,
                0.5,
                "no paired training log",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
    axes[0, 0].set_title("training objective descent")
    axes[0, 0].set_ylabel("loss (strict eval is plotted separately)")
    axes[0, 1].set_title("JPEG-bytes-worth of images presented")
    axes[0, 1].set_ylabel("MiB per training minute")
    axes[0, 1].set_yscale("log")
    axes[1, 0].set_title("optimizer stability")
    axes[1, 0].set_ylabel("cumulative fraction")
    axes[1, 0].set_ylim(-0.03, 1.03)
    axes[1, 1].set_title("training velocity and batch schedule")
    axes[1, 1].set_ylabel("images per second")
    batch_axis.set_ylabel("effective batch")
    for axis in axes.flat:
        axis.set_xlabel("training wallclock minutes")
        axis.grid(alpha=0.25)
        handles, _ = axis.get_legend_handles_labels()
        if handles:
            axis.legend(fontsize=6)
    batch_handles, _ = batch_axis.get_legend_handles_labels()
    if batch_handles:
        batch_axis.legend(fontsize=6, loc="lower right")
    figure.suptitle(
        "Codec optimizer velocity, stability, and input-bandwidth exchange",
        fontsize=14,
    )
    figure.savefig(destination.with_suffix(".png"), dpi=160)
    figure.savefig(destination.with_suffix(".svg"))
    plt.close(figure)


def write_analysis(output: str | Path, analysis: dict[str, Any]) -> None:
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "pretraining_analysis.json").write_text(
        json.dumps(analysis, indent=1) + "\n"
    )
    trajectories = analysis["trajectories"]
    _plot_recovery(destination / "recovery_trajectory", trajectories)
    _plot_rate_frontier(destination / "final_rate_frontier", trajectories)
    _plot_performance(destination / "performance_trajectory", trajectories)
    _plot_training_wallclock(
        destination / "training_wallclock",
        trajectories,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Measure strict colour/SDF recovery per training second and "
            "transmitted token byte."
        )
    )
    parser.add_argument("--trajectory", action="append", required=True)
    parser.add_argument(
        "--label",
        action="append",
        help="optional label; repeat once per trajectory",
    )
    parser.add_argument(
        "--training-log",
        action="append",
        help=(
            "paired trainer JSONL; repeat once per trajectory to add loss, "
            "stability, and JPEG-equivalent input rates"
        ),
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    analysis = build_analysis(
        args.trajectory,
        labels=args.label,
        training_logs=args.training_log,
    )
    write_analysis(args.out, analysis)
    print(json.dumps(analysis, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
