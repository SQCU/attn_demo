"""Columnar statistical relations and explicit terminal reductions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from src.data.geometry_relation import GeometryMeasurementRelation


def stack_rate_columns(
    rows: Sequence[Mapping[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Stack document-valued metric rows into ``[rate, document]`` columns."""

    return {
        name: np.stack(
            tuple(np.asarray(row[name], dtype=np.float64) for row in rows),
            axis=0,
        )
        for name in rows[0]
    }


def mean_columns(columns: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Return finite means as a compatibility view over retained columns."""

    output = {}
    for name, column in columns.items():
        values = np.asarray(column, dtype=np.float64)
        finite = values[np.isfinite(values)]
        output[name] = float(finite.mean()) if finite.size else float("nan")
    return output


def _distribution(values: np.ndarray) -> dict[str, object]:
    flattened = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = flattened[np.isfinite(flattened)]
    if not finite.size:
        return {
            "count": 0,
            "undefined_count": int(flattened.size),
            "values": [],
        }
    median = float(np.median(finite))
    quantiles = np.quantile(finite, (0.05, 0.25, 0.75, 0.95))
    return {
        "count": int(finite.size),
        "undefined_count": int(flattened.size - finite.size),
        "mean": float(finite.mean()),
        "median": median,
        "standard_deviation": float(finite.std()),
        "median_absolute_deviation": float(
            np.median(np.abs(finite - median))
        ),
        "minimum": float(finite.min()),
        "q05": float(quantiles[0]),
        "q25": float(quantiles[1]),
        "q75": float(quantiles[2]),
        "q95": float(quantiles[3]),
        "maximum": float(finite.max()),
        "values": finite.tolist(),
    }


def distribution_rows(
    columns: Mapping[str, np.ndarray],
) -> list[dict[str, dict[str, object]]]:
    """Summarize only the document axis of ``[rate, document]`` columns."""

    rates = next(iter(columns.values())).shape[0]
    return [
        {
            name: _distribution(np.asarray(column)[rate])
            for name, column in sorted(columns.items())
        }
        for rate in range(rates)
    ]


def serializable_relation(
    *,
    sample_keys: Sequence[int],
    rates: Sequence[int],
    columns: Mapping[str, np.ndarray],
    rounding_digits: int,
) -> dict[str, object]:
    """Serialize retained columns without reducing their document axis."""

    rounded = {
        name: np.round(np.asarray(column, dtype=np.float64), rounding_digits).tolist()
        for name, column in sorted(columns.items())
    }
    return {
        "axes": {
            "sample_keys": [int(value) for value in sample_keys],
            "rates": [int(value) for value in rates],
        },
        "columns": rounded,
        "distributions_by_rate": distribution_rows(columns),
    }


def serializable_control_relation(
    *,
    sample_keys: Sequence[int],
    controls: Mapping[str, Mapping[str, np.ndarray]],
    rounding_digits: int,
) -> dict[str, object]:
    """Serialize document columns selected by a named experimental control."""

    return {
        "axes": {
            "sample_keys": [int(value) for value in sample_keys],
            "controls": list(controls),
        },
        "columns_by_control": {
            control: {
                name: np.round(
                    np.asarray(column, dtype=np.float64),
                    rounding_digits,
                ).tolist()
                for name, column in sorted(columns.items())
            }
            for control, columns in controls.items()
        },
        "distributions_by_control": {
            control: {
                name: _distribution(column)
                for name, column in sorted(columns.items())
            }
            for control, columns in controls.items()
        },
    }


def serializable_geometry_relation(
    relation: GeometryMeasurementRelation,
    *,
    sample_keys: Sequence[int],
    rate_values: Sequence[int],
    control_names: Sequence[str],
    rounding_digits: int,
) -> dict[str, object]:
    """Serialize raw geometry rows without reducing any coordinate axis."""

    return {
        "axes": {
            "sample_keys": [int(value) for value in sample_keys],
            "rates": [int(value) for value in rate_values],
            "controls": ["reconstruction", *control_names],
            "descriptors": list(relation.descriptor_names),
        },
        "coordinates": {
            "rate_index": relation.rate_indices.tolist(),
            "control_index": relation.control_indices.tolist(),
            "document_index": relation.document_indices.tolist(),
            "descriptor_index": relation.descriptor_indices.tolist(),
            "level_index": relation.level_indices.tolist(),
        },
        "columns": {
            "threshold": np.round(
                relation.thresholds,
                rounding_digits,
            ).tolist(),
            "target_support": np.round(
                relation.target_support,
                rounding_digits,
            ).tolist(),
            "reconstruction_support": np.round(
                relation.reconstruction_support,
                rounding_digits,
            ).tolist(),
            **{
                name: np.round(values, rounding_digits).tolist()
                for name, values in sorted(relation.metric_columns.items())
            },
        },
    }


def expand_document_subset(
    columns: Mapping[str, np.ndarray],
    *,
    document_count: int,
) -> dict[str, np.ndarray]:
    """Place a measured leading document subset in full relation columns."""

    return {
        name: np.pad(
            np.asarray(column, dtype=np.float64),
            ((0, 0), (0, document_count - column.shape[1])),
            constant_values=np.nan,
        )
        for name, column in columns.items()
    }


__all__ = [
    "distribution_rows",
    "expand_document_subset",
    "mean_columns",
    "serializable_control_relation",
    "serializable_geometry_relation",
    "serializable_relation",
    "stack_rate_columns",
]
