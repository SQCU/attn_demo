"""Configured model-side sampling operands for the counted codec."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple


class LinearSchedule(NamedTuple):
    """One scalar obtained by linearly interpolating configured endpoints."""

    initial: float
    final: float
    begin: float
    end: float

    @classmethod
    def from_configuration(
        cls,
        configuration: Mapping[str, object],
    ) -> "LinearSchedule":
        return cls(
            initial=float(configuration["initial"]),
            final=float(configuration["final"]),
            begin=float(configuration["begin_fraction"]),
            end=float(configuration["end_fraction"]),
        )

    def at(self, training_fraction: float) -> float:
        coordinate = min(max(float(training_fraction), self.begin), self.end)
        span = self.end - self.begin
        interpolation = 1.0 if span <= 0.0 else (
            (coordinate - self.begin) / span
        )
        return self.initial + interpolation * (self.final - self.initial)


class SparseTaskDistribution(NamedTuple):
    """The model-side task PDF; source properties remain source-owned."""

    rvq_temperature: LinearSchedule
    rvq_prefix_dropout_mass: LinearSchedule
    minimum_estimator_sampling_probability: float
    maximum_a_estimator_sampling_probability: float
    maximum_b_estimator_sampling_probability: float
    minimum_rvq_prefix_tokens: int

    @classmethod
    def from_configuration(
        cls,
        configuration: Mapping[str, object],
    ) -> "SparseTaskDistribution":
        return cls(
            rvq_temperature=LinearSchedule.from_configuration(
                configuration["rvq_temperature"]
            ),
            rvq_prefix_dropout_mass=LinearSchedule.from_configuration(
                configuration["rvq_prefix_dropout_mass"]
            ),
            minimum_estimator_sampling_probability=min(
                1.0,
                max(
                    0.0,
                    float(
                        configuration[
                            "minimum_estimator_sampling_probability"
                        ]
                    ),
                ),
            ),
            maximum_a_estimator_sampling_probability=min(
                1.0,
                max(
                    0.0,
                    float(
                        configuration.get(
                            "maximum_a_estimator_sampling_probability",
                            1.0,
                        )
                    ),
                ),
            ),
            maximum_b_estimator_sampling_probability=min(
                1.0,
                max(
                    0.0,
                    float(
                        configuration.get(
                            "maximum_b_estimator_sampling_probability",
                            1.0,
                        )
                    ),
                ),
            ),
            minimum_rvq_prefix_tokens=int(
                configuration["minimum_rvq_prefix_tokens"]
            ),
        )

    def values(
        self,
        training_fraction: float,
        *,
        a_quality: float,
        b_quality: float,
    ) -> dict[str, float]:
        """Resolve model operands without taking authority over source PDFs."""

        floor = self.minimum_estimator_sampling_probability

        return {
            "a_probability": min(
                self.maximum_a_estimator_sampling_probability,
                max(floor, min(1.0, max(0.0, float(a_quality)))),
            ),
            "b_probability": min(
                self.maximum_b_estimator_sampling_probability,
                max(floor, min(1.0, max(0.0, float(b_quality)))),
            ),
            "rvq_temperature": max(
                0.0, self.rvq_temperature.at(training_fraction)
            ),
            "rvq_prefix_dropout_probability": min(
                1.0,
                max(
                    0.0,
                    self.rvq_prefix_dropout_mass.at(training_fraction),
                ),
            ),
        }


__all__ = ["LinearSchedule", "SparseTaskDistribution"]
