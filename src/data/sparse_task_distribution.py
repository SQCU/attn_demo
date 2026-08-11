"""Configured linear PDFs over sparse-codec task and data properties."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LinearSchedule:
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


@dataclass(frozen=True, slots=True)
class SparseTaskDataDistribution:
    """Independent sample-property PDFs; never a physical-batch recipe."""

    a_sampling_mass: LinearSchedule
    b_sampling_mass: LinearSchedule
    epsilon_anchor_mass: LinearSchedule
    rvq_temperature: LinearSchedule
    rvq_prefix_dropout_mass: LinearSchedule
    depth_step_probability: LinearSchedule
    source_member_masses: tuple[LinearSchedule, ...]
    minimum_rvq_prefix_tokens: int

    @classmethod
    def from_configuration(
        cls,
        configuration: Mapping[str, object],
    ) -> "SparseTaskDataDistribution":
        return cls(
            a_sampling_mass=LinearSchedule.from_configuration(
                configuration["a_sampling_mass"]
            ),
            b_sampling_mass=LinearSchedule.from_configuration(
                configuration["b_sampling_mass"]
            ),
            epsilon_anchor_mass=LinearSchedule.from_configuration(
                configuration["epsilon_anchor_mass"]
            ),
            rvq_temperature=LinearSchedule.from_configuration(
                configuration["rvq_temperature"]
            ),
            rvq_prefix_dropout_mass=LinearSchedule.from_configuration(
                configuration["rvq_prefix_dropout_mass"]
            ),
            depth_step_probability=LinearSchedule.from_configuration(
                configuration["depth_step_probability"]
            ),
            source_member_masses=tuple(
                LinearSchedule.from_configuration(value)
                for value in configuration["source_member_masses"]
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
        """Resolve the PDF parameters at one scheduler coordinate."""

        return {
            "a_probability": min(
                1.0,
                max(0.0, self.a_sampling_mass.at(training_fraction))
                * min(1.0, max(0.0, float(a_quality))),
            ),
            "b_probability": min(
                1.0,
                max(0.0, self.b_sampling_mass.at(training_fraction))
                * min(1.0, max(0.0, float(b_quality))),
            ),
            "rvq_temperature": max(
                0.0, self.rvq_temperature.at(training_fraction)
            ),
            "epsilon_anchor_probability": min(
                1.0,
                max(0.0, self.epsilon_anchor_mass.at(training_fraction)),
            ),
            "rvq_prefix_dropout_probability": min(
                1.0,
                max(
                    0.0,
                    self.rvq_prefix_dropout_mass.at(training_fraction),
                ),
            ),
            "depth_step_probability": min(
                1.0 - 2.0**-24,
                max(
                    0.0,
                    self.depth_step_probability.at(training_fraction),
                ),
            ),
        }

    def source_weights(self, training_fraction: float) -> tuple[float, ...]:
        """Resolve source-member masses in configured mixture order."""

        weights = tuple(
            max(0.0, schedule.at(training_fraction))
            for schedule in self.source_member_masses
        )
        if sum(weights) <= 0.0:
            raise ValueError("scheduled source-member mass must be positive")
        return weights


__all__ = ["LinearSchedule", "SparseTaskDataDistribution"]
