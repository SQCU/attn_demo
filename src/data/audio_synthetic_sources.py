"""Procedural audio families with oracle gauge tracks.

These are the synthetic controls required by
`docs/refinement-poset-codec-schema.md` for the audio instance: each family
publishes its samples together with the true finest-scale angular-frequency
track, so the oracle-gauge row of the residual-energy decomposition is
computable exactly.  Families whose content the tone predictor cannot
annihilate (mixtures, clicks, noise) are deliberate: their energy must
appear as innovation detail rather than being hidden.

All families are deterministic functions of the supplied generator.
"""

import math
from typing import NamedTuple

import torch


class SyntheticAudioDocument(NamedTuple):
    """One procedural document: samples plus its oracle gauge track."""

    family: str
    samples: torch.Tensor
    oracle_omega: torch.Tensor


def _uniform(
    generator: torch.Generator,
    low: float,
    high: float,
) -> float:
    draw = torch.rand((), generator=generator, dtype=torch.float64)
    return low + (high - low) * float(draw.item())


def synthesize_family(
    family: str,
    sample_count: int,
    generator: torch.Generator,
) -> SyntheticAudioDocument:
    """Produce one document of the named family.

    Angular frequencies are drawn log-uniform inside (2*pi/sample_count,
    0.9*pi) so every tone is resolvable and below Nyquist (FORCED: sampling
    bounds, not tuned constants).
    """

    positions = torch.arange(sample_count, dtype=torch.float64)
    omega_low = 2.0 * math.pi / sample_count
    omega_high = 0.9 * math.pi
    if family == "silence":
        samples = torch.zeros(sample_count, dtype=torch.float64)
        omega = torch.zeros(sample_count, dtype=torch.float64)
    elif family == "tone":
        omega_value = math.exp(
            _uniform(generator, math.log(omega_low), math.log(omega_high))
        )
        phase = _uniform(generator, 0.0, 2.0 * math.pi)
        amplitude = _uniform(generator, 0.25, 1.0)
        samples = amplitude * torch.cos(omega_value * positions + phase)
        omega = torch.full((sample_count,), omega_value, dtype=torch.float64)
    elif family == "chirp":
        omega_start = math.exp(
            _uniform(generator, math.log(omega_low), math.log(omega_high / 4))
        )
        omega_end = math.exp(
            _uniform(
                generator,
                math.log(omega_start),
                math.log(omega_high),
            )
        )
        omega = torch.linspace(
            omega_start,
            omega_end,
            sample_count,
            dtype=torch.float64,
        )
        phase = torch.cumsum(omega, dim=0) - omega[0]
        start_phase = _uniform(generator, 0.0, 2.0 * math.pi)
        samples = torch.cos(phase + start_phase)
    elif family == "two_tone":
        first = synthesize_family("tone", sample_count, generator)
        second = synthesize_family("tone", sample_count, generator)
        samples = first.samples + second.samples
        # Oracle gauge tracks the first tone only: the second is innovation.
        omega = first.oracle_omega
    elif family == "clicks":
        samples = torch.zeros(sample_count, dtype=torch.float64)
        click_count = 4  # SEARCHED: control density dimension, default 4.
        for _ in range(click_count):
            index = int(
                torch.randint(
                    0,
                    sample_count,
                    (),
                    generator=generator,
                ).item()
            )
            samples[index] = _uniform(generator, -1.0, 1.0)
        omega = torch.zeros(sample_count, dtype=torch.float64)
    elif family == "noise":
        samples = torch.randn(
            sample_count,
            generator=generator,
            dtype=torch.float64,
        )
        omega = torch.zeros(sample_count, dtype=torch.float64)
    else:
        raise ValueError(f"unknown synthetic audio family: {family}")
    return SyntheticAudioDocument(
        family=family,
        samples=samples,
        oracle_omega=omega,
    )


FAMILY_NAMES = (
    "silence",
    "tone",
    "chirp",
    "two_tone",
    "clicks",
    "noise",
)
