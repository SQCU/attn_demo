"""Two-dimensional chirplet gauged lifting: pose gauge composed with
per-axis chirp-gauged lifting.

This is the motion/image instance of the gauged lifting family
(`docs/refinement-poset-codec-schema.md`; audio instance in
`src.data.chirp_gauged_lifting`).  The construction is a composition of
two exact, independently invertible gauges:

1. POSE GAUGE (exact lattice permutation).  A frame whose content pose
   is (theta, shear) is canonicalized by G = R(theta) . Shear(s)^-1
   with R(theta) = R(k pi/2) . Paeth(phi): the quarter-turn part is a
   signed permutation, the residual rotation is Paeth's three-shear
   decomposition, and the scene shear merges into the adjacent x-shear
   — four integer-shift passes, each an exact permutation of the
   lattice, hence an isometry: Parseval accounting and
   truncation-by-deletion semantics are preserved exactly.  Hoisted
   from tools/render_spinner_gauged_carrier_probe.py, the measured
   implementation.

2. AXIS CHIRP GAUGE (lifting predict twist, per cell).  Each dyadic
   analysis level performs a y-axis lifting pass then an x-axis lifting
   pass (matching the row-pair-then-column-pair order of the identity
   Haar convention).  Every pass splits its axis into even/odd samples
   and predicts each odd sample from already-available neighbours; the
   prediction error is the detail.  Lifting therefore guarantees exact
   invertibility FOR EVERY GAUGE, matched or not: a wrong gauge lands
   its error in detail coefficients, never in reconstruction failure.

Predictor families (per level, per pass, per cell):

- identity: predicted odd = even.  The level then computes exactly the
  orthonormal Haar butterflies of the base convention — the identity
  program is bit-identical to plain Haar analysis.
- tone (two-tap sinusoid recurrence, the audio instance's predictor):
      x[n + 1] = 2 cos(omega) x[n] - x[n - 1]
  annihilates any pure tone cos(omega n + phi); with even/odd
  interleaving the predict is
      odd[i] = 2 cos(omega_i) even[i] - odd[i - 1].
- cascade (three-tap, DC + tone).  Transition-map construction: the
  annihilator polynomial with one root at S = 1 (DC) and a conjugate
  pair at e^{+-i omega} (tone) is
      (S - 1)(S^2 - 2 cos(omega) S + 1)
        = S^3 - (1 + 2 cos omega) S^2 + (1 + 2 cos omega) S - 1,
  giving the causal predict
      odd[i] = (1 + 2 cos omega_i) even[i]
             - (1 + 2 cos omega_i) odd[i - 1]
             + even[i - 1],
  which annihilates mu + A cos(omega n + phi) exactly — the pilot's
  "cascaded predict steps whose composed annihilator carries one root
  per tracked component" (linear-predictive lineage).  The dyadic
  approximations of a checkerboard carry a large DC term, so the DC
  root is load-bearing; the two-tap tone gauge alone leaks 2 mu per
  cell into details (measured as the registered honest negative).

Sequential (odd-feedback) families invert by recurrences whose
odd-marginal root is |1 + 2 cos omega| — unit-magnitude only at
omega in {pi/2, pi} (the spinner case).  For generic rates the stable
construction is the even-tap INTERPOLATING predict (Deslauriers-Dubuc
lineage): odd samples are predicted from even samples only, so the
inverse is the closed form odd = raw + predict(evens) — unconditionally
stable, exactly invertible for every gauge.  Families "tone_e"
(two even taps, (e[i] + e[i+1]) / (2 cos omega): annihilates the tone,
leaks DC by 1/cos(omega) - 1 — the honest-negative family),
"cascade_e" (three even taps, annihilates DC + tone), and "cascade2_e"
(five even taps, annihilates DC + two tones; per-cell weights by a
batched 5x5 solve) carry the same annihilation targets with edge-
replicated boundary taps (DC exact at borders).  Boundary convention
(FORCED, matching the 1-D module): missing priors are zero; the leading
one or two details of each row/column carry the phase and DC
information.

Gauge operands are per-cell tensors (broadcastable), transported as
header metadata alongside (theta, shear) — never payload.  The oracle
gauge for the spinner schedule is closed-form: the canonical board has
period 64 px on both axes, so the level-k decimated pattern is DC plus
a single pure tone exactly when its period is 4 samples (k = 4,
omega = pi/2) or 2 samples (k = 5, omega = pi); omega_k = 2 pi 2^k /
64, cascade family, identity elsewhere.
"""

import math
from typing import NamedTuple

import torch

# FORCED: orthonormal Haar normalization, matching src.data.haar and the
# spinner probes.
_SCALE = 1.0 / math.sqrt(2.0)


# --------------------------------------------------------------------------
# Pose gauge: exact lattice permutation passes (hoisted from the measured
# implementation in tools/render_spinner_gauged_carrier_probe.py).
# --------------------------------------------------------------------------


def shear_pass_x(frame: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """canonical[y, x] = frame[y, (x + shifts[y]) mod N]."""

    width = frame.shape[1]
    index = (
        torch.arange(width, dtype=torch.int64)[None, :] + shifts[:, None]
    ).remainder(width)
    return torch.gather(frame, 1, index)


def shear_pass_y(frame: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """canonical[y, x] = frame[(y + shifts[x]) mod N, x]."""

    height = frame.shape[0]
    index = (
        torch.arange(height, dtype=torch.int64)[:, None] + shifts[None, :]
    ).remainder(height)
    return torch.gather(frame, 0, index)


def signed_permutation_pass(
    frame: torch.Tensor,
    matrix: tuple[tuple[int, int], tuple[int, int]],
) -> torch.Tensor:
    """Exact signed-permutation (quarter-turn / flip) lattice pass."""

    size = frame.shape[0]
    center = (size - 1) / 2.0
    coords = torch.arange(size, dtype=torch.float64)
    grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
    centered_x = grid_x - center
    centered_y = grid_y - center
    source_x = matrix[0][0] * centered_x + matrix[0][1] * centered_y + center
    source_y = matrix[1][0] * centered_x + matrix[1][1] * centered_y + center
    index = (
        source_y.round().to(torch.int64).remainder(size) * size
        + source_x.round().to(torch.int64).remainder(size)
    )
    return frame.reshape(-1)[index.reshape(-1)].reshape(size, size)


def gauge_passes(
    theta: float,
    shear: float,
    size: int,
) -> list[tuple[str, object]]:
    """Decompose the canonicalizing pose map into exact lattice passes."""

    quarter = math.pi / 2.0
    k = round(theta / quarter) % 4
    phi = theta - round(theta / quarter) * quarter
    tangent = math.tan(phi / 2.0)
    center = (size - 1) / 2.0
    offsets = torch.arange(size, dtype=torch.float64) - center
    cos_k = int(round(math.cos(k * quarter)))
    sin_k = int(round(math.sin(k * quarter)))
    rotation_matrix = ((cos_k, -sin_k), (sin_k, cos_k))
    return [
        ("perm", rotation_matrix),
        ("x", (-tangent * offsets).round().to(torch.int64)),
        ("y", (math.sin(phi) * offsets).round().to(torch.int64)),
        ("x", ((shear - tangent) * offsets).round().to(torch.int64)),
    ]


def apply_passes(frame: torch.Tensor, passes) -> torch.Tensor:
    current = frame
    for kind, operand in passes:
        if kind == "perm":
            current = signed_permutation_pass(current, operand)
        elif kind == "x":
            current = shear_pass_x(current, operand)
        else:
            current = shear_pass_y(current, operand)
    return current


def invert_passes(frame: torch.Tensor, passes) -> torch.Tensor:
    current = frame
    for kind, operand in reversed(passes):
        if kind == "perm":
            matrix = operand
            inverse = (
                (matrix[0][0], matrix[1][0]),
                (matrix[0][1], matrix[1][1]),
            )
            current = signed_permutation_pass(current, inverse)
        elif kind == "x":
            current = shear_pass_x(current, -operand)
        else:
            current = shear_pass_y(current, -operand)
    return current


# --------------------------------------------------------------------------
# Axis chirp gauge: per-cell gauged lifting passes.
# --------------------------------------------------------------------------


class PassGauge(NamedTuple):
    """One lifting pass's gauge: family and per-cell rate operands.

    ``family`` is ``"identity"``, ``"tone"`` (two-tap), ``"cascade"``
    (three-tap DC + tone), or ``"cascade2"`` (five-tap DC + two tones,
    annihilator (S-1)(S^2-2cos(w1)S+1)(S^2-2cos(w2)S+1): with
    A = 2 cos(w1), B = 2 cos(w2), the causal predict is
        odd[i] = (A+B+1) even[i] - (2+AB+A+B) odd[i-1]
               + (2+AB+A+B) even[i-1] - (A+B+1) odd[i-2] + even[i-2],
    one root per tracked component, two-cell settle).  ``omega`` (and
    ``omega2`` for cascade2) are per-cell tensors broadcastable to the
    pass's even grid; ignored for the identity family.
    """

    family: str
    omega: torch.Tensor | None
    omega2: torch.Tensor | None = None
    multipliers: tuple[int, ...] | None = None


IDENTITY_PASS = PassGauge("identity", None)


class LevelGauge(NamedTuple):
    """Gauges of one dyadic level: the y pass and both x passes."""

    y: PassGauge
    x_low: PassGauge
    x_high: PassGauge


IDENTITY_LEVEL = LevelGauge(IDENTITY_PASS, IDENTITY_PASS, IDENTITY_PASS)


class GaugeProgram2D(NamedTuple):
    """Transmitted gauge program: pose scalars + per-level pass gauges.

    Header metadata by type: two pose scalars per frame plus the level
    rate operands.  Never part of any coefficient payload.
    """

    theta: float
    shear: float
    levels: tuple[LevelGauge, ...]


def identity_program(levels: int, theta: float = 0.0, shear: float = 0.0):
    return GaugeProgram2D(theta, shear, (IDENTITY_LEVEL,) * levels)


def _predict(
    even: torch.Tensor,
    odd: torch.Tensor,
    gauge: PassGauge,
    axis: int,
) -> torch.Tensor:
    """Evaluate the gauged predictor for every odd sample along ``axis``."""

    if gauge.family == "identity":
        return even
    prior_odd = torch.zeros_like(odd)
    prior_even = torch.zeros_like(even)
    if axis == 0:
        prior_odd[1:, :] = odd[:-1, :]
        prior_even[1:, :] = even[:-1, :]
    else:
        prior_odd[:, 1:] = odd[:, :-1]
        prior_even[:, 1:] = even[:, :-1]
    if gauge.family == "tone":
        return 2.0 * torch.cos(gauge.omega) * even - prior_odd
    if gauge.family == "cascade":
        gain = 1.0 + 2.0 * torch.cos(gauge.omega)
        return gain * even - gain * prior_odd + prior_even
    if gauge.family == "cascade2":
        prior2_odd = torch.zeros_like(odd)
        prior2_even = torch.zeros_like(even)
        if axis == 0:
            prior2_odd[2:, :] = odd[:-2, :]
            prior2_even[2:, :] = even[:-2, :]
        else:
            prior2_odd[:, 2:] = odd[:, :-2]
            prior2_even[:, 2:] = even[:, :-2]
        a = 2.0 * torch.cos(gauge.omega)
        b = 2.0 * torch.cos(gauge.omega2)
        c4 = a + b + 1.0
        c3 = 2.0 + a * b + a + b
        return (
            c4 * even
            - c3 * prior_odd
            + c3 * prior_even
            - c4 * prior2_odd
            + prior2_even
        )
    raise ValueError(f"unknown gauge family {gauge.family!r}")


def _lift_pass(
    field: torch.Tensor,
    gauge: PassGauge,
    axis: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One gauged lifting pass; returns (carried, detail).

    The identity family computes the exact orthonormal Haar butterflies
    (bit-identical to the base convention); gauged families use the
    lifting form (predict, halved update) whose identity reduction is
    algebraically the same butterflies.
    """

    if axis == 0:
        even = field[0::2, :]
        odd = field[1::2, :]
    else:
        even = field[:, 0::2]
        odd = field[:, 1::2]
    if gauge.family == "identity":
        return (even + odd) * _SCALE, (even - odd) * _SCALE
    if gauge.family.endswith("_e"):
        predicted = _predict_even_taps(even, gauge, axis)
        raw = odd - predicted
        carried = (even + 0.5 * raw) / _SCALE
        return carried, -raw * _SCALE
    predicted = _predict(even, odd, gauge, axis)
    raw = odd - predicted
    carried = (even + 0.5 * raw) / _SCALE
    return carried, -raw * _SCALE


def _unlift_pass(
    carried: torch.Tensor,
    detail: torch.Tensor,
    gauge: PassGauge,
    axis: int,
) -> torch.Tensor:
    """Invert one gauged lifting pass exactly.

    Identity inverts in closed form.  Gauged families invert by the
    sequential odd-sample recurrence along ``axis``; homogeneous roots
    sit on the unit circle, so rounding error is not amplified.
    """

    if gauge.family == "identity":
        even = (carried + detail) * _SCALE
        odd = (carried - detail) * _SCALE
    elif gauge.family.endswith("_e"):
        raw = -detail / _SCALE
        even = carried * _SCALE - 0.5 * raw
        odd = raw + _predict_even_taps(even, gauge, axis)
    else:
        raw = -detail / _SCALE
        even = carried * _SCALE - 0.5 * raw
        moved_even = even if axis == 0 else even.transpose(0, 1)
        moved_raw = raw if axis == 0 else raw.transpose(0, 1)
        moved_omega = (
            gauge.omega if axis == 0 else gauge.omega.transpose(0, 1)
        )
        moved_omega2 = None
        if gauge.omega2 is not None:
            moved_omega2 = (
                gauge.omega2
                if axis == 0
                else gauge.omega2.transpose(0, 1)
            )
        steps = moved_even.shape[0]
        odd_rows = []
        prior_odd = torch.zeros_like(moved_even[0])
        prior_even = torch.zeros_like(moved_even[0])
        prior2_odd = torch.zeros_like(moved_even[0])
        prior2_even = torch.zeros_like(moved_even[0])
        for index in range(steps):
            if gauge.family == "tone":
                predicted = (
                    2.0 * torch.cos(moved_omega[index]) * moved_even[index]
                    - prior_odd
                )
            elif gauge.family == "cascade":
                gain = 1.0 + 2.0 * torch.cos(moved_omega[index])
                predicted = (
                    gain * moved_even[index]
                    - gain * prior_odd
                    + prior_even
                )
            else:
                a = 2.0 * torch.cos(moved_omega[index])
                b = 2.0 * torch.cos(moved_omega2[index])
                c4 = a + b + 1.0
                c3 = 2.0 + a * b + a + b
                predicted = (
                    c4 * moved_even[index]
                    - c3 * prior_odd
                    + c3 * prior_even
                    - c4 * prior2_odd
                    + prior2_even
                )
            value = moved_raw[index] + predicted
            odd_rows.append(value)
            prior2_odd = prior_odd
            prior2_even = prior_even
            prior_odd = value
            prior_even = moved_even[index]
        odd = torch.stack(odd_rows, dim=0)
        if axis == 1:
            odd = odd.transpose(0, 1)
    if axis == 0:
        merged = torch.empty(
            even.shape[0] * 2, even.shape[1], dtype=even.dtype
        )
        merged[0::2, :] = even
        merged[1::2, :] = odd
    else:
        merged = torch.empty(
            even.shape[0], even.shape[1] * 2, dtype=even.dtype
        )
        merged[:, 0::2] = even
        merged[:, 1::2] = odd
    return merged


def analyze_gauged(
    frame: torch.Tensor,
    levels: int,
    program: GaugeProgram2D,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, ...]]]:
    """Gauged analysis in the standard (approximation, details) format.

    ``details[k] = (lh, hl, hh)`` with the base convention's naming and
    orientation: the y pass produces low/high row branches, the x pass
    on the low branch yields (ll, lh), on the high branch (hl, hh).
    The identity program equals plain Haar analysis exactly.
    """

    details: list[tuple[torch.Tensor, ...]] = []
    current = frame
    for level in range(levels):
        gauge = program.levels[level]
        low, high = _lift_pass(current, gauge.y, axis=0)
        ll, lh = _lift_pass(low, gauge.x_low, axis=1)
        hl, hh = _lift_pass(high, gauge.x_high, axis=1)
        details.append((lh, hl, hh))
        current = ll
    return current, details


def synthesize_gauged(
    approximation: torch.Tensor,
    details,
    program: GaugeProgram2D,
) -> torch.Tensor:
    """Exact inverse of :func:`analyze_gauged` under the same program."""

    current = approximation
    for level in reversed(range(len(details))):
        gauge = program.levels[level]
        lh, hl, hh = details[level]
        low = _unlift_pass(current, lh, gauge.x_low, axis=1)
        high = _unlift_pass(hl, hh, gauge.x_high, axis=1)
        current = _unlift_pass(low, high, gauge.y, axis=0)
    return current


# --------------------------------------------------------------------------
# Oracle gauge for the spinner schedule (closed form) and controls.
# --------------------------------------------------------------------------


def _constant_pass(
    family: str,
    omega: float,
    even_shape: tuple[int, int],
) -> PassGauge:
    return PassGauge(
        family,
        torch.full(even_shape, omega, dtype=torch.float64),
    )


def spinner_program(
    size: int,
    levels: int,
    theta: float,
    shear: float,
    *,
    period_px: float = 64.0,
    family: str = "cascade",
    rate_factor: float = 1.0,
    active_levels: tuple[int, ...] | None = None,
) -> GaugeProgram2D:
    """Closed-form gauge program for the canonicalized spinner board.

    The canonical board has period ``period_px`` on both axes, so the
    level-``k`` decimated pattern is DC plus one pure tone exactly when
    its period is 4 samples (omega = pi/2) or 2 samples (omega = pi):
    ``active_levels`` defaults to those two.  ``rate_factor`` scales the
    oracle rates (wrong-gauge control); ``family`` selects the predictor
    (``"tone"`` reproduces the DC-leak honest negative).
    """

    if active_levels is None:
        chosen = tuple(
            k
            for k in range(levels)
            if period_px / (1 << k) in (4.0, 2.0)
        )
    else:
        chosen = active_levels
    level_gauges: list[LevelGauge] = []
    for k in range(levels):
        grid = size >> k
        if k not in chosen or grid < 2:
            level_gauges.append(IDENTITY_LEVEL)
            continue
        omega = rate_factor * 2.0 * math.pi * (1 << k) / period_px
        half = grid // 2
        level_gauges.append(
            LevelGauge(
                y=_constant_pass(family, omega, (half, grid)),
                x_low=_constant_pass(family, omega, (half, half)),
                x_high=_constant_pass(family, omega, (half, half)),
            )
        )
    return GaugeProgram2D(theta, shear, tuple(level_gauges))


def grating_program(
    size: int,
    levels: int,
    theta: float,
    shear: float,
    wavelength_px: float,
    *,
    wavelength2_px: float | None = None,
    rate_factor: float = 1.0,
) -> GaugeProgram2D:
    """Closed-form gauge program for an axis-aligned canonical grating.

    x passes carry the tone cascade (or cascade2 for two superposed
    gratings along the same axis) at every level with the doubling
    transport law omega_k = 2 pi 2^k / wavelength; y passes are
    identity (the canonical y direction is DC plus resampling jitter,
    which the DC root of the identity predict already handles).
    """

    level_gauges: list[LevelGauge] = []
    for k in range(levels):
        grid = size >> k
        half = grid // 2
        if half < 2:
            level_gauges.append(IDENTITY_LEVEL)
            continue
        omega = (
            rate_factor * 2.0 * math.pi * (1 << k) / wavelength_px
        )
        if wavelength2_px is None:
            def _pass(shape):
                return PassGauge(
                    "cascade_e",
                    torch.full(shape, omega, dtype=torch.float64),
                )
        else:
            omega2 = (
                rate_factor
                * 2.0
                * math.pi
                * (1 << k)
                / wavelength2_px
            )
            def _pass(shape):
                return PassGauge(
                    "cascade2_e",
                    torch.full(shape, omega, dtype=torch.float64),
                    torch.full(shape, omega2, dtype=torch.float64),
                )
        level_gauges.append(
            LevelGauge(
                y=IDENTITY_PASS,
                x_low=_pass((half, half)),
                x_high=_pass((half, half)),
            )
        )
    return GaugeProgram2D(theta, shear, tuple(level_gauges))


def _shift_even(even: torch.Tensor, offset: int, axis: int) -> torch.Tensor:
    """Edge-replicated shift of the even grid along the lifting axis."""

    if offset == 0:
        return even
    moved = even if axis == 0 else even.transpose(0, 1)
    length = moved.shape[0]
    index = torch.clamp(
        torch.arange(length, dtype=torch.int64) + offset, 0, length - 1
    )
    result = moved[index]
    return result if axis == 0 else result.transpose(0, 1)


def _predict_even_taps(
    even: torch.Tensor,
    gauge: PassGauge,
    axis: int,
) -> torch.Tensor:
    """Interpolating predicts from even samples only (stable inverse)."""

    if gauge.family == "tone_e":
        return (even + _shift_even(even, 1, axis)) / (
            2.0 * torch.cos(gauge.omega)
        )
    if gauge.family == "cascade_e":
        omega = gauge.omega
        b_plus_c = 1.0 / (4.0 * torch.cos(omega / 2.0) ** 2)
        b_minus_c = 1.0 / (2.0 * torch.cos(omega))
        b = 0.5 * (b_plus_c + b_minus_c)
        c = 0.5 * (b_plus_c - b_minus_c)
        a = 1.0 - b_plus_c
        return (
            a * even
            + b * _shift_even(even, 1, axis)
            + c * _shift_even(even, -1, axis)
        )
    if gauge.family == "cascade2_e":
        offsets = (-2, -1, 0, 1, 2)
        omega1 = gauge.omega.reshape(-1)
        omega2 = gauge.omega2.reshape(-1)
        cells = omega1.shape[0]
        system = torch.empty(cells, 5, 5, dtype=torch.float64)
        target = torch.empty(cells, 5, dtype=torch.float64)
        for column, j in enumerate(offsets):
            system[:, 0, column] = 1.0
            system[:, 1, column] = torch.cos(2.0 * j * omega1)
            system[:, 2, column] = torch.sin(2.0 * j * omega1)
            system[:, 3, column] = torch.cos(2.0 * j * omega2)
            system[:, 4, column] = torch.sin(2.0 * j * omega2)
        target[:, 0] = 1.0
        target[:, 1] = torch.cos(omega1)
        target[:, 2] = torch.sin(omega1)
        target[:, 3] = torch.cos(omega2)
        target[:, 4] = torch.sin(omega2)
        weights = torch.linalg.solve(system, target.unsqueeze(-1))
        weights = weights.squeeze(-1).reshape(*gauge.omega.shape, 5)
        prediction = torch.zeros_like(even)
        for column, j in enumerate(offsets):
            prediction = prediction + weights[..., column] * _shift_even(
                even, j, axis
            )
        return prediction
    if gauge.family == "harmonics_e":
        # Composed annihilator for {DC} U {m omega : m in multipliers}:
        # in root form prod_m (S^2 - 2 cos(m omega) S + 1) . (S - 1);
        # realized here as the even-tap interpolating predict with
        # 1 + 2 len(multipliers) symmetric taps w_j, j in [-M, M],
        # solving  sum_j w_j = 1  (DC exact)  and, per tracked
        # component,  sum_j w_j e^{i 2 j m omega} = e^{i m omega}
        # (tone m omega predicted exactly at arbitrary phase).  The
        # inverse is closed form (odd = raw + predict(evens)) —
        # unconditionally stable for every gauge.
        multipliers = gauge.multipliers
        span = len(multipliers)
        taps = 1 + 2 * span
        offsets = tuple(range(-span, span + 1))
        omega_flat = gauge.omega.reshape(-1)
        cells = omega_flat.shape[0]
        system = torch.empty(cells, taps, taps, dtype=torch.float64)
        target = torch.empty(cells, taps, dtype=torch.float64)
        system[:, 0, :] = 1.0
        target[:, 0] = 1.0
        for row, m in enumerate(multipliers):
            m_omega = m * omega_flat
            for column, j in enumerate(offsets):
                system[:, 1 + 2 * row, column] = torch.cos(
                    2.0 * j * m_omega
                )
                system[:, 2 + 2 * row, column] = torch.sin(
                    2.0 * j * m_omega
                )
            target[:, 1 + 2 * row] = torch.cos(m_omega)
            target[:, 2 + 2 * row] = torch.sin(m_omega)
        weights = torch.linalg.solve(system, target.unsqueeze(-1))
        weights = weights.squeeze(-1).reshape(*gauge.omega.shape, taps)
        prediction = torch.zeros_like(even)
        for column, j in enumerate(offsets):
            prediction = prediction + weights[..., column] * _shift_even(
                even, j, axis
            )
        return prediction
    raise ValueError(f"unknown even-tap family {gauge.family!r}")


def _harmonic_weights(
    omega: float,
    multipliers: tuple[int, ...],
) -> torch.Tensor:
    """Solve one cell's even-tap weights for {DC} U {m omega} roots."""

    span = len(multipliers)
    taps = 1 + 2 * span
    offsets = tuple(range(-span, span + 1))
    system = torch.empty(taps, taps, dtype=torch.float64)
    target = torch.empty(taps, dtype=torch.float64)
    system[0, :] = 1.0
    target[0] = 1.0
    for row, m in enumerate(multipliers):
        m_omega = m * omega
        for column, j in enumerate(offsets):
            system[1 + 2 * row, column] = math.cos(2.0 * j * m_omega)
            system[2 + 2 * row, column] = math.sin(2.0 * j * m_omega)
        target[1 + 2 * row] = math.cos(m_omega)
        target[2 + 2 * row] = math.sin(m_omega)
    return torch.linalg.solve(system, target)


def checkerboard_program(
    size: int,
    levels: int,
    theta: float,
    shear: float,
    period_px: float,
    *,
    harmonics: tuple[int, ...] = (1, 3, 5),
) -> GaugeProgram2D:
    """Harmonic-cascade program for a canonical square-wave checkerboard.

    The board oscillates on BOTH axes, so the y pass and both x passes
    carry the harmonic even-tap family at the transported rate
    omega_k = 2 pi 2^k / period_px with roots {DC} U {m omega_k}.
    """

    level_gauges: list[LevelGauge] = []
    for k in range(levels):
        grid = size >> k
        half = grid // 2
        omega = 2.0 * math.pi * (1 << k) / period_px
        # Conditioning guard, stated at the true quantity: the predict
        # is a noise amplifier of gain ~ max|w| on content outside its
        # annihilated span (a sampled square wave's Haar details are
        # EDGE COMBS, so out-of-span residue always exists), and the
        # carried chain compounds that gain across levels.  Aliasing is
        # physical (decimation merges harmonic nodes).  Root selection:
        # first drop harmonics whose node comes within 0.35 rad of an
        # accepted node, then take the largest prefix of the survivors
        # whose solved tap weights satisfy max|w| <= 2.5; if none
        # qualifies the level stays identity.
        accepted: list[int] = []
        nodes = [0.0]
        for m in harmonics:
            angle = math.remainder(2.0 * m * omega, 2.0 * math.pi)
            candidates = (abs(angle), -abs(angle))
            separation = min(
                min(
                    abs(math.remainder(c - node, 2.0 * math.pi))
                    for node in nodes
                )
                for c in candidates
            )
            if separation >= 0.35:
                accepted.append(m)
                nodes.extend(candidates)
        chosen: tuple[int, ...] = ()
        for cut in range(len(accepted), 0, -1):
            subset = tuple(accepted[:cut])
            weights = _harmonic_weights(omega, subset)
            if float(weights.abs().max()) <= 2.5:
                chosen = subset
                break
        span = len(chosen)
        if span == 0 or half < 2 * span + 1:
            level_gauges.append(IDENTITY_LEVEL)
            continue

        def _pass(shape):
            return PassGauge(
                "harmonics_e",
                torch.full(shape, omega, dtype=torch.float64),
                None,
                chosen,
            )

        level_gauges.append(
            LevelGauge(
                y=_pass((half, grid)),
                x_low=_pass((half, half)),
                x_high=_pass((half, half)),
            )
        )
    return GaugeProgram2D(theta, shear, tuple(level_gauges))
