"""Online coefficient-population estimation. Frozenness is abolished.

WHY FROZEN SIGMA TABLES CANNOT EXIST (2026-08-28, user directive):

1. A configured sigma is a copy of a derivable quantity. The population
   second moment of coefficient scalars is a functional of (source
   configuration x declared analysis); copying its value into configuration
   creates a number that must be updated jointly whenever either referent
   changes — the same joint-update hazard as duplicated code, expressed as
   data. The cure is identical: never copy a derivable; compute it at its
   one source of truth, which is the coefficient stream itself.

2. The stream makes the copy strictly worse than useless. Every analysis in
   this repository is UNITARY (Parseval): for each document, the summed
   squared coefficient scalars equal the summed squared field samples
   exactly, invariant under any unitary re-parameterization — the pyramid,
   the per-axis basis law, and any future basis change. So the single-cell
   population mean square is not a statistical unknown to be estimated
   offline; it is per-document computable with zero estimation error.
   Freezing an estimate of an expectation of an exactly computable quantity
   is incoherent.

3. One sample is already an ensemble. The declared format is a lattice of
   covariant cells: block/window placements related by lattice translations,
   stages related by the unitary butterfly, families related by declared
   schedule maps. Under those declared symmetries the same-stage cells of a
   single document are exchangeable, so one document furnishes n_s
   independent-under-symmetry draws of every per-stage second-moment
   functional — internal replication the EDM setting never had. EDM
   (Karras et al. 2022) needed a corpus-frozen sigma_data because raw pixel
   tensors carry no algebra to exploit; EDM2's magnitude-preserving networks
   are the same admission from the architecture side — replace frozen
   statistics with structure. Our structure is stronger: unitarity gives
   exact per-document totals (a lemma, not a normalization trick), and
   butterfly energy conservation ties per-stage moments together exactly
   (parent smooth energy + detail energy = children energy, per sample), so
   cross-stage statistics satisfy hard constraints the estimator can be
   checked against, not merely assumed.

Therefore: sigma is the state of a mergeable float64 second-moment
accumulator over the live coefficient stream, seeded exactly by the first
document it sees (Parseval), updated forever, replayable (all resampling
uses the stateless splitmix hash). Bootstrap distributions over the
declared-symmetry orbit quantify estimator uncertainty from any number of
samples, including one.
"""

from __future__ import annotations

import torch

from .basis_rows import live_row_energy, live_scalar_mask
from .source_sampling import mix_uint64


class OnlineCoefficientPopulationState:
    """Mergeable second-moment state over live coefficient scalars.

    Mutable per-run stream state (not configuration, not a contract
    constant): float64 live-scalar count and squared sum. Merging is exact
    and order-free; the estimate after any prefix of the stream is the
    exact RMS of every scalar seen so far.
    """

    __slots__ = ("live_scalar_count", "live_scalar_squared_sum")

    def __init__(self) -> None:
        self.live_scalar_count = 0.0
        self.live_scalar_squared_sum = 0.0

    def merge_moments_(
        self,
        live_scalar_count: float,
        live_scalar_squared_sum: float,
    ) -> None:
        self.live_scalar_count += float(live_scalar_count)
        self.live_scalar_squared_sum += float(live_scalar_squared_sum)

    def observe_rows_(
        self,
        values: torch.Tensor,
        live_scalar_counts: torch.Tensor,
    ) -> None:
        live = live_scalar_mask(values, live_scalar_counts)
        squared = values.to(torch.float64).square()
        self.merge_moments_(
            float(live.to(torch.float64).sum()),
            float((squared * live.to(torch.float64)).sum()),
        )

    def population_root_mean_square(self) -> float:
        match self.live_scalar_count > 0.0:
            case True:
                return float(
                    (self.live_scalar_squared_sum / self.live_scalar_count)
                    ** 0.5
                )
            case False:
                raise ValueError(
                    "online coefficient population has observed no scalars; "
                    "bind it with the first document's rows before reading"
                )


class OnlineStagePopulationState:
    """Mergeable per-orbit second-moment state over the coefficient stream.

    The orbits of the declared lattice symmetry group are the refinement
    stages of the one shared schedule: the group acts transitively within a
    stage and never across stages, so EDM's single-sigma argument is licensed
    exactly per stage — the multiscale quotient, not a configured band table.
    Coarse-to-fine places every stage in every document, so the first
    document seeds every orbit. Merging is exact and order-free.
    """

    __slots__ = ("live_scalar_counts", "live_scalar_squared_sums")

    def __init__(self) -> None:
        self.live_scalar_counts: list[float] = []
        self.live_scalar_squared_sums: list[float] = []

    def _extend_(self, stage_count: int) -> None:
        while len(self.live_scalar_counts) < stage_count:
            self.live_scalar_counts.append(0.0)
            self.live_scalar_squared_sums.append(0.0)

    def observe_rows_(
        self,
        values: torch.Tensor,
        live_scalar_counts: torch.Tensor,
        refinement_stages: torch.Tensor,
    ) -> None:
        counts, squared_sums = stage_population_moments(
            values,
            live_scalar_counts,
            refinement_stages,
        )
        self._extend_(counts.shape[0])
        for stage in range(counts.shape[0]):
            self.live_scalar_counts[stage] += float(counts[stage])
            self.live_scalar_squared_sums[stage] += float(squared_sums[stage])

    def stage_root_mean_squares(self) -> tuple[float, ...]:
        match any(count > 0.0 for count in self.live_scalar_counts):
            case True:
                pass
            case False:
                raise ValueError(
                    "online per-stage population has observed no scalars; "
                    "bind it with the first document's rows before reading"
                )
        fallback = (
            sum(self.live_scalar_squared_sums)
            / sum(self.live_scalar_counts)
        ) ** 0.5
        return tuple(
            (squared / count) ** 0.5 if count > 0.0 else fallback
            for count, squared in zip(
                self.live_scalar_counts,
                self.live_scalar_squared_sums,
            )
        )


def stage_population_moments(
    values: torch.Tensor,
    live_scalar_counts: torch.Tensor,
    refinement_stages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-stage (live scalar count, squared sum) in float64.

    The per-stage structure is format structure — pyramid stages are the
    declared analysis's own depth classes — and its moments obey the exact
    butterfly energy-conservation constraints across stages.
    """

    stage_count = int(refinement_stages.max()) + 1 if refinement_stages.numel() else 0
    live = live_scalar_mask(values, live_scalar_counts).to(torch.float64)
    squared = values.to(torch.float64).square() * live
    counts = torch.zeros(
        stage_count,
        dtype=torch.float64,
        device=refinement_stages.device,
    ).index_add(0, refinement_stages, live.sum(1))
    squared_sums = torch.zeros(
        stage_count,
        dtype=torch.float64,
        device=refinement_stages.device,
    ).index_add(0, refinement_stages, squared.sum(1))
    return counts, squared_sums


def bootstrap_stage_root_mean_squares(
    values: torch.Tensor,
    live_scalar_counts: torch.Tensor,
    refinement_stages: torch.Tensor,
    *,
    resample_count: int,
    sampling_seed: int,
) -> torch.Tensor:
    """Replayable bootstrap of per-stage RMS from one coefficient relation.

    Same-stage rows are exchangeable under the declared lattice symmetries,
    so resampling rows with replacement within each stage is the orbit
    bootstrap: it turns one document into a distribution over per-stage RMS
    estimates. Returns (resample_count, stage_count) float64 RMS draws.
    Uniforms come from the stateless splitmix over (seed, resample, row),
    so the distribution is exactly reproducible.
    """

    row_energy = live_row_energy(values, live_scalar_counts).to(torch.float64)
    row_live = (
        live_scalar_mask(values, live_scalar_counts)
        .to(torch.float64)
        .sum(1)
    )
    stage_count = int(refinement_stages.max()) + 1
    row_count = values.shape[0]
    stage_row_positions = [
        torch.nonzero(refinement_stages.eq(stage)).flatten()
        for stage in range(stage_count)
    ]
    draws = torch.empty(resample_count, stage_count, dtype=torch.float64)
    for resample in range(resample_count):
        for stage, positions in enumerate(stage_row_positions):
            n = positions.shape[0]
            mixed = mix_uint64(
                mix_uint64(
                    torch.full(
                        (n,), sampling_seed, dtype=torch.int64
                    )
                    ^ (resample * row_count + torch.arange(n))
                )
                ^ stage
            )
            picks = positions.index_select(
                0,
                torch.remainder(mixed, n).abs(),
            )
            energy = row_energy.index_select(0, picks).sum()
            scalars = row_live.index_select(0, picks).sum()
            draws[resample, stage] = (energy / scalars.clamp_min(1.0)).sqrt()
    return draws


__all__ = [
    "OnlineCoefficientPopulationState",
    "OnlineStagePopulationState",
    "bootstrap_stage_root_mean_squares",
    "stage_population_moments",
]
