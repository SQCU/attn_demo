"""Evidence probe: the online coefficient-population estimator.

Numerics for the frozenness-abolition lemmas (see the module docstring of
``src/data/coefficient_population_online.py``):

1. Exactness/mergeability — the online RMS after any batch prefix equals the
   pooled RMS of all live scalars seen, independent of batch order.
2. Bind law — multi-band declared boundary coordinates bind against the
   trivial one-row online relation with no coordinate join; sigma is the
   running population RMS; the legacy configured law still reads verbatim.
3. Parseval — for the declared unitary analysis, one document's summed
   squared coefficients equal its summed squared field samples exactly, so
   the first bind is already an exact population statement.
4. Orbit bootstrap — same-stage cells of ONE document, resampled under the
   declared lattice exchangeability, yield a per-stage RMS distribution
   whose interval covers the many-document population value.

Probe script, not a test (test creation embargo per CLAUDE.md); it prints
evidence and exits nonzero only on execution failure.
"""

import torch

from src.data.coefficient_population_online import (
    OnlineCoefficientPopulationState,
    bootstrap_stage_root_mean_squares,
    stage_population_moments,
)
from src.data.coefficient_population_preconditioning import (
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
    bind_configured_coefficient_preconditioning,
    coefficient_population_preconditioning_from_mapping,
)
from src.data import finite_product_chirplet as fpc


def _synthetic_rows(generator, row_count, width):
    values = torch.randn(row_count, width, generator=generator)
    live_counts = torch.randint(
        1, width + 1, (row_count,), generator=generator
    )
    return values, live_counts


def _pooled_rms(values, live_counts):
    columns = torch.arange(values.shape[1])[None, :]
    live = columns.lt(live_counts[:, None]).to(torch.float64)
    squared = values.to(torch.float64).square() * live
    return float((squared.sum() / live.sum()) ** 0.5), float(live.sum())


def lemma_exactness_and_merge_order():
    generator = torch.Generator().manual_seed(7)
    batches = [_synthetic_rows(generator, n, 24) for n in (1, 17, 256, 3)]
    forward = OnlineCoefficientPopulationState()
    for values, counts in batches:
        forward.observe_rows_(values, counts)
    backward = OnlineCoefficientPopulationState()
    for values, counts in reversed(batches):
        backward.observe_rows_(values, counts)
    pooled, live_total = _pooled_rms(
        torch.cat([v for v, _ in batches]),
        torch.cat([c for _, c in batches]),
    )
    print("[1] exactness/merge-order")
    print(f"    pooled RMS          {pooled:.17g} over {live_total:.0f} scalars")
    print(f"    forward online RMS  {forward.population_root_mean_square():.17g}")
    print(f"    backward online RMS {backward.population_root_mean_square():.17g}")
    print(
        "    |forward-pooled| =",
        abs(forward.population_root_mean_square() - pooled),
        " |forward-backward| =",
        abs(
            forward.population_root_mean_square()
            - backward.population_root_mean_square()
        ),
    )


def lemma_bind_multiband_online():
    generator = torch.Generator().manual_seed(11)
    configuration = coefficient_population_preconditioning_from_mapping(
        {"law": "online_population_root_mean_square_v1"}
    )
    print("[2] online bind against multi-band declared coordinates")
    seen_values, seen_counts = [], []
    for step in range(3):
        values, counts = _synthetic_rows(generator, 64, 12)
        seen_values.append(values)
        seen_counts.append(counts)
        boundary = PackedCoefficientRowBoundary(
            coordinate_law="window_family_address_column_0",
            statistical_coordinates=PackedCoefficientRowStatisticalCoordinates(
                statistical_class_ids=torch.zeros(64, dtype=torch.int64),
                resolution_band_ids=torch.randint(
                    0, 3, (64,), generator=generator
                ),
            ),
        )
        bound = bind_configured_coefficient_preconditioning(
            configuration, boundary, values, counts
        )
        pooled, _ = _pooled_rms(
            torch.cat(seen_values), torch.cat(seen_counts)
        )
        sigma = float(bound.population.population_root_mean_squares[0])
        print(
            f"    bind {step}: table rows="
            f"{bound.population.population_root_mean_squares.shape[0]}"
            f" positions unique={bound.complete_row_sigma_positions.unique().tolist()}"
            f" sigma={sigma:.17g} pooled={pooled:.17g}"
            f" |diff|={abs(sigma - pooled):.3g}"
        )
    legacy = coefficient_population_preconditioning_from_mapping(
        {
            "law": (
                "edm_population_root_mean_square_by_"
                "statistical_class_and_resolution_band_v1"
            ),
            "entries": [
                {
                    "statistical_class_id": 0,
                    "resolution_band_id": band,
                    "population_root_mean_square": 0.5 + band,
                }
                for band in range(3)
            ],
        }
    )
    values, counts = _synthetic_rows(generator, 32, 12)
    boundary = PackedCoefficientRowBoundary(
        coordinate_law="window_family_address_column_0",
        statistical_coordinates=PackedCoefficientRowStatisticalCoordinates(
            statistical_class_ids=torch.zeros(32, dtype=torch.int64),
            resolution_band_ids=torch.randint(0, 3, (32,), generator=generator),
        ),
    )
    bound = bind_configured_coefficient_preconditioning(
        legacy, boundary, values, counts
    )
    print(
        "    legacy law still binds verbatim: table rows =",
        bound.population.population_root_mean_squares.shape[0],
    )


def lemma_parseval():
    generator = torch.Generator().manual_seed(13)
    field = torch.randn(8 * 16 * 16, 1, generator=generator)
    extents = torch.tensor([8, 16, 16])
    coefficients = fpc._analyze_document(
        field,
        extents,
        extents,
        torch.tensor([8, 16, 16]),
        torch.zeros(1, 3, dtype=torch.int64),
        1,
    )
    field_energy = float(field.to(torch.float64).square().sum())
    coefficient_energy = float(
        coefficients.to(torch.complex128).abs().square().sum()
    )
    print("[3] Parseval exactness (declared analysis, T=1 R=3 document)")
    print(f"    field energy       {field_energy:.17g}")
    print(f"    coefficient energy {coefficient_energy:.17g}")
    print(
        "    relative defect    ",
        abs(field_energy - coefficient_energy) / field_energy,
    )


def lemma_orbit_bootstrap():
    generator = torch.Generator().manual_seed(17)
    width = 8
    stage_rows = (4, 28, 224)
    stage_scales = (3.0, 1.0, 0.25)

    def document():
        values, stages = [], []
        for stage, (rows, scale) in enumerate(zip(stage_rows, stage_scales)):
            values.append(
                scale * torch.randn(rows, width, generator=generator)
            )
            stages.append(torch.full((rows,), stage, dtype=torch.int64))
        return torch.cat(values), torch.cat(stages)

    documents = [document() for _ in range(64)]
    counts_full = torch.full(
        (sum(stage_rows),), width, dtype=torch.int64
    )
    population_counts = torch.zeros(3, dtype=torch.float64)
    population_squares = torch.zeros(3, dtype=torch.float64)
    for values, stages in documents:
        counts, squares = stage_population_moments(
            values, counts_full, stages
        )
        population_counts += counts
        population_squares += squares
    population_rms = (population_squares / population_counts).sqrt()

    one_values, one_stages = documents[0]
    draws = bootstrap_stage_root_mean_squares(
        one_values,
        counts_full,
        one_stages,
        resample_count=512,
        sampling_seed=23,
    )
    lower = draws.quantile(0.025, dim=0)
    upper = draws.quantile(0.975, dim=0)
    replay = bootstrap_stage_root_mean_squares(
        one_values,
        counts_full,
        one_stages,
        resample_count=512,
        sampling_seed=23,
    )
    print("[4] orbit bootstrap: ONE document vs 64-document population")
    for stage in range(3):
        covered = bool(
            lower[stage] <= population_rms[stage] <= upper[stage]
        )
        print(
            f"    stage {stage}: population RMS {float(population_rms[stage]):.6f}"
            f"  doc-0 95% interval [{float(lower[stage]):.6f},"
            f" {float(upper[stage]):.6f}]  covered={covered}"
            f"  (stage rows in one doc: {stage_rows[stage]})"
        )
    print(
        "    replayable (identical seed, bit-identical draws):",
        bool(draws.eq(replay).all()),
    )
    coverage = torch.zeros(3, dtype=torch.float64)
    for ordinal, (values, stages) in enumerate(documents):
        document_draws = bootstrap_stage_root_mean_squares(
            values,
            counts_full,
            stages,
            resample_count=256,
            sampling_seed=29 + ordinal,
        )
        coverage += (
            document_draws.quantile(0.025, dim=0).le(population_rms)
            & document_draws.quantile(0.975, dim=0).ge(population_rms)
        ).to(torch.float64)
    coverage /= len(documents)
    print(
        "    95% interval coverage rate over 64 single-document bootstraps"
        " (per stage, nominal 0.95; percentile intervals undercover at"
        f" tiny n): {[round(float(v), 3) for v in coverage]}"
    )


def main():
    lemma_exactness_and_merge_order()
    lemma_bind_multiband_online()
    lemma_parseval()
    lemma_orbit_bootstrap()


main()
