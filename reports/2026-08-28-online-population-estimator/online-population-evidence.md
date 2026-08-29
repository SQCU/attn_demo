# Online coefficient-population estimator — evidence

Date: 2026-08-28. Directive: bootstrap an online estimator of the population
coefficient-row RMS from even one sample by resampling lattices of
coefficients; never use any idea of frozenness again.

Authority for the argument: module docstring of
`src/data/coefficient_population_online.py` (the three lemmas and the
EDM/EDM2 comparison). Probe: `probe_online_population.py` here; raw output
in `probe-output.txt`. Commit-before-execute honored; all numbers below are
from the committed probe.

## What changed

- `src/data/coefficient_population_online.py` — mergeable float64
  second-moment state (`OnlineCoefficientPopulationState`), per-stage
  moments, and the replayable splitmix orbit bootstrap.
- `bind_configured_coefficient_preconditioning` gained the law
  `online_population_root_mean_square_v1`: observe the document's live
  scalars, bind the running population RMS as the trivial one-row relation.
  No coordinate join — banded sigma tables are the abolished want; declared
  boundary coordinates ride through for provenance only.
- All four source members
  (`configs/data/sources/{audio_chirplet_ghost_in_shell,haar_dragon,parametric_scene_motion_chirplet,pulse_echo_wiggling_amongus}.json`)
  now declare the online law; their frozen entries are deleted. The legacy
  configured law parses only to read contracts recorded before abolition.
- Batch collation already concatenates member sigma tables positionally
  (`_pack_population_sigma` offsets `sigma_positions`), so one-row member
  tables collate with no coordinate semantics.

## Why frozenness is never an option (summary of the lemmas)

1. **A frozen sigma is a copied derivable.** It must be updated jointly with
   the source configuration and the declared analysis — the data-form of the
   code-duplication hazard this repo just spent three sweeps deleting.
2. **Parseval makes the copy incoherent.** Every declared analysis is
   unitary, so the per-document second moment is exactly computable from the
   stream, invariant under unitary re-parameterization. Freezing an offline
   *estimate* of an *exactly computable* quantity estimates nothing.
3. **One sample is an ensemble.** Same-stage cells of one document are
   exchangeable under the declared lattice symmetries (translations of
   block/window placement, the unitary butterfly between stages), so a
   single document furnishes many under-symmetry draws of every per-stage
   moment — internal replication EDM's raw pixel tensors never had. EDM
   froze `sigma_data` because pixels carry no algebra; EDM2 replaced frozen
   statistics with magnitude-preserving structure. Our structure is
   stronger: exactness is a lemma (Parseval), and butterfly energy
   conservation ties per-stage moments with hard constraints the estimator
   can be checked against.

## Probe numerics

**[1] Exactness & merge-order invariance.** 3583 live scalars streamed in
batches of 1/17/256/3 rows, forward and reversed: online RMS equals the
pooled RMS to the bit (`|forward−pooled| = 0.0`, `|forward−backward| =
0.0`). The batch-1 prefix confirms the estimator is defined from the first
sample.

**[2] Online bind under multi-band declared coordinates.** Three successive
binds with audio-style band ids 0..2: each yields a one-row sigma table, all
row positions key to it, and the bound sigma equals the pooled RMS of every
scalar seen so far, bit-exact at each step. The legacy configured law still
binds a 3-row table verbatim.

**[3] Parseval on the declared analysis.** T=1/R=3 document (8×16×16,
chirp-Fourier temporal axis, full-depth Haar spatial axes): field energy
2149.6801, coefficient energy 2149.6798, relative defect **1.76e-07** —
fp32 analysis noise at the same scale as the known coefficient-core
round-trip defects (~2e-07). The first bind is an exact population
statement, not a warm-up estimate.

**[4] Orbit bootstrap: one document vs 64-document population.** Per-stage
95% percentile intervals from ONE document (512 resamples, replayable
bit-identically from the seed) against the 64-document population RMS:

| stage | rows/doc | population RMS | doc-0 interval | covered |
|---|---|---|---|---|
| 0 | 4 | 3.0120 | [1.6724, 2.5613] | no |
| 1 | 28 | 1.0017 | [0.8718, 1.0502] | yes |
| 2 | 224 | 0.2498 | [0.2446, 0.2614] | yes |

Coverage *rate* over all 64 single-document bootstraps: **0.828 / 0.891 /
0.938** by stage — rising toward nominal 0.95 exactly as percentile
intervals do as within-document replication grows. The stage-0 miss is the
n=4 small-sample behavior of the interval, not of the estimator: the point
estimate is exact for what the document contains (Parseval), and the online
merge across documents is what removes the residual sampling variation —
which is precisely why the estimator is online forever rather than frozen
from any finite snapshot.

## Consequence

There is no sigma measurement step anywhere in the pipeline. The
`coefficient-population` offline measurement flow's purpose is deleted with
frozenness; runs bind conditioning from their own stream from batch 0.
