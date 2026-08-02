# Continuous SIT Morton-causal training — 2026-08-01

The continuous spectral image tokenizer (SIT) ablation was trained for
600.244 post-warmup seconds on two RTX 5090 devices.  The center remains 256
continuous 512-dimensional vectors: this run measures reconstruction and
optimization geometry, not a compressed byte rate.

The run completed 1,319 finite optimizer updates over 32,056 generated dragon
views.  Aggregate throughput was 53.40 images/second.  The online critical
batch estimate selected effective global batches from 16 through 64 without
changing the physical microbatch shape.  No update was nonfinite.

Windowed optimizer diagnostics:

| training seconds | median objective | median gradient norm |
|---:|---:|---:|
| 0–60 | 0.254900 | 0.124739 |
| 60–180 | 0.056668 | 0.099755 |
| 180–360 | 0.027918 | 0.057981 |
| 360–600 | 0.026221 | 0.014215 |

The one-cycle schedule was configured for 1,000 updates and reached its
`4e-7` floor after approximately 370 seconds.  The final interval is therefore
a stability observation, not a well-powered continuation of the descent.

## Strict held-out trajectory

The table uses the complete 256-position continuous center.  Histogram W1 and
SDF/SVG transport are lower-is-better.  Histogram conditioning and spatial
correlation are higher-is-better.

| checkpoint | seconds | coefficient bundle | histogram W1 | histogram conditioning | SDF/SVG transport | spatial correlation | collapse fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| random initialization | 0.0 | 1.00263 | 0.57514 | 0.00002 | 0.40957 | -0.00089 | 0.625 |
| step 483 | 180.1 | 0.04041 | 0.08357 | 0.61465 | 0.20393 | 0.5394 | 0.375 |
| step 993 | 360.1 | 0.02932 | 0.04519 | 0.80852 | 0.13761 | 0.6458 | 0.000 |
| final, step 1319 | 600.2 | 0.02936 | 0.04484 | 0.81021 | 0.13788 | 0.6465 | 0.000 |

The run is not an all-black or unconditional circuit.  By 360 seconds every
held-out view clears the collapse gate, input-conditioned color distributions
are present, and large spatial geometry covaries with the input.

## Final continuous-prefix frontier

| positions | coefficient bundle | histogram W1 | histogram conditioning | SDF/SVG transport | spatial correlation | collapse fraction |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.02720 | 0.04484 | 0.81018 | 0.13820 | 0.64684 | 0.000 |
| 128 | 0.02731 | 0.04484 | 0.81019 | 0.13800 | 0.64683 | 0.000 |
| 192 | 0.02776 | 0.04484 | 0.81022 | 0.13790 | 0.64674 | 0.000 |
| 256 | 0.02936 | 0.04484 | 0.81021 | 0.13788 | 0.64652 | 0.000 |

The near-identical image metrics and renders across 64–256 positions expose
the principal limitation of this run: it learned a useful coarse
approximation-scale representation, but the additional detail-scale positions
do not yet buy measurable marginal high-frequency recovery.

The 10-minute Morton coefficient VQ+BPE baseline remains stronger at its
2,549-byte operating point: histogram W1 0.04129, SDF/SVG transport 0.04959,
and spatial correlation 0.70193.  That is a directional quality comparison,
not a rate-matched claim: SIT is continuous and the two evaluations use
different held-out shapes and sample keys.

Evidence is under
`figures/training_evidence/sit_continuous_haar_morton_256_10min/`, including
per-view histogram, SDF/SVG, and covariance panels for initialization, 180
seconds, 360 seconds, and final state.  The `comparison/` subdirectory contains
the strict-metric and rendered-evidence montages.
