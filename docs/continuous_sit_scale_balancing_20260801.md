# Continuous SIT scale-loss balancing — 2026-08-01

The first scale-balancing ablation used exact band-limited prefix targets,
detached earlier output bands in each marginal prefix loss, and fully
null-normalized epsilon-conditioned Charbonnier distortion at every scale.
It is preserved by configuration as
`sit_continuous_haar_morton_256_balanced_3min.json`.

At 180 matched wall-clock seconds it regressed against the original objective:

| full-rate measure | original | fully null-normalized |
|---|---:|---:|
| images seen | 9,328 | 6,176 |
| histogram W1 | 0.08357 | 0.22391 |
| histogram conditioning | 0.61465 | 0.00452 |
| SDF/SVG transport | 0.20393 | 0.47441 |
| spatial correlation | 0.53939 | 0.07629 |
| collapse fraction | 0.375 | 0.375 |

The fine-scale relative distortions remained close to one while the aggregate
gradient norm was roughly twenty times the original objective. Dividing a
band's error by its small null distortion equalized the reported loss but made
low-energy bands dominate shared parameters before their 4.5x and 18x output
expansions could reduce that loss. The loss therefore destroyed the original
coarse acquisition trajectory without purchasing fine reconstruction.

The successor configuration keeps the same reported relative distortion but
uses a different derivative. For squared band error `E` and target energy `N`,
`E / sqrt(N)` has constant zero-predictor output-gradient norm. A detached
correction retains the dimensionless forward value `E / N`. Band and marginal
terms are also reduced to one quarter of their former aggregate weight, while
the correctly paired prefix objective regains unit weight.
