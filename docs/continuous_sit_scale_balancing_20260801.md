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

## Energy-conditioned derivative result

The successor is preserved as
`sit_continuous_haar_morton_256_gradient_balanced_3min.json`. It was trained for
180 wall-clock seconds from the identical seeded initialization and evaluated
at 60, 120, and 180 seconds at every complete-scale rate.

| full-rate measure | 60 s | 120 s | 180 s |
|---|---:|---:|---:|
| histogram W1 | 0.21148 | 0.09738 | 0.06575 |
| histogram conditioning | 0.02234 | 0.56420 | 0.70699 |
| target chroma mass recalled | 0.08069 | 0.37731 | 0.64067 |
| SDF/SVG transport | 0.44885 | 0.26777 | 0.16837 |
| spatial correlation | 0.05854 | 0.51418 | 0.62478 |
| collapse fraction | 0.375 | 0.125 | 0.125 |

At the matched 180-second checkpoint, the energy-conditioned derivative
strictly improves the accepted image measures over the original objective:

| full-rate measure | original | energy-conditioned |
|---|---:|---:|
| images seen | 9,328 | 6,272 |
| histogram W1 | 0.08357 | 0.06575 |
| histogram conditioning | 0.61465 | 0.70699 |
| target chroma mass recalled | 0.46227 | 0.64067 |
| SDF/SVG transport | 0.20393 | 0.16837 |
| spatial correlation | 0.53939 | 0.62478 |
| collapse fraction | 0.375 | 0.125 |

The rate sweep also exposes the first useful marginal-scale color signal. In
the energy-conditioned run, target chroma mass recalled rises from `0.52137`
at 64 continuous latent positions to `0.64067` at 256. Histogram W1 remains
nearly flat (`0.06585` to `0.06575`) and SDF transport remains nearly flat
(`0.16889` to `0.16837`), so the additional scales are recovering missing
chroma support but have not yet converted that support into materially better
bulk color proportions or geometry. The fine-scale relative training
distortions also remain close to one. This accepts the derivative correction
as a substantially better early-training objective, while leaving strong
marginal fine-detail descent as the next unresolved gate.

## Boundary-sensitive SDF qualification

The original SDF/SVG parser measures target-defined absolute iso-volumes in
foreground distance, luminance, and opponent-colour fields. It remains useful
and is retained unchanged, but it can miss a visibly obvious block or texture
boundary when reconstruction contrast does not cross the target's absolute
iso-value.

Strict evaluation now reports a complementary
`boundary_sdf_svg_transport_distance`. It constructs a local RGB colour-change
field, assigns each edge to both adjacent coefficient-export cells, and
normalizes that field by its own robust 98th-percentile magnitude. Target and
reconstruction are normalized independently because histogram/support metrics
already retain the omitted amplitude and colour-proportion information. A
constant monochrome reconstruction still produces an exact zero boundary
field, while arbitrary high-frequency texture is penalized by contour
placement and perimeter/area mismatch. The existing SDF metric remains in
every report so historical trajectories keep a fixed ruler; the new evidence
panels show both absolute iso-volume SDFs and normalized colour-boundary SDFs.

The ten-minute continuation uses the identical model, source, loss, and seeded
initialization under
`sit_continuous_haar_morton_256_gradient_balanced_10min.json`. Its one-cycle
schedule spans 1,000 updates, with strict checkpoints targeted at approximately
five and ten wall-clock minutes.
