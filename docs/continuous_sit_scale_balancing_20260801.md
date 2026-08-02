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

## Five-to-ten-minute trajectory

The ten-minute run processed 20,000-plus independently sampled images without
a non-finite update. The same strict eight-view evaluation was applied to the
five-minute checkpoint and final checkpoint.

| full-rate measure | 5 minutes | 10 minutes |
|---|---:|---:|
| histogram W1 | 0.04398 | 0.04112 |
| histogram conditioning | 0.81461 | 0.82460 |
| target chroma mass recalled | 0.89240 | 0.89102 |
| SDF/SVG transport | 0.13719 | 0.13340 |
| normalized-boundary transport | 0.06514 | 0.06279 |
| spatial correlation | 0.64952 | 0.66296 |

The added five minutes therefore purchase direct but diminishing spatial
improvement: SDF transport falls 2.8%, normalized-boundary transport falls
3.6%, spatial correlation rises 2.1%, and histogram W1 falls 6.5%. Full-rate
chroma mass recall is already saturated by five minutes. The normalized
boundary panels visibly expose both the learned block boundaries and the
remaining incorrectly placed texture which the absolute iso-volume parser can
miss.

The rate sweep distinguishes coarse improvement from marginal detail:

| checkpoint | rate | histogram W1 | chroma mass recalled | SDF transport | boundary transport | spatial correlation |
|---|---:|---:|---:|---:|---:|---:|
| 5 minutes | 64 | 0.04418 | 0.79879 | 0.14161 | 0.06130 | 0.65997 |
| 5 minutes | 256 | 0.04398 | 0.89240 | 0.13719 | 0.06514 | 0.64952 |
| 10 minutes | 64 | 0.04145 | 0.82619 | 0.13882 | 0.06250 | 0.66583 |
| 10 minutes | 256 | 0.04112 | 0.89102 | 0.13340 | 0.06279 | 0.66296 |

Additional scales reliably recover otherwise missing chroma mass and improve
the absolute SDF measure. At five minutes they also add incorrectly placed
fine boundaries and slightly reduce spatial correlation. By ten minutes that
boundary penalty has nearly closed, but the full-rate boundary score still
does not beat the 64-position prefix. Fine-detail placement remains the active
deficit.

Minute-binned medians locate diminishing objective returns near eight to nine
minutes. Median loss slope changes from about `-0.0079/min` near 4.5 minutes to
`-0.0011/min` near 8.5 minutes, then becomes smaller than batch variation.
Median gradient norm falls from `3.30` to `1.21` over the same interval but
remains finite and structured. At about 9.5 minutes the three detail-band
slopes remain approximately `-0.0062`, `-0.0027`, and `-0.0029` null-relative
error per minute. This is not a zero-gradient plateau: the aggregate objective
is dominated by already-solved coarse terms while fine-scale learning
continues slowly under the descending one-cycle learning rate.

## Multiscale texture-support geometry

The normalized one-pixel boundary field still conflates two different spatial
objects. A textured region is represented as a cloud of internal edges, while
a blockier approximation is represented by a few high-amplitude seams. Its
SDF can transport those edge clouds, but it does not explicitly represent the
boundary of the region in which texture exists.

Strict evaluation therefore retains both preceding geometry measures and adds
`texture_sdf_svg_transport_distance`. At configured metric-space radii
`[1, 2, 4, 8]`, the new field computes local RGB second central moments,
aggregates their energy, and normalizes target and reconstruction fields
independently. Thresholded local-variance support becomes a filled volume; its
SDF and vector contours expose the envelope of a textured region. Colour
amplitude and proportion remain accountable to the histogram and chroma
support metrics.

The committed metric-space demonstration holds global colour statistics nearly
fixed while moving or deleting the textured half of an image:

| reconstruction | absolute transport | raw-edge transport | texture-support transport |
|---|---:|---:|---:|
| identity | 0.0000 | 0.0000 | 0.0000 |
| aligned blocky texture | 0.0403 | 0.2009 | 0.1017 |
| spatially shifted blocky texture | 0.1288 | 0.2938 | 0.2100 |
| texture everywhere | 0.1826 | 0.2265 | 0.2363 |
| monochrome | 0.5127 | 0.7475 | 0.7527 |

Thus the new field recognizes a correctly located low-frequency approximation
without rewarding indiscriminate texture or a constant output. Every evidence
render now places target/reconstruction texture-support SDFs and their contour
overlay beside the historical absolute and raw-edge panels.

### Carrier-scale-invariant texture envelope

Review of the earlier, visibly blockier reconstructions exposed a remaining
ambiguity.  The implementation above retained one field per radius and
averaged their transports, while the evidence renderer always selected the
largest configured radius.  It therefore mixed two questions: whether the
textured region was in the correct place, and whether its internal carrier had
the correct spatial frequency.  A coarse but correctly placed block lattice
could have an obvious envelope to a human while disagreeing at nearly every
per-radius slice.

Strict evaluation now reports both quantities.  The historical
`texture_sdf_svg_*` statistics remain the carrier-scale-sensitive detail
measure.  The `texture_envelope_sdf_svg_*` statistics form a pointwise union
of the independently normalized local-variance fields before constructing
the target-defined level sets, SDFs, and vector contours.  This second field
asks only where some configured scale contains texture.  It does not forgive
missing chroma, missing fine detail, texture in the wrong location, or a
constant reconstruction: those remain visible respectively to histogram and
chroma support, the per-radius texture statistic, envelope transport, and the
empty-support penalty.

The controlled parser study now sweeps aligned block carriers with periods
4, 8, and 16 in addition to identity, shifted texture, texture everywhere,
and monochrome output.  Its rendered evidence shows both the old largest-scale
slice and the new joint envelope, so parser failures are inspectable instead
of disappearing into one aggregate number.

The controlled distances establish the intended separation:

| reconstruction | per-radius texture transport | texture-envelope transport |
|---|---:|---:|
| identity | 0.00000 | 0.00000 |
| aligned period 4 | 0.04872 | 0.00002 |
| aligned period 8 | 0.10171 | 0.00324 |
| aligned period 16 | 0.14164 | 0.05024 |
| shifted period 8 | 0.20996 | 0.13116 |
| texture everywhere | 0.23626 | 0.27050 |
| monochrome | 0.75274 | 0.75836 |

Re-evaluation of the exact learned checkpoints gives a less artificial check.
At the blockiest 64-position three-minute reconstruction, view 0 has
per-radius distance `0.03977` but envelope distance `0.02843`; the rendered
envelope contours agree on the right-side textured region while the old score
continues to charge for the wrong block carrier.  Across all eight views the
three-minute aggregate is `0.07907` per-radius and `0.07935` envelope, because
other views genuinely place their texture support incorrectly.  At ten
minutes the 64-position aggregate is `0.06363` per-radius and `0.05763`
envelope; at 256 positions it is `0.06328` and `0.06026`.  The envelope is not
expected to be rate-monotone once region support is present.  Its purpose is
to expose early spatial support acquisition while the retained per-radius
measure records the slower acquisition of carrier frequency and fine detail.

### Carrier-period-tolerant texture region

Inspection of the blockiest evidence found one more parser defect: even the
pointwise multiscale envelope retains periodic holes where the interior of a
large reconstructed block is locally constant. Metric version 7 preserves
all preceding statistics and adds `texture_region_sdf_svg_*`. Each
per-radius local-variance field is grey-closed by its own analysis window
before the fields are unioned. Closing fills carrier-phase holes but retains
the enclosing support boundary; this is terminal evaluation only and cannot
act as a codec featurizer.

The controlled half-plane study now gives:

| reconstruction | per-radius texture | raw envelope | closed texture region |
|---|---:|---:|---:|
| identity | 0.00000 | 0.00000 | 0.00000 |
| aligned period 4 | 0.04872 | 0.00002 | 0.00000 |
| aligned period 8 | 0.10171 | 0.00324 | 0.00008 |
| aligned period 16 | 0.14164 | 0.05024 | 0.00616 |
| aligned period 32 | 0.14328 | 0.11496 | 0.08043 |
| shifted period 8 | 0.20996 | 0.13116 | 0.13056 |
| texture everywhere | 0.23626 | 0.27050 | 0.29956 |
| monochrome | 0.75274 | 0.75836 | 0.75836 |

Thus aligned block carriers inside the represented `[1, 2, 4, 8]` radius
range approach zero region error, while shifted, global, and absent texture
remain far away. Period 32 intentionally exposes the finite analysis-range
limit.

Re-evaluating the exact learned models makes the distinction operational. At
full rate the early blocky 256-position model has per-radius `0.06846`, raw
envelope `0.06442`, and closed-region `0.06323`; its region recovery against
the wrong-image null is `0.33007`. The accepted zero-position model reaches
`0.01613`, `0.01166`, and `0.00757`, respectively, with region recovery
`0.91979`. In the blocky model, view 0 improves from per-radius `0.03900` to
region `0.02267` because its obvious coarse support boundary is real. View 4
worsens from `0.10097` to `0.13102` because the reconstruction places texture
nearly everywhere. The new parser therefore explains individual early
renders more faithfully without laundering their aggregate reconstruction
failure.

### Image-scale-adaptive texture partition

The fixed `[1, 2, 4, 8]` analysis range still fails once a block carrier is
wider than every configured local-variance window. Closing cannot fill an
interior that disappeared before thresholding. Metric version 8 therefore
retains all preceding fields and adds `texture_partition_sdf_svg_*`, whose
private scale-space extends dyadically through one quarter of the metric
image's shorter side. This is a separate support-boundary question; it does
not alter the fixed-range detail-frequency statistics.

The controlled half-plane study isolates the correction:

| reconstruction | fixed texture region | adaptive texture partition |
|---|---:|---:|
| identity | 0.00000 | 0.00000 |
| aligned period 8 | 0.00008 | 0.00231 |
| aligned period 16 | 0.00616 | 0.00380 |
| aligned period 32 | 0.08043 | **0.00598** |
| shifted period 8 | 0.13056 | 0.12185 |
| texture everywhere | 0.29956 | 0.27216 |
| monochrome | 0.75836 | 0.77732 |

The exact early blocky checkpoint gives the necessary less-artificial
qualification. At 64 positions its aggregate fixed-region transport is
`0.06316` and adaptive-partition transport is `0.06117`. Square view 4 changes
from `0.13102` to `0.11174`; the rendered adaptive contour recognizes more of
the coarse carrier's enclosing support while continuing to penalize texture
spread into the background. Wide view 0 remains `0.02267` under both fields:
after the historical longest-side-64 metric resize its short axis is only 16
pixels, so radius 8 already spans the visible carrier. The adaptive statistic
therefore fixes an identifiable scale-range defect but is not presented as a
universal semantic texture segmenter. Literal images, fixed-range carrier
metrics, chroma histograms, and covariance remain coequal evidence.

### Texture-structure parser for blocky partitions

The adaptive partition is still a scalar occupancy field. It can separate a
textured region from a smooth region, but two adjacent textures with equal
local variance occupy the same mask. Metric version 9 adds two signed fields
from a large-window RGB gradient structure tensor. The axis and diagonal
coordinates retain the identity of a coarse texture partition after averaging
away most carrier phase and period.

The expanded controlled study measures both the historical texture-support
case and a second case whose left and right halves contain vertical and
horizontal texture. In the second case, scalar texture occupancy covers the
whole image and cannot express the partition by construction:

| reconstruction | texture-structure transport |
|---|---:|
| identity | 0.00000 |
| aligned orientation, period 8 | 0.01192 |
| aligned orientation, period 16 | 0.01825 |
| orientation halves swapped | 0.11194 |
| one orientation everywhere | 0.24233 |
| monochrome | 0.39287 |

This is the required block tolerance: changing carrier period by 4x remains
much closer than swapping, deleting, or collapsing the partition. It does not
replace the adaptive occupancy score. In the textured-versus-smooth control,
the latter remains the appropriate carrier-invariant question, while the
structure coordinates deliberately retain additional information about the
texture within the occupied region.

The exact early blocky `sit_continuous_haar_morton_256_10min` checkpoint gives
a non-synthetic diagnosis. Aggregate texture-structure transport is `0.27424`
at 64 positions and `0.27433` at 256, while spatial correlation changes from
`0.64684` to `0.64652`. The new coordinate contours likewise remain nearly
unchanged. The later tokens in that run therefore do not repair coarse texture
organization; the flat score is not a failure to see its large block carrier.
For view 0, adaptive occupancy transport is `0.02267` but structure transport
is `0.28546`: the coarse textured support is in approximately the right region,
while its internal organization differs. For view 4, both are poor (`0.11174`
and `0.49173`), matching the literal reconstruction's background-wide block
structure. The v9 evidence directory renders target and reconstruction fields
and the cyan/magenta contour overlay for every view and rate.

## Matched ten-minute schedule and allocation ablations

Two successor runs used the same source, seeded model, loss, 256 total
continuous positions, four accelerators across two hosts, and approximately ten
wall-clock minutes. The LR-floor run preserved `64/64/64/64` positions and
raised the terminal one-cycle learning rate from effectively zero to about
`2e-5`. The detail-concentrated run used `32/32/64/128` positions under that
same schedule. Re-evaluation applies all three geometry parsers to the exact
same terminal reconstructions.

| full-rate measure | decayed-LR reference | LR floor, uniform | LR floor, detail concentrated |
|---|---:|---:|---:|
| images seen | 21,248 | 21,456 | 21,472 |
| updates | 854 | 939 | 982 |
| histogram W1 | 0.04112 | **0.03941** | 0.04825 |
| histogram conditioning | 0.82460 | **0.83029** | 0.79451 |
| target chroma mass recalled | 0.89102 | **0.93151** | 0.83096 |
| absolute SDF/SVG transport | 0.13340 | **0.09735** | 0.19385 |
| raw-edge transport | **0.06279** | 0.06421 | 0.07242 |
| texture-support transport | 0.06759 | **0.06328** | 0.08446 |
| spatial correlation | 0.66296 | **0.68797** | 0.59686 |

The LR floor is accepted for the next optimization comparison: it improves
histogram distance, conditioning, chroma support, bulk geometry,
texture-support geometry, and spatial correlation at matched wallclock. The
small raw-edge regression is qualified rather than hidden: the one-pixel field
penalizes added internal edge mass even when the multiscale texture envelope is
better aligned. The detail-concentrated position allocation is rejected. It
did not reduce total sequence length or improve throughput materially, and
stealing positions from the first two causal scale stages delayed both coarse
conditioning and later detail acquisition.

## Config-selected sparse-FFN ablation

The selected uniform LR-floor codec was also run with its typed approximation
and detail MLPs replaced, through configuration, by DFT grouped sparse FFNs.
Both sparse runs use QuACK's SM120 BF16 expert kernel, sigmoid routing, top-2
selection, 704-coordinate GEGLU experts, FP32 routing decisions, and the same
data, attention, loss, schedule, physical microbatch, and two-device execution
as the dense reference. The 704-coordinate expert width makes active expert
matmul work approximately equal to the original 2,048-coordinate two-matrix
GELU MLP. Four and eight total experts expose different stored capacity and
optimizer-state traffic without changing active top-2 work.

| full-rate measure | dense GELU | 4 experts, top-2 | 8 experts, top-2 |
|---|---:|---:|---:|
| parameters | 110,062,592 | 181,349,376 | 319,826,944 |
| images / 600 training seconds | **21,456** | 19,760 | 17,728 |
| average images / second | **35.69** | 32.90 | 29.53 |
| histogram W1 | **0.03941** | 0.04462 | 0.04394 |
| histogram conditioning | **0.83029** | 0.80974 | 0.81190 |
| target chroma mass recalled | **0.93151** | 0.88962 | 0.89046 |
| absolute SDF/SVG transport | **0.09735** | 0.14049 | 0.13727 |
| raw-edge transport | **0.06421** | 0.06552 | 0.06589 |
| texture-support transport | **0.06328** | 0.07239 | 0.07195 |
| spatial correlation | **0.68797** | 0.66112 | 0.66387 |

All sparse updates were finite and neither model entered an all-black or
unconditional collapse. The eight-expert run improved directly from five to
ten minutes: histogram W1 fell from `0.05043` to `0.04394`, spatial correlation
rose from `0.64457` to `0.66387`, absolute SDF transport fell from `0.14286` to
`0.13727`, and texture-support transport fell from `0.07690` to `0.07195`.

### Routed-row residency follows the sequence schema

The first 512-position sparse launch failed before optimization because it
inherited a literal 1,536-row QuACK workspace from the 256-position config.
That number encoded one particular calling geometry: four documents, 192
detail positions per document, and top-2 routing.  The 512 allocation retains
64 approximation positions but has 448 detail positions, so the same call
requires 3,584 routed rows.  This was an application residency mismatch, not a
kernel or model-capacity limit.

Literal routed-row capacities have therefore been removed from model JSON.
The training runner supplies its physical document capacity at construction;
the codec derives the maximum approximation/detail span from
`tokens_per_scale`, and the selected FFN supplies its route multiplicity.  The
resident capacity is consequently

```
documents * max(approximation_positions, detail_positions) * top_k
```

for both encoder and decoder.  Evaluation supplies one document because it
executes native-shape documents individually.  Callers that do not know a
construction-time document capacity retain DFT's shape-dynamic workspace
path.  This keeps allocations outside the steady-state compiled training call
without pinning patchification or microbatch geometry into the DNN config.
Those are real marginal feature gains, but neither sparse setting repaid its
slower parameter synchronization/update path within ten minutes. Four experts
nearly recover dense throughput and eight experts gain slightly better
terminal quality than four, yet the dense reference remains strictly better on
the accepted chroma, covariance, SDF, and texture measures.

This rejects these two sparse settings, not sparse FFNs in general. In this
short-data regime, every dense weight receives every coefficient-row update,
whereas routing divides the same observations among expert parameters. The
next sparse comparison must improve early expert sample coverage or inherit a
reconstructive dense function before specialization; simply adding dormant
capacity is not a wall-clock fine-feature speedup.

## 512/960-position wall-clock comparison

Increasing the uniform 256-position document to `64/64/128/256` positions
produced the strongest first scaling result.  The dense 512-position model
processed 19,520 images in 600.22 seconds and improved the accepted 256 model
on bulk geometry, spatial covariance, and both texture measures.  A matched
four-expert QuACK model at learning rate `1.5e-4` learned the coefficient
detail bands faster and recalled more chroma, but retained weaker geometry.

The next valid power-of-two-compatible split was `64/128/256/512`, or 960
total positions.  It processed 18,368 images in 600.14 seconds: 94.1% as many
images as dense 512 while exposing 1.875 times as many positions.  This rules
out a gross attention-throughput barrier at this scale.  It did not improve
reconstruction, however.  Additional prefixes mostly added chroma while
slightly reducing spatial correlation.

| terminal full-rate measure | dense 512 | sparse 512, `1.5e-4` | dense 960 |
|---|---:|---:|---:|
| images / 600 seconds | **19,520** | 17,600 | 18,368 |
| histogram W1 | **0.03812** | 0.03812 | 0.04238 |
| histogram conditioning | **0.83675** | 0.83633 | 0.81817 |
| target chroma mass recalled | 0.92732 | **0.95777** | 0.88178 |
| spatial correlation | **0.72833** | 0.70427 | 0.66384 |
| SDF/SVG transport | **0.07920** | 0.09041 | 0.13469 |
| raw-boundary transport | **0.05903** | 0.06827 | 0.06098 |
| carrier-sensitive texture transport | **0.05064** | 0.06546 | 0.06815 |
| texture-envelope transport | **0.04466** | 0.06264 | 0.06439 |

The allocation result is therefore capacity-negative but systems-positive:
finer patchification is nearly free in wall-clock terms under this projection
geometry, yet position count alone does not align the marginal detail
gradient with the image field.

## Prediction-bounded marginal scale gradients

The energy-balanced objective originally retained the reported relative band
error `E/N` while using `E/sqrt(N)` as its derivative surrogate.  This gives a
constant zero-predictor output-gradient norm, but once a low-energy target is
badly predicted its norm grows as `sqrt(E/N)`.  Raising the unresolved-detail
marginal hinge from `0.125` to `0.25` and `0.5` exposed the consequence.  Both
unbounded runs remained finite, but the 2x run produced repeated gradient
excursions up to about 20 during ordinary loss values, lost its earlier
fine-band advantage, and regressed sharply in strict image evaluation.

The successor keeps the forward value exactly `E/N` and changes only the
derivative surrogate to

```
sqrt(2) * E / sqrt(N + stopgrad(E))
```

For each epsilon slice, soft live weights in `[0, 1]` make the zero-predictor
output-gradient norm no greater than two and the arbitrarily large-error norm
no greater than `2 sqrt(2)`.  A detached correction preserves the same
telemetry and model-selection value.  This is magnitude conditioning, not
gradient clipping: every coordinate retains its analytical direction and the
optimizer still sees the complete gradient.

Four matched ten-minute runs separate derivative geometry from hinge weight:

| terminal full-rate measure | reference | unbounded 2x | unbounded 4x | bounded 1x | bounded 2x |
|---|---:|---:|---:|---:|---:|
| histogram W1 | 0.03812 | 0.04125 | 0.04274 | 0.04120 | **0.03609** |
| histogram conditioning | 0.83675 | 0.82302 | 0.81654 | 0.82328 | **0.84453** |
| target chroma mass recalled | 0.92732 | 0.89305 | 0.88364 | 0.89391 | **0.93429** |
| spatial correlation | 0.72833 | 0.65358 | 0.66820 | 0.67542 | **0.73652** |
| SDF/SVG transport | 0.07920 | 0.13947 | 0.13977 | 0.11592 | **0.07452** |
| raw-boundary transport | **0.05903** | 0.06117 | 0.06080 | 0.06209 | 0.06499 |
| carrier-sensitive texture transport | **0.05064** | 0.06783 | 0.06780 | 0.06588 | 0.05189 |
| texture-envelope transport | 0.04466 | 0.06525 | 0.06526 | 0.06154 | **0.04397** |

The bounded 2x run is accepted as the new aggregate best.  It processed
19,616 images in 600.91 seconds, so the gain does not come from additional
examples or a slower calling path.  From five to ten minutes its full-rate
histogram W1 falls from `0.04381` to `0.03609`, spatial correlation rises from
`0.65468` to `0.73652`, SDF transport falls from `0.14131` to `0.07452`, and
texture-envelope transport falls from `0.06570` to `0.04397`.  This is the
requested direct late spatial improvement rather than a coefficient-only
claim.  Every strict checkpoint has zero all-black/unconditional collapse.

Two qualifications remain explicit.  Raw one-pixel boundary transport
regresses against the reference, and carrier-sensitive texture transport is
slightly worse, even as the carrier-invariant envelope and bulk SDF improve.
The bounded 2x run also contains one finite parameter-gradient outlier of
`302.57` at 480.37 seconds while all reported loss components are ordinary.
The loss-output derivative is bounded, so that event is a transformer-Jacobian
effect and remains an unresolved stability target.

The wall-clock trajectory and strict rendered comparison are written to
`figures/training_evidence/sit_continuous_haar_morton_512_detail_acquisition/`
as `marginal_gradient_geometry.*` and
`strict_marginal_gradient_geometry/`.  The five- and ten-minute evidence for
the accepted run remains under its own configuration-named figure directory.

## Signal-first learned-position initialization

The late gradient replication separated two phenomena.  Six finite excursions
appeared in the reference run, with a maximum synchronized norm of `369.28`.
Their energy was distributed backward through the encoder's early residual
layers rather than concentrated in the loss or one parameter.  The triggering
coefficient batches had ordinary RMS, maxima, shapes, and scale decay.  These
events are therefore transient high singular values of the composed
decoder--encoder Jacobian, not OOD source magnitude or reduction overflow.

The same audit exposed the more important fine-scale blocker.  PyTorch's
default learned embedding initialization left both positional tables at RMS
approximately one (`0.9998` encoder, `0.9889` decoder after training).  The
dragon source's projected finest-detail contribution is only approximately
`0.01--0.04` RMS before the first LayerNorm.  Addition followed by LayerNorm
therefore presented the fine-scale encoder with an almost entirely positional
direction while the approximation patches, whose RMS is `3--5`, remained
visible.  This predicts exactly the observed behavior: useful coarse recovery
and detail-band relative errors pinned near the zero-predictor value of one.

The matched successor changes only a construction-time configuration option:
the encoder and decoder learned positional tables start at exact zero.  The
tables remain independently trainable, and Morton causality still supplies the
ordering relation.  All other parameters retain the identical seeded values
because zeroing consumes no random draws.  After ten minutes the learned table
RMS values are `0.00207` and `0.00280`; position is present at the scale selected
by optimization rather than imposed at unit magnitude.

This removes the detail plateau immediately.  At ten minutes the three detail
bands reach null-relative errors `0.302`, `0.471`, and `0.567`; the matched
reference remains near `0.98`, `0.97`, and `0.98`.  The new run processed
19,376 images in 600.44 seconds versus 19,680 in 600.38 seconds for the
instrumented reference, so the result is not additional wall-clock or a faster
calling path.  Its gradients are initially larger because detail data is now
visible, but all updates are finite and every norm-above-64 event occurs in the
first 24 optimizer updates.  No late Jacobian excursion recurs.

| full-rate strict measure | old 5 min | old 10 min | zero-position 5 min | zero-position 10 min |
|---|---:|---:|---:|---:|
| histogram W1 | 0.04597 | 0.03590 | 0.02496 | **0.01997** |
| histogram conditioning | 0.80405 | 0.84540 | 0.89523 | **0.91681** |
| target chroma mass recalled | 0.88231 | 0.94582 | **1.00000** | **1.00000** |
| spatial correlation | 0.65150 | 0.73169 | 0.85412 | **0.90018** |
| SDF/SVG transport | 0.13998 | 0.07735 | 0.03762 | **0.02637** |
| raw-boundary transport | 0.06224 | 0.06000 | 0.04656 | **0.03172** |
| carrier-sensitive texture transport | 0.07070 | 0.05104 | 0.02477 | **0.01613** |
| texture-envelope transport | 0.06834 | 0.04362 | 0.01720 | **0.01166** |

The rate frontier now has meaningful marginal semantics.  From 64 to 128
positions at ten minutes, histogram W1 improves `0.02094 -> 0.01928`, spatial
correlation improves `0.89597 -> 0.91139`, boundary transport improves
`0.03805 -> 0.03175`, and texture transport improves `0.01769 -> 0.01613`.
The 256-position stage completes held-out chroma support.  The 256- and
512-position stages do not yet improve bulk spatial measures over 128: they
add visibly sharper carrier detail but also misplaced high-frequency energy.
That residual rate non-monotonicity, rather than failure to learn any detail,
is the next loss/patchification target.

The matched training trajectory and strict rendered comparison are under
`figures/training_evidence/sit_continuous_haar_morton_512_zero_position_detail_acquisition/`.
Exact five- and ten-minute evidence remains under the zero-position
configuration's figure directory.

## Finest-scale patch chunking

A matched patchification ablation retained the accepted `64/64/128` prefix
and increased only the finest scale from 256 to 512 Morton patches.  This
changes the finest raw patch projection from `2304 -> 512` to `1152 -> 512`
and increases the complete continuous sequence from 512 to 768 positions.
The construction fits the existing packed causal attention path without a
larger context allocation or a rectangular document axis.

The systems cost is modest: the 768-position run processes 18,592 images in
600.36 seconds versus 19,376 in 600.44 seconds for the 512-position reference.
Its terminal finest-band null-relative distortion improves from `0.567` to
`0.426`, and its full-rate coefficient Charbonnier improves from
`0.04068` to `0.04012`.  Finer chunking therefore does make the local linear
projection and coefficient task easier.

It is rejected on the wall-clock image gate.  At full rate its histogram W1 is
`0.02001` versus `0.01997`, spatial correlation is `0.89625` versus `0.90018`,
SDF transport is `0.02826` versus `0.02637`, boundary transport is `0.03337`
versus `0.03172`, texture transport is `0.01666` versus `0.01613`, and
texture-envelope transport is `0.01269` versus `0.01166`.  The additional
positions recover more coefficient energy but do not repay their 4% reduction
in examples or improve placement of that energy within ten minutes.

The 512-position signal-first model remains the accepted reference.  Matched
training and strict-render figures are preserved as
`fine_patch_chunk_training.*` and `fine_patch_chunk_comparison/` beside the
signal-first evidence.

## Function-preserving sparse FFN capacity

The earlier sparse FFN ablations replaced the working dense GELU function at
initialization. DFT now exposes `ResidualDenseGELUMoEFFN`, whose algebra is

```
GELU_FFN(x) + RoutedExperts(x)
```

with every routed expert down projection initialized to exact zero. The
construction is therefore exactly the ordinary dense function at step zero.
The first update can move expert output projections; feature and router
gradients become live after those projections carry signal. Four top-2 QuACK
SM120 experts of width 704 were added to every approximation/detail MLP while
retaining the dense width of 2048.

The first ten-minute run is stable and reconstructive but fails the wallclock
gate. It processed 10,848 images in 600.80 seconds at about 23.1 images/s and
made 339 finite updates. Full-rate histogram W1 is `0.03823`, spatial
correlation `0.79659`, SDF transport `0.05565`, carrier texture `0.03745`, raw
texture envelope `0.02976`, and closed texture region `0.02817`. The accepted
dense reference remains better at `0.01997`, `0.90018`, `0.02637`, `0.01613`,
`0.01166`, and `0.00757`.

This is not an immediate gradient-geometry regression. At optimizer step 339,
the sparse full-prefix coefficient loss is `0.27509`, ahead of the dense
reference's `0.29786` at the same step and nearly identical learning rate. The
wallclock mismatch is that the sparse run used four devices while the dense
reference used two. The inherited hard minimum of two accumulation steps
therefore forced effective batch 32 on sparse versus 16 on dense, even after
the online estimator reported a target batch of 16. Combined with lower
expert-kernel goodput, that reduced updates from 1,207 to 339. A named
successor lowers only the accumulation minimum to one, allowing all four
devices to realize the estimated batch 16 without underusing accelerators.

The corrected successor ran at effective batch 16 for 600.12 seconds. It made
399 finite updates over 6,448 images, reaching coefficient loss `0.15568` and
full-prefix coefficient loss `0.27102`. This is slightly better per update than
the batch-32 sparse run, but the smaller per-rank expert workload exposes still
worse sparse-kernel and synchronization goodput: only about 14.2 images/s at
steady state. Correcting the batch floor therefore does not recover the dense
reference's 1,207 updates and 19,376 images within the same wallclock.

The strict trajectory remains reconstructive and improves substantially from
five to ten minutes, but it fails the accepted wallclock gate:

| full-rate strict measure | sparse batch 16, 5 min | sparse batch 16, 10 min | accepted dense, 10 min |
|---|---:|---:|---:|
| histogram W1 | 0.06761 | 0.03392 | **0.01997** |
| histogram conditioning | 0.70793 | 0.85529 | **0.91681** |
| target chroma mass recalled | 0.78201 | 0.98403 | **1.00000** |
| spatial correlation | 0.62364 | 0.78707 | **0.90018** |
| SDF/SVG transport | 0.16255 | 0.05497 | **0.02637** |
| raw-boundary transport | 0.07332 | 0.05625 | **0.03172** |
| carrier-sensitive texture transport | 0.07659 | 0.03945 | **0.01613** |
| texture-envelope transport | 0.07319 | 0.03109 | **0.01166** |
| closed texture-region transport | 0.07859 | 0.03007 | **0.00757** |

The rendered evidence matches this ordering. At five minutes, the sparse run
contains obvious block-scale carrier holes and misplaced fine energy. At ten
minutes it has recovered coherent colour and coarse shape, but added marginal
scales do not improve spatial correlation: the 64-position value is `0.79786`
and the 512-position value is `0.78707`. The carrier-tolerant region parser
continues to penalize the misplaced support (`0.02961 -> 0.03007`) while not
mistaking the internal carrier holes themselves for the complete texture
boundary. The residual sparse construction is therefore retained as a valid,
function-preserving capacity ablation, but neither sparse run replaces the
dense signal-first model.

Matched strict metrics and rendered evidence are preserved under
`figures/training_evidence/sit_continuous_haar_morton_512_zero_position_detail_acquisition/residual_sparse_moe4_batch_comparison/`.

## Detail-only capacity placement

The next matched comparison separated learned detail capacity from sparse
launch overhead. Both successors retained the accepted approximation branch,
Morton serialization, loss, optimizer schedule, world size two, effective
batch 16, and ten-minute budget. One added the function-preserving four-expert
top-2 QuACK residual only to detail rows. The other doubled only the ordinary
dense detail MLP width from 2,048 to 4,096.

This branch split fixes the systems confound from the previous sparse run.
Putting QuACK only on details raises steady goodput from about 14.2 images/s
for the world-four sparse run and 23.1 images/s for sparse capacity on both
coefficient types to about 29.1 images/s. The dense-4,096 model sustains about
32.0 images/s, essentially the accepted model's 32.2 images/s. Thus 33.6M
additional dense detail parameters are nearly free at this geometry, while
69.2M sparse-detail parameters cost about 9% of examples.

| terminal measure | accepted dense | detail sparse | detail dense 4,096 |
|---|---:|---:|---:|
| parameters | 102.1M | 171.3M | 135.6M |
| images / 600 seconds | **19,376** | 17,360 | 19,184 |
| finest-band error / null | 0.567 | 0.623 | **0.527** |
| histogram W1 | 0.01997 | 0.01985 | **0.01964** |
| histogram conditioning | 0.91681 | 0.91662 | **0.91689** |
| spatial correlation | **0.90018** | 0.89721 | 0.89759 |
| SDF/SVG transport | **0.02637** | 0.02665 | 0.02658 |
| raw-boundary transport | **0.03172** | 0.03330 | 0.03373 |
| carrier-sensitive texture transport | 0.01613 | 0.01609 | **0.01601** |
| texture-envelope transport | **0.01166** | 0.01223 | 0.01204 |
| closed texture-region transport | **0.00757** | 0.00754 | 0.00763 |

All updates are finite and both successors improve strongly from five to ten
minutes. Dense widening materially reduces the finest coefficient-band error
and slightly improves histogram distance, but it does not improve placement
of that recovered energy: covariance, bulk SDF, boundary, envelope, and the
rate frontier remain fractionally worse than the accepted model. The rendered
evidence is correspondingly almost indistinguishable at full rate. Sparse
detail capacity reaches nearly the same strict result with fewer examples but
does not repay its wallclock cost.

Neither capacity variant replaces the accepted model. The experiment narrows
the active limiter: dense detail FFN compute is not scarce, and lower
coefficient error alone does not yield better field geometry. The next
speedrun axis is the optimizer schedule and then scale serialization/projection
or marginal-loss alignment, rather than adding still more FFN parameters.
Training dynamics and strict evidence are preserved as
`detail_capacity_training.*` and `detail_capacity_comparison/` in the accepted
model's detail-acquisition figure directory.

## Stronger optimizer schedule

Raising the one-cycle peak from `1e-4` to `1.5e-4` also raises the retained
terminal floor from `2e-5` to `3e-5`. Matched ten-minute runs applied that
single optimizer change to both the old 102.1M accepted model and the 135.6M
dense-4,096 detail model. Both remain finite for every update, preserve
effective batch 16, and process essentially the same number of images as the
old reference.

The stronger schedule converts the previously ambiguous capacity result into
a strict aggregate improvement. The widened model processes 19,136 images in
600.01 seconds, reaches finest-band error `0.467` instead of `0.567`, and
improves every primary full-rate image gate:

| full-rate strict measure | old accepted | base at 1.5e-4 | detail 4,096 at 1.5e-4 |
|---|---:|---:|---:|
| histogram W1 | 0.01997 | 0.01842 | **0.01823** |
| histogram conditioning | 0.91681 | 0.92210 | **0.92525** |
| target chroma mass recalled | 1.00000 | 1.00000 | 1.00000 |
| spatial correlation | 0.90018 | 0.90292 | **0.90830** |
| SDF/SVG transport | 0.02637 | **0.02411** | 0.02436 |
| raw-boundary transport | 0.03172 | 0.03180 | **0.03116** |
| carrier-sensitive texture transport | 0.01613 | 0.01453 | **0.01407** |
| texture-envelope transport | 0.01166 | 0.01039 | **0.00994** |
| closed texture-region transport | 0.00757 | 0.00705 | **0.00646** |

The gain is not confined to the terminal 512-position reconstruction. At 64
positions, dense-4,096 improves histogram W1 `0.02094 -> 0.01928`, spatial
correlation `0.89597 -> 0.90114`, and bulk SDF `0.02394 -> 0.02284`. At 128
positions, spatial correlation improves `0.91139 -> 0.91919` and texture-region
transport improves `0.00763 -> 0.00647`. Allblack/unconditional collapse is
zero throughout.

The dense-4,096, `1.5e-4` configuration is accepted as the new aggregate
reference. Its five-minute checkpoint remains materially worse than its final
checkpoint, so the result also demonstrates genuine late wallclock feature
acquisition rather than a favorable initialization artifact. Matched training
dynamics and rendered strict evidence are preserved as `lr15e4_training.*`
and `lr15e4_comparison/` in the detail-acquisition figure directory.

## Wallclock-matched one-cycle length

The accepted run executes about 1,200 optimizer updates in ten minutes, while
its inherited one-cycle schedule reaches the terminal floor at update 1,000.
Two matched successors distinguish a larger step from a schedule whose length
matches measured goodput. The first raises the peak/floor to `2e-4/4e-5` while
retaining 1,000 scheduled updates. The second retains `1.5e-4/3e-5` and stretches
the cosine cycle to 1,200 updates.

The `2e-4` run is finite but overshoots early and fails the aggregate gate. It
finishes with histogram W1 `0.01876`, spatial correlation `0.90744`, boundary
transport `0.03281`, texture-envelope transport `0.01048`, and texture-region
transport `0.00722`. Only bulk SDF (`0.02392`) slightly improves on the former
reference; the other primary measures regress.

Matching the schedule to wallclock throughput yields another strict win:

| full-rate strict measure | cycle 1,000 | peak 2e-4 | cycle 1,200 |
|---|---:|---:|---:|
| histogram W1 | 0.01823 | 0.01876 | **0.01749** |
| histogram conditioning | 0.92525 | 0.92192 | **0.92852** |
| spatial correlation | 0.90830 | 0.90744 | **0.91218** |
| SDF/SVG transport | 0.02436 | 0.02392 | **0.02279** |
| raw-boundary transport | 0.03116 | 0.03281 | **0.03001** |
| carrier-sensitive texture transport | 0.01407 | 0.01446 | **0.01308** |
| texture-envelope transport | 0.00994 | 0.01048 | **0.00906** |
| closed texture-region transport | 0.00646 | 0.00722 | **0.00610** |

The improvement spans the whole rate frontier. Relative to cycle 1,000, the
1,200-update run improves 64-position histogram W1 `0.01928 -> 0.01857`, spatial
correlation `0.90114 -> 0.90454`, and SDF `0.02284 -> 0.02136`. At 128 positions
it reaches histogram W1 `0.01635`, spatial correlation `0.92371`, boundary
transport `0.02998`, and texture-region transport `0.00592`.

The dense-4,096, `1.5e-4`, 1,200-update-cycle configuration is the new accepted
reference. This result is a pure optimizer-time alignment gain: parameters,
data, loss, model calls, effective batch, and approximately 32 images/s are
unchanged. Training dynamics and strict rendered evidence are preserved as
`schedule_extension_training.*` and `schedule_extension_comparison/` in the
detail-acquisition figure directory.

## Peak-rate bracket on the wallclock-aligned cycle

The next matched pair retains the accepted dense-4,096 detail branch and
1,200-update one-cycle schedule while raising only the peak learning rate to
`1.6e-4` and `1.7e-4`. Both runs remain finite for ten minutes at effective
batch 16. The `1.6e-4` run processes 18,784 images in 600.24 seconds; the
`1.7e-4` run processes 19,168 images in 600.49 seconds. The latter therefore
retains the reference calling-path throughput while improving the strict
reconstruction frontier.

| full-rate strict measure | peak 1.5e-4 | peak 1.6e-4 | peak 1.7e-4 |
|---|---:|---:|---:|
| histogram W1 | 0.017487 | 0.017298 | **0.017190** |
| histogram conditioning | **0.928518** | 0.927315 | 0.928492 |
| spatial correlation | 0.912177 | 0.913707 | **0.914918** |
| SDF/SVG transport | 0.022787 | 0.022635 | **0.022193** |
| raw-boundary transport | 0.030013 | 0.030597 | **0.029950** |
| carrier-sensitive texture transport | 0.013082 | 0.013086 | **0.012117** |
| texture-envelope transport | 0.009057 | 0.008682 | **0.007340** |
| closed texture-region transport | 0.006101 | 0.006231 | **0.005997** |

The `1.7e-4` result is not a terminal-rate trade. At 64 continuous latent
positions it improves histogram W1 `0.018565 -> 0.018097`, spatial correlation
`0.904536 -> 0.906580`, SDF transport `0.021361 -> 0.020662`, texture transport
`0.015546 -> 0.014430`, and texture-envelope transport
`0.009829 -> 0.008273`. The same candidate improves the aggregate at 128 and
256 positions as well. Its full-rate histogram-conditioning difference from
the former reference is `-0.000026`, while histogram distance, recalled colour
mass, spatial covariance, bulk geometry, boundary geometry, and all three
texture geometries improve.

The five-minute `1.7e-4` checkpoint remains far behind its terminal checkpoint:
full-rate histogram W1 falls from `0.029002` to `0.017190`, spatial correlation
rises from `0.857637` to `0.914918`, and texture-region transport falls from
`0.015410` to `0.005997` during the second five minutes. This directly
demonstrates useful late wallclock feature acquisition rather than a favorable
terminal minibatch. Rendered evidence retains input-conditioned chroma,
covariance, foreground/background structure, and a visibly tighter internal
texture envelope.

The dense-4,096, `1.7e-4`, 1,200-update-cycle configuration is therefore the new
accepted aggregate reference. Matched dynamics and strict evidence are
preserved as `lr_bracket_training.*` and `lr_bracket_comparison/` in the
detail-acquisition figure directory.

## Morton patch-allocation speedrun

The accepted optimizer and dense-4,096 detail capacity expose patch width as
the next limitation. Four wallclock-matched allocations retain the same data,
loss, model width/depth, BF16 trainable storage, FP32 loss accumulation,
effective batch 16, and ten-minute budget:

| allocation | positions | images / 600 s | terminal band error / null |
|---|---:|---:|---:|
| `64/64/128/256` reference | 512 | 19,168 | `0.216/0.382/0.469` |
| `64/64/256/128` | 512 | 18,800 | `0.212/0.177/0.627` |
| `64/64/128/512` | 768 | 18,400 | `0.249/0.402/0.306` |
| `64/64/256/256` | 640 | 18,464 | `0.201/0.164/0.447` |
| `64/128/256/256` | 704 | 18,240 | `0.052/0.155/0.425` |

The finest-only 768-position split is an important negative result. It lowers
finest coefficient error by about 35% relative to the reference but regresses
the rendered aggregate: full-rate spatial correlation is `0.91599`, texture
transport is `0.01335`, texture-envelope transport is `0.00967`, and
texture-region transport is `0.00678`. Smaller finest patches make the local
linear task easier without teaching the shared model to place that energy.

Reallocating a fixed 512 positions from the finest band to scale 2 does improve
the field. Relative to the former reference, full-rate histogram W1 improves
`0.01719 -> 0.01639`, spatial correlation `0.91492 -> 0.92412`, boundary
transport `0.02995 -> 0.02933`, texture-envelope transport
`0.00734 -> 0.00723`, and texture-region transport `0.00600 -> 0.00565`.
Carrier-sensitive texture transport regresses from `0.01212` to `0.01265`, and
bulk SDF changes from `0.02219` to `0.02236`; this allocation is retained as
the better 512-position concentration point, not as a universal endpoint.

Restoring the original 256 finest positions at 640 total improves bulk SDF to
`0.02192` but gives back the 512-reallocation's envelope/region advantage.
Adding 64 scale-1 positions produces the strongest high-recovery model. Its
complete 704-position output reaches spatial correlation `0.92932`, bulk SDF
`0.02173`, boundary transport `0.02758`, carrier-sensitive texture transport
`0.01224`, and texture-region transport `0.00551`.

The same checkpoint is better when truncated after its first three complete
scales. At 448 continuous positions it reaches:

| strict measure | old 512 reference | new 448-position prefix |
|---|---:|---:|
| histogram W1 | 0.017190 | **0.015794** |
| histogram conditioning | 0.928492 | **0.934406** |
| spatial correlation | 0.914918 | **0.940533** |
| SDF/SVG transport | 0.022193 | **0.021737** |
| raw-boundary transport | 0.029950 | **0.027511** |
| carrier-sensitive texture transport | **0.012117** | 0.012252 |
| texture-envelope transport | **0.007340** | 0.007846 |
| closed texture-region transport | 0.005997 | **0.005431** |

This is simultaneously fewer latent positions and a much stronger
foreground/background, colour, covariance, bulk-shape, boundary, and closed
texture-region reconstruction. The small carrier/envelope deficits remain the
focused marginal-fine-stage problem rather than being hidden in an aggregate
score.

The gain continues late in wallclock time. From five to ten minutes, the
704-model's 448-position spatial correlation rises `0.87980 -> 0.94053`,
histogram W1 falls `0.02512 -> 0.01579`, bulk SDF falls
`0.03537 -> 0.02174`, and texture-region transport falls
`0.01286 -> 0.00543`. The run is finite throughout and sustains approximately
30.6 images/s. The `64/128/256/256` checkpoint at a 448-position deployment
prefix is accepted as the new high-recovery reference; `64/64/256/128` remains
the lower-rate 512-position allocation reference.

Training dynamics and rendered comparisons are preserved as
`patch_geometry_training.*`, `patch_geometry_comparison/`,
`patch_allocation_training.*`, and `patch_allocation_comparison/` in the
detail-acquisition figure directory.

## Mean-normalized finest-scale pressure

Two matched successors retain the accepted `64/128/256/256` allocation and
multiply only the fourth scale's objective by 2 or 4. The four scale weights
are divided by their mean before application, so the ablation changes relative
scale pressure without trivially increasing the average loss multiplier. Raw
prefix, band, moment, and covariance telemetry remain unweighted.

Both runs remain finite and sustain approximately 30.4--30.6 images/s. Neither
improves coefficient learning at ten minutes. The unweighted detail-band
errors are `0.052/0.155/0.425`; 2x finishes at `0.064/0.181/0.443`, and 4x at
`0.091/0.228/0.453`. Larger finest-scale pressure therefore interferes with
the shared detail representation rather than buying a proportionate fourth
band update.

Strict evaluation exposes a narrower Pareto movement at 2x. At the preferred
448-position prefix, carrier-sensitive texture transport improves
`0.012252 -> 0.012174` and closed texture-region transport improves
`0.005431 -> 0.005096`. But histogram W1 regresses
`0.015794 -> 0.017739`, histogram conditioning regresses
`0.934406 -> 0.926841`, and texture-envelope transport regresses
`0.007846 -> 0.008605`. Spatial correlation is nearly tied
(`0.940533 -> 0.939418`). The 4x run regresses broadly.

Uniform finest-scale upweighting is rejected as an aggregate speedrun
intervention. The unweighted 704 model at its 448-position prefix remains the
accepted high-recovery reference. The 2x checkpoint is retained as evidence
that carrier/closed-region detail can be traded against colour and envelope
quality; any follow-up should bracket between 1x and 2x or change gradient
interaction rather than increasing the scalar weight further. Evidence is
preserved as `fine_scale_weight_training.*` and
`fine_scale_weight_comparison/` in the detail-acquisition figure directory.

### Shallow pressure bracket

Matched 1.25x and 1.5x successors locate the useful part of the weighting
interval. Both remain finite for ten minutes at effective batch 16. The 1.25x
run processes 17,952 images at approximately 30.2 images/s; the 1.5x run
processes 18,224 at approximately 30.7 images/s. Their unweighted coefficient
bands do not beat the 1x reference, so acceptance depends on terminal field
geometry rather than the weighted training objective.

At the token-concentrated 448-position prefix:

| strict measure | 1x | 1.25x | 1.5x | 2x |
|---|---:|---:|---:|---:|
| histogram W1 | 0.015794 | 0.015626 | **0.015491** | 0.017739 |
| histogram conditioning | 0.934406 | 0.934416 | **0.936121** | 0.926841 |
| spatial correlation | **0.940533** | 0.939386 | 0.940506 | 0.939418 |
| SDF/SVG transport | 0.021737 | **0.021428** | 0.021659 | 0.021858 |
| raw-boundary transport | 0.027511 | 0.027773 | **0.026953** | 0.027533 |
| carrier texture transport | 0.012252 | **0.011839** | 0.012137 | 0.012174 |
| texture-envelope transport | 0.007846 | **0.006666** | 0.007796 | 0.008605 |
| closed texture-region transport | 0.005431 | **0.005212** | 0.005511 | 0.005096 |

The 1.5x checkpoint is the strongest low-token boundary/color operating point:
six of eight strict measures improve over 1x, spatial correlation differs by
only `0.000027`, and the region penalty is `0.000080`. The 1.25x checkpoint is
the more detail-oriented 448-position Pareto point.

At the complete 704-position output, 1.25x improves histogram W1
`0.016928 -> 0.016513`, spatial correlation `0.929321 -> 0.930935`, bulk SDF
`0.021734 -> 0.021434`, carrier texture `0.012240 -> 0.011835`, envelope
`0.007844 -> 0.006672`, and region transport `0.005511 -> 0.005212`.
Raw-boundary transport alone changes adversely by `0.000134`. Thus the shallow
bracket produces two explicit Pareto references rather than justifying one
scalar weight for every rate: 1.5x for the 448-position deployment prefix and
1.25x for complete-scale detail recovery. The 2x and 4x settings remain
rejected aggregate interventions.

From five to ten minutes, 1.5x at 448 positions improves spatial correlation
`0.88335 -> 0.94051`, histogram W1 `0.02587 -> 0.01549`, bulk SDF
`0.03450 -> 0.02166`, and region transport `0.01374 -> 0.00551`. The 1.25x
trajectory makes an even larger late texture-envelope gain
`0.01851 -> 0.00667`. Neither trajectory is saturated at five minutes, while
the final raw finest-band errors remain approximately `0.447` and `0.436` of
the null. Evidence is preserved as `fine_scale_shallow_bracket_training.*`
and `fine_scale_shallow_bracket_comparison/`.

## Typed attention-output projection ablation

The ADTransformer description assigns independent approximation/detail Q, K,
V, output, normalization, and MLP parameters, but the reproduced module shared
its attention output projection. A named ablation makes that last projection
typed while preserving every other mechanism. Its initialization is exactly
function preserving: one output matrix is initialized, cloned into the two
trainable branches, and the downstream RNG stream is unchanged. Static
comparison finds all 350 common state tensors bit-identical and all 64 cloned
output tensors exactly equal to the corresponding shared tensor. Parameter
count changes from 134,957,344 to 139,159,840 while activated projection FLOPs
remain unchanged.

Two matched ten-minute runs apply the ablation at the 1.25x and 1.5x pressure
points. Both remain finite at effective batch 16 and process 18,048 and 17,792
images respectively. Throughput remains approximately 29.6--30.6 images/s.
Around 4.35 minutes, typed 1.25x briefly improves every raw band relative to
shared 1.25x. Around 7.45 minutes, its finest-band error is `0.4552` versus
`0.4799`, although approximation error has become worse. The mechanism really
does remove one local coefficient-gradient collision.

Strict field evaluation rejects it as a codec speedrun intervention. At the
448-position deployment prefix:

| strict measure | shared 1.25x | typed 1.25x | shared 1.5x | typed 1.5x |
|---|---:|---:|---:|---:|
| histogram W1 | **0.015626** | 0.016777 | **0.015491** | 0.017287 |
| histogram conditioning | **0.934416** | 0.930483 | **0.936121** | 0.929867 |
| spatial correlation | **0.939386** | 0.937487 | **0.940506** | 0.937297 |
| SDF/SVG transport | **0.021428** | 0.022275 | **0.021659** | 0.022099 |
| raw-boundary transport | **0.027773** | 0.028156 | **0.026953** | 0.027923 |
| carrier texture transport | **0.011839** | 0.012330 | **0.012137** | 0.012565 |
| texture-envelope transport | **0.006666** | 0.008307 | **0.007796** | 0.008733 |
| closed texture-region transport | **0.005212** | 0.005736 | 0.005511 | **0.005310** |

Metric-v8 adaptive texture-partition transport is `0.005611` for typed 1.25x
and `0.006140` for typed 1.5x, qualifying the isolated fixed-region improvement
in the latter: broader coarse support is worse. At the complete 704-position
output, typed 1.25x likewise regresses histogram W1 `0.016513 -> 0.017768`,
spatial correlation `0.930935 -> 0.927966`, bulk SDF
`0.021434 -> 0.022283`, and texture envelope `0.006672 -> 0.008335`.

Independent output matrices accelerate some coefficient-local descent but
damage the shared cross-scale spatial organization that makes those
coefficients render correctly. The configuration remains available as a
rejected, exact ablation; shared output remains the accepted architecture.
Evidence is preserved as `typed_attention_output_training.*` and
`typed_attention_output_comparison/`.

## Residual sparse-FFN low-precision bracket

DFT's runnable SM120 low-precision training path is scaled E4M3 FP8 with
static refreshed weight shadows. The Four-Over-Six lifecycle and backward
machinery exist upstream, but the exact variable-length grouped A4W4 SM120
forward provider does not; this study does not relabel a different kernel as
that provider. The SIT trainer now prepares static scaled-FP8 shadows before
compiled execution and refreshes them immediately after every FP32-master
AdamW update.

Three matched ten-minute residual sparse-FFN runs remain finite. A 704-wide
expert run processes 15,296 images; a 512-wide run processes 15,984 images;
and a 512-wide run whose residual branch construction preserves the dense
backbone's RNG stream processes 15,696 images. Their full-rate histogram W1 is
respectively `0.019821`, `0.018147`, and `0.018454`; spatial correlation is
`0.917927`, `0.919497`, and `0.913886`; SDF transport is `0.024249`,
`0.023405`, and `0.024623`; and adaptive texture-partition transport is
`0.006832`, `0.006398`, and `0.007576`.

All three regress the shared dense 1.25x reference in both wallclock
throughput and terminal field geometry. Residual sparse capacity is therefore
rejected at this scale. The exact low-precision lifecycle integration remains
available for a future scaling study; it is not admitted into the reference.

## Finest-patch split and RNG-neutral wallclock continuation

Splitting only the finest band's 256 positions into 512 positions changes the
allocation from `64/128/256/256` to `64/128/256/512`, reducing each finest
patch width while retaining the coefficient document, model width/depth,
loss, effective batch 16, and ten-minute budget. The first schedule-matched
run processes 17,104 images at approximately 28.5 images/s and continues to
improve well after five minutes. At the full 960-position rate, five-to-ten
minute strict evaluation changes as follows:

| strict measure | 5 minutes | 10 minutes |
|---|---:|---:|
| histogram W1 | 0.033194 | **0.017108** |
| histogram conditioning | 0.855338 | **0.929352** |
| spatial correlation | 0.844869 | **0.923956** |
| SDF/SVG transport | 0.044028 | **0.022528** |
| boundary transport | 0.045514 | **0.030009** |
| carrier texture transport | 0.028882 | **0.013747** |
| texture-envelope transport | 0.024127 | **0.009386** |
| adaptive texture-partition transport | 0.023122 | **0.006108** |

Thus the second five minutes acquire real chroma, covariance, geometry, and
texture rather than merely lowering a coefficient statistic. Median training
loss and all detail-band errors still have negative wallclock derivatives at
ten minutes; the run is not globally plateaued.

The first comparison nevertheless contained an initialization confound.
Zero-position tables were constructed by randomly initializing an embedding
and subsequently zeroing it. Changing the sequence length therefore consumed
a different number of random draws and changed every downstream backbone
weight. Zero-position tables are now constructed directly from a supplied
zero tensor, consuming no RNG. The resulting 704- and 960-position runs share
the same downstream initialization and isolate patch granularity.

The RNG-neutral 704 control processes 18,304 images in 600.41 seconds
(`30.48` images/s); the RNG-neutral 960 candidate processes 17,200 images in
600.23 seconds (`28.69` images/s). Both remain finite. The candidate lowers
the last-batch finest-band relative error from `0.4370` to `0.2772`, but strict
rendered geometry does not inherit that coefficient advantage at ten minutes:

| strict full-rate measure | 704 / fine-256 | 960 / fine-512 |
|---|---:|---:|
| histogram W1 | 0.018124 | **0.017680** |
| histogram conditioning | 0.924577 | **0.926456** |
| spatial correlation | **0.926795** | 0.925919 |
| SDF/SVG transport | **0.021966** | 0.022424 |
| boundary transport | **0.027975** | 0.028879 |
| carrier texture transport | **0.011916** | 0.013492 |
| texture-envelope transport | **0.006902** | 0.009337 |
| closed texture-region transport | **0.005494** | 0.006308 |
| adaptive texture-partition transport | **0.006827** | 0.007398 |

At five minutes, the fine-512 candidate is already better on histogram,
bulk-SDF, boundary, carrier-texture, envelope, region, and partition metrics,
while losing only spatial correlation. It therefore accelerates early local
fitting. By ten minutes, the faster 704 control catches and overtakes it on
all spatial and geometry metrics.

The more fundamental result is common to both allocations: adding the fourth
complete scale does not yet produce a positive rendered residual. For the
704 control, the 448-position prefix has histogram W1 `0.017083` and spatial
correlation `0.938325`, while the 704-position output changes them adversely
to `0.018124` and `0.926795`. For the 960 candidate, the corresponding values
change from `0.016961` and `0.933860` at 448 positions to `0.017680` and
`0.925919` at 960 positions. The SDF and texture measures are nearly unchanged
or slightly worse as well.

Finer patchification is therefore retained only as an early-training Pareto
ablation. It is not admitted as the reference. The next objective intervention
must make the fourth-scale decoded field a positive residual over the
third-scale reconstruction; further scalar upweighting or patch splitting has
already shown that easier coefficient fitting is not sufficient. Matched
training dynamics, five/ten-minute render comparisons, learned inference
checkpoints, and strict figures are preserved in the two `rngneutral` evidence
directories and `rngneutral_fine256_704_vs_fine512_960/`.

## Native-detail evaluation and false-support writes

The preceding geometry pass resized every target and reconstruction to a
longest side of 128. For native 512-square sources, the finest Haar band lives
on a 256-square coefficient lattice; box reduction to 128 therefore averages
away a large part of the very residual under study. The selective metric-v9
pass evaluates only the 448-position prefix and complete output, four views,
one representative field from every geometry family, and the required
wrong-image null at longest side 512. This reduces terminal SDF/transport work
without changing codec execution.

At native detail resolution, the fourth scale has a real but narrow positive
effect. Finer patchification increasingly improves closed texture-region and
adaptive texture-partition geometry. It nevertheless damages bulk SDF,
spatial correlation, and signed texture structure:

| run | rate | bulk SDF | carrier texture | closed region | adaptive partition | texture structure |
|---|---:|---:|---:|---:|---:|---:|
| fine-256, 10 min | 448 | 0.04723 | 0.03562 | 0.01768 | 0.00618 | 0.04807 |
| fine-256, 10 min | 704 | 0.06018 | 0.03922 | 0.01860 | **0.00556** | 0.09788 |
| fine-512, 10 min | 448 | 0.05134 | **0.03624** | 0.01686 | 0.00576 | 0.04881 |
| fine-512, 10 min | 960 | 0.06300 | 0.03702 | **0.01528** | **0.00458** | 0.09324 |
| fine-1024, 10 min | 448 | **0.05238** | 0.03772 | 0.01768 | 0.00514 | **0.05365** |
| fine-1024, 10 min | 1472 | 0.06264 | **0.03756** | **0.01516** | **0.00440** | 0.08870 |

Twenty minutes continues improving both prefix and complete outputs but does
not reverse the sign of the trade. Fine-512 changes from 448 to 960 positions
by `0.03753 -> 0.05006` in bulk SDF, `0.02715 -> 0.02849` in carrier texture,
`0.01231 -> 0.01218` in closed region, `0.00510 -> 0.00390` in adaptive
partition, and `0.03763 -> 0.08533` in texture structure. Patch granularity
therefore accelerates target-band coefficient fitting and support occupancy;
training time alone does not stop the same band from writing organized energy
where the target has negligible support.

The active epsilon-conditioned band objective explains the asymmetry. Its
relative and marginal terms multiply error by a detached target-live gate.
They reward recovery inside epsilon support but supply no corresponding
relative-error gradient on the complement. The global prefix Charbonnier term
does see those coordinates, but its pressure is diluted across the entire
coefficient document. A high-dimensional fine band can consequently improve
live coefficients while emitting enough coherent false-support energy to harm
field geometry.

The named support-preserving ablation adds the complementary loss

```text
inactive = 1 - sigmoid((abs(target) - epsilon) / temperature)
leakage  = sum(inactive * prediction²)
null     = document_rms² * sum(inactive)
value    = leakage / null
```

at every configured epsilon and scale. Its detached backward surrogate is
`sqrt(2) * leakage / sqrt(null + stopgrad(leakage))`, bounding output-gradient
norm by `2 sqrt(2)` even during a large early excursion. Zero prediction has
zero leakage gradient; live recovery remains governed by the accepted
energy-balanced objective. Weights `0.125` and `0.25` bracket the new term
against the existing marginal and band-relative weights without changing the
model, data order, initialization, scale allocation, optimizer, or wallclock
budget.
## Finest-band false-support bracket

The first bounded inactive-support ablation applied its penalty to all four
scales.  At matched 170-second wallclock, this delayed finest-band acquisition
substantially while spending most of its new objective on the already-working
approximation band.  Those runs are preserved as the `supportleak125` and
`supportleak25` executed variants, but they are not candidates for continuation.

The successor bracket leaves the accepted objective exactly unchanged on the
first three scales and applies inactive-support pressure only to the finest
residual.  Weights 1 and 4 bracket an output-gradient contribution of roughly
one eighth to one half of the existing live-band term near initialization.  In
particular, a zero fine prediction still receives zero leakage gradient; the
term activates only as the model writes energy into target-inactive fine
coordinates.

The weight-1 and weight-4 bracket was itself rejected at the 170-second gate.
The matched baseline's finest-band relative error was `0.498`, versus `0.781`
at weight 1 and `1.635` at weight 4; the latter also reached gradient norm
`233`.  The bounded output derivative does not isolate shared decoder
parameters from objective conflict.  The next bracket therefore uses the
original mild weights `0.125` and `0.25`, but preserves the corrected
finest-band-only scope.

### Five- and ten-minute result

The mild bracket also fails the end-to-end gate.  Every run remained
input-conditioned (`allblack_or_unconditional_collapse_fraction = 0`), but the
new term did not improve the complete finest prefix over the unchanged
fine-1024 control.

At five minutes, weight `0.25` improved histogram W1 (`0.02807` versus
`0.03009`) and texture-structure transport (`0.16299` versus `0.16500`), but
worsened spatial correlation (`0.84912` versus `0.85067`), foreground SDF
transport (`0.08652` versus `0.08223`), and texture-partition transport
(`0.02015` versus `0.01296`).  Weight `0.125` was worse on all structural
measures despite histogram W1 `0.02713`.

By ten minutes the unchanged control was strictly better on the published
complete-prefix row:

| metric | control | leakage 0.125 | leakage 0.25 |
|---|---:|---:|---:|
| color histogram W1 | **0.01686** | 0.01803 | 0.01898 |
| spatial correlation | **0.92784** | 0.92249 | 0.92730 |
| foreground SDF transport | **0.06264** | 0.06474 | 0.06406 |
| texture carrier transport | **0.03756** | 0.03964 | 0.03893 |
| texture envelope transport | **0.01788** | 0.01835 | 0.01800 |
| texture region transport | **0.01516** | 0.01649 | 0.01638 |
| texture partition transport | **0.00440** | 0.00468 | 0.00464 |
| texture structure transport | **0.08870** | 0.09581 | 0.09597 |

The inactive-support objective is therefore rejected rather than admitted to
the control.  Its source and executed configurations remain available as
negative evidence.  Compact five- and ten-minute inference checkpoints,
telemetry, and native 512-side evidence have been synchronized off the
ephemeral workers.
