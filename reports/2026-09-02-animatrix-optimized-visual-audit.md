# Optimized Animatrix visual audit

## Decision

The optimized run demonstrates learned coarse luminance layout, but it does
not meet the image-autoencoding visual-resemblance criterion.  Two of eight
final presentations have clearly recognizable large silhouettes, four have
partial broad-layout correspondence, and two retain no recognizable subject
detail.  All eight remain blocky and substantially desaturated.  The measured
gradient error stays near one and the aggregate chroma divergence worsens.

This decision was made after viewing every source target and every initial,
middle, and final reconstruction, not from the aggregate metric trajectory.

## Provenance

The three checkpoint payloads identify exact runtime source revision
`0d163ee7058568e6ea4f4f784a2ff02ba07f48a4`.  The runtime used
`configs/sit_haar_animatrix_raster_production_autoembedding_10min_h200_nkcut2_20260902_r2.json`
and its original runtime run name ended in `_r2`.  The distinct retained copy
is:

- `runs/sit_haar_animatrix_raster_production_autoembedding_layout_templates_0d163ee7/`
- `figures/training_evidence/sit_haar_animatrix_raster_production_autoembedding_layout_templates_0d163ee7/`

`evidence_retention_mapping.json` preserves both namespaces, checkpoint
digests, and full old-versus-optimized final reconstruction digests.  Every one
of the eight optimized final reconstruction digests differs from the earlier
two-update baseline.

## Execution and aggregate trajectory

The checkpoints cover step 0 / 0 documents, step 6 / 3,840 documents at
336.379 training seconds, and step 11 / 7,040 documents at 611.220 training
seconds.  The retained training relation contains all 11 optimizer updates.

| metric (lower is better) | initial | middle | final |
| --- | ---: | ---: | ---: |
| coefficient MSE | 0.129433 | 0.074177 | 0.038698 |
| error after inverse Haar synthesis MSE | 0.128700 | 0.073374 | 0.037856 |
| spatial correlation error | 0.874600 | 0.201255 | 0.197155 |
| gradient cosine error | 0.998897 | 0.971784 | 0.970542 |
| RGB histogram W1 | 0.247248 | 0.185272 | 0.129945 |
| RGB histogram KL | 11.368427 | 9.102431 | 8.341585 |
| chroma histogram KL | 11.520765 | 11.914529 | 13.577784 |

The MSE and spatial-correlation reductions agree with the visible emergence
of coarse blocks.  They do not establish recovered edge geometry.  A gradient
cosine error of 0.970542 is still near the unaligned value of one, and chroma
divergence becomes materially worse.

## Per-image audit

The metric triplets below are initial / middle / final.

| identity | visual result at final | spatial correlation error | gradient cosine error | RGB W1 | chroma KL |
| ---: | --- | --- | --- | --- | --- |
| 0 | Fail. Broad vertical occupancy emerges, but the green glyph columns remain an unrecognizable dark grid. | 1.0117 / 0.5163 / 0.5112 | 0.9984 / 0.9702 / 0.9689 | 0.0116 / 0.0251 / 0.0434 | 1.0288 / 1.1680 / 8.8794 |
| 144 | Partial. The bright table plane and crowd mass align, but people, faces, and objects are absent. | 0.7961 / 0.0669 / 0.0652 | 0.9800 / 0.9544 / 0.9549 | 0.4217 / 0.3132 / 0.2041 | 15.9130 / 15.9170 / 15.9154 |
| 288 | Partial. The central terminal light is located correctly; the room and figure are not reconstructed. | 0.9138 / 0.1064 / 0.1015 | 0.9983 / 0.9714 / 0.9700 | 0.0714 / 0.0460 / 0.0387 | 12.4249 / 13.6409 / 15.6193 |
| 432 | Fail. The insect and its red/green composition collapse to an amorphous gray luminance field. | 0.8900 / 0.1965 / 0.1909 | 1.0021 / 0.9819 / 0.9808 | 0.4054 / 0.2990 / 0.1929 | 14.2124 / 14.1250 / 14.2065 |
| 576 | Partial. Wall-panel and central-mass placement is faintly present, but the samurai and weapons are not recognizable. | 0.9377 / 0.2977 / 0.2913 | 0.9942 / 0.9688 / 0.9679 | 0.0564 / 0.0484 / 0.0504 | 5.0525 / 5.7098 / 8.9180 |
| 720 | Strongest coarse success. The principal running/fighting silhouettes and ground split are recognizable, but edges and green palette are not recovered. | 0.7731 / 0.1776 / 0.1759 | 0.9889 / 0.9495 / 0.9492 | 0.5040 / 0.3833 / 0.2705 | 14.4724 / 14.5380 / 14.5450 |
| 864 | Partial. The large vertical panel boundary is aligned, but the color planes and fine boundaries are absent. | 0.9187 / 0.1355 / 0.1289 | 1.0276 / 0.9776 / 0.9723 | 0.2405 / 0.1701 / 0.0996 | 16.7736 / 16.7595 / 16.7613 |
| 1008 | Strong coarse success. The seated figure, chairs, central standing figure, and room partitions are recognizable as large masses; texture and color remain absent. | 0.7557 / 0.1131 / 0.1123 | 1.0016 / 1.0004 / 1.0003 | 0.2668 / 0.1973 / 0.1400 | 12.2886 / 13.4580 / 13.7773 |

The RGB-histogram figures corroborate this mixed result.  Seven identities
move toward their target in RGB W1, while identity 0 worsens monotonically
because its initially black reconstruction is already close to the
black-dominated target histogram.  RGB KL is non-monotone for identities 0,
288, and 576.  Chroma is flat or worse for every identity.  Histogram agreement
therefore cannot override the missing spatial detail.

## Artifact and figure audit

The retained physical payload is complete for this configured single-source
raster diagnostic:

- three checkpoints and one 11-row training telemetry relation;
- initial, middle, and final aggregate and member evaluation JSON;
- at each checkpoint, eight targets, eight reconstructions, eight false-color
  differences, and eight per-image RGB histograms (96 presentation images);
- five aggregate figures covering training, MSE, spatial/gradient, color, and
  coefficient histogram trajectories;
- identical target-image digests across all three checkpoints for each source
  identity;
- requested and published representative identities both exactly
  `[0, 144, 288, 432, 576, 720, 864, 1008]` at every checkpoint.

The aggregate spatial and color figures are technically complete but their
long metric labels visibly overlap.  This is a figure-readability defect, not
missing metric data; the JSON retains every population value.

The retained evidence initially copied 115 distinct artifact/checkpoint path
references into the earlier `_r2` baseline namespace.  Because all eight final
reconstruction hashes differ between the two runs, those references could have
silently displayed baseline images.  The retained JSON paths now point to the
`layout_templates_0d163ee7` directories, while
`evidence_retention_mapping.json` separately records the immutable original
runtime namespace and configuration.

OCR is not configured for this immutable-raster-source diagnostic.  Its
absence is not a missing artifact for this run, and this run supplies no
evidence about TinyStories or text-shape autoencoding.
