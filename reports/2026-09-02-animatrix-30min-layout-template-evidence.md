# Animatrix 30-minute layout-template evidence

## Provenance and retained mapping

The H200 training and evaluation ran from the clean pushed source revision
`6bc499ce51de3f638662aca6417f429a14b0cf6b` using
`configs/sit_haar_animatrix_raster_production_autoembedding_30min_h200_nkcut2_20260902_layout_templates.json`.
The configured local mappings are:

- `runs/sit_haar_animatrix_raster_production_autoembedding_30min_h200_nkcut2_20260902_layout_templates/`
- `figures/training_evidence/sit_haar_animatrix_raster_production_autoembedding_30min_h200_nkcut2_20260902_layout_templates/`

The three checkpoints cover step 0, step 16 at 10,240 documents and 919.434
training seconds, and step 32 at 20,480 documents and 1,829.790 training
seconds. The final training telemetry reports 11.235 documents/second, loss
`0.0764410`, and task-coefficient MSE `3.763033`. The process exited zero after
30:37.17 wall time with 2,369,972 KiB maximum CPU RSS.

The sampled total GPU allocation peaked at 50,054 MiB with 28,709 MiB resident
before launch, or about 21,345 MiB incremental allocation. The historical
`9f10dea6` preparation path peaked at 141,340 MiB under the same 28,709 MiB
background, or about 112,631 MiB incremental allocation. Its retained complete
run delivered 1.727 documents/second. The immutable-template path therefore
reduced observed incremental GPU peak by about 81% and increased sustained
document throughput by about 6.5 times without changing 320/640 batch sizes,
source sampling, or the coefficient PDF/budget policy.

## Complete evaluation relation

The evaluation-series manifest is complete. Each of initial, middle, and final
contains exactly eight source targets, eight reconstructions, eight false-color
difference images, and eight per-image RGB histogram figures. The represented
source identities are exactly `[0, 144, 288, 432, 576, 720, 864, 1008]`, giving
96 checkpoint presentation images plus the aggregate trajectory figures.

Aggregate initial / middle / final metrics are:

| metric, lower is better | initial | middle | final |
| --- | ---: | ---: | ---: |
| coefficient MSE | 0.129432 | 0.017080 | 0.013534 |
| error after inverse-Haar synthesis MSE | 0.128700 | 0.016220 | 0.012664 |
| spatial correlation error | 0.874600 | 0.192373 | 0.166133 |
| gradient cosine error | 0.998897 | 0.969245 | 0.959623 |
| RGB histogram W1 | 0.247248 | 0.084888 | 0.053382 |
| RGB histogram KL | 11.368427 | 6.710016 | 0.903243 |
| chroma histogram KL | 11.520765 | 13.793800 | 12.635160 |
| coefficient-component histogram KL | 5.620023 | 0.144177 | 0.118126 |

## Visual verdict

All eight target/reconstruction pairs were inspected at initial, middle, and
final. The initial outputs are nearly black. By the middle checkpoint, broad
luminance regions and large silhouettes are visible. The final outputs improve
broad scene geometry and brightness further: identities 720 and 1008 have
clearly recognizable large figures and partitions; 144, 288, 576, and 864
retain recognizable large-scale layout; 432 remains an amorphous coarse field;
and identity 0 locates vertical activity but does not reproduce readable green
glyph forms.

This is visible coarse-scale resemblance, not successful full image
autoencoding. Every final reconstruction remains blocky and substantially
desaturated, fine edges and textures are missing, gradient cosine error remains
near one, and final chroma KL is worse than initialization. The improved RGB
histogram and spatial-correlation metrics do not override those visible
failures.
