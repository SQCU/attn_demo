# Natural-image chirplet descriptions: first measured codec result

Subsequent [implementation audit and measured repairs](2026-09-30-chirplet-implementation-audit.md)
remove the dense initializer solve and bit-plane packing, and repeat the
natural-frame quality measurement. The original results below retain their
executed source revision and evidence.

On 16 uniformly sampled, non-monochrome 1080p frames from the six local
Ghost in the Shell episode files, **128 learned chirplets with 8-bit finite
scalar quantization approximately match 32-pixel mean-patch reconstruction
error using 2.78× fewer serialized bytes and 2.99× fewer scalar symbols**.
With 256 chirplets, mean error falls 17.7% below that comparator while
serialized bytes fall 30.7%; error improves on 15 of 16 frames.

These are measured source-description results, before sequence modeling.
Analysis optimizes each image's parameters through analytic synthesis.
Every reconstruction comes from a persisted, finite description; there is
no pretrained encoder, atom dictionary, or neural decoder. The experiment
establishes a useful coarse image representation on this sample, rather
than an amortized encoder or a general image-compression frontier.

## Evidence and implementation

- [Complete per-frame measurements](../figures/training_evidence/ghost_still_chirplet_codec_20260929/codec_measurements.json),
  [population summaries and paired differences](../runs/ghost_still_chirplet_codec_20260929/population_summary.json).
- [Source sampler](../tools/sample_media_stills.py),
  [rank-generic parametric analysis/synthesis](../src/data/parametric_chirplet_codec.py),
  [measurement and figure runner](../tools/measure_parametric_chirplet_codec.py).
  Coefficient operations are exported through [the shared header](../src/data/header.py).
- [Run configuration](../configs/ghost_still_chirplet_codec_20260929.json),
  [analysis defaults](../configs/analysis/parametric_chirplet_codec.json),
  [effective configuration](../runs/ghost_still_chirplet_codec_20260929/effective_configuration.json).
- [Sampling provenance](../runs/ghost_still_chirplet_codec_20260929/source_manifest.json),
  [immutable dataset descriptor](../runs/ghost_still_chirplet_codec_20260929/dataset_descriptor.json),
  [runtime invocation](../runs/ghost_still_chirplet_codec_20260929/chirplet_codec_20260929_invocation.json),
  [workload log](../runs/ghost_still_chirplet_codec_20260929/chirplet_codec_20260929.log),
  [artifact manifest](../runs/ghost_still_chirplet_codec_20260929/artifact_manifest.json),
  [local retention receipt](../runs/ghost_still_chirplet_codec_20260929/local_retention_receipt.json).

The measured implementation is committed revision
`f22652f359040cb3094ce6d9a1aa2d569cae7795`. Native frames are retained outside
the checkout at `/Users/mdot/datasets/ghost_in_the_shell_stills_20260929`;
the byte-preserving catalog replica is at
`/Users/mdot/datasets/ghost_in_the_shell_stills_20260929_replica`.
Its identity is `ghost_in_the_shell_native_stills_20260929_v1` and digest is
`37177136704b9592d8739b20a52220da4d7577a74a9500c9ee680c31bc502ae2`.

## Sampling and measurement law

The acquisition pool is the six `S01E01`–`S01E06` files in
`/Users/mdot/dox/dl`. Their exact filenames, SHA-256 hashes, stream sizes,
frame rates, packet counts, selected ordinals, and actual decoded timestamps
are recorded in the source manifest. The sampler draws without replacement
from the concatenated episode packet/frame ordinal population under its
declared constant-frame-rate law, using seed `20260929`. Episode probability
is proportional to its frame count.

Eligibility is measured on a 256×144 BOX-resampled probe: mean spatial RGB
standard deviation must be at least `0.025`, and mean per-pixel RGB
max-minus-min must be at least `0.02`, on amplitudes in `[0,1]`. All first
16 draws pass; the sample contains frames from all six files. The retained
RGB PNGs are native 1920×1080 frames, without cropping or resizing.

The existing binary dataset service delivers the immutable PNG payloads.
Analysis uses a declared **108×192 area-average view of the whole frame**.
Evaluation synthesizes directly at all native pixel-centre coordinates and
compares with decoded native uint8 RGB divided by 255. The reported metric
is **RGB amplitude MSE after chirplet synthesis and normalized auxiliary-time
integration**, averaged equally across frames. The scalar-code chart also
has a separate normalized parameter-quantization MSE. Chirplets here are
nonorthogonal; acquisition MSE is not a Parseval coefficient error.

Metrics use unclipped reconstructions. Only displayed figures clip to
`[0,1]`. The contact sheet displays the analysis-sized source view and
small-coordinate chirplet renders; patch displays are area-averaged from
their native reconstructions. All tabulated errors are native-resolution
measurements. The table's PSNR is the mean of per-frame PSNR, not PSNR
computed from the population mean MSE.

## One all-axis chirplet family and a finite description

For spatial coordinates `s`, atom `j` uses a Gaussian envelope and a complex
linear/quadratic phase:

$$
\psi_j(s)=\exp[-\tfrac12\|L_jD_j^{-1}(s-\mu_j)\|^2]
\exp\{2\pi i[f_j^T(s-\mu_j)+\tfrac12(s-\mu_j)^TC_j(s-\mu_j)]\},
\qquad I'(s)=\operatorname{Re}\sum_j a_j\psi_j(s).
$$

`L` is unit lower triangular, `D` contains positive scales, and `C` is
symmetric. Every spatial axis participates in this chirplet family.
Complex channel amplitudes provide phase and colour values. For support
rank `R` and `C` value lanes, the chart has `3R + R² + 2C` scalar fields
per atom. Rank two with three colour lanes therefore has **16 fields**:

| Field | Scalars per atom |
| --- | ---: |
| Centre | 2 |
| Log scale | 2 |
| Envelope shear | 1 |
| Linear frequency | 2 |
| Symmetric quadratic phase | 3 |
| Real and imaginary channel amplitudes | 6 |

The parameter chart bounds are persisted. Each image starts from random
atom locations, small nonzero phase parameters, and a least-squares
amplitude initialization. Adam learns all fields through the analytic
renderer: 500 continuous steps followed by 150 hard 8-bit quantized-forward
steps with straight-through derivatives, sampling 2,048 analysis coordinates
per step. The support budgets are 64, 128, and 256 atoms. These are bounded
per-image descriptions; this run does not learn a support-selection policy.

The 8-bit scalar alphabet has 256 levels. A whole atom is a **16-symbol
record**, and its ordinal follows the learned slot order. Locations are
neither raster-sorted nor time-sorted. Scalar alphabet size, record count,
and scalar-symbol count are distinct quantities; a 128-atom image is not
claimed to be 128 IDs from a 256-entry whole-atom vocabulary. A future
typed vocabulary can namespace fields without changing this parameter
decoder.

`CHP1` descriptions contain rank, value-lane count, precision, atom count,
native extents, auxiliary-time width, displayed time, chart bounds, and the
bit-packed scalar codes. For these images, metadata costs **156 bytes**;
8-bit total cost is `156 + 16K` bytes. There is no entropy coding or shared
metadata deduction. The runner rereads each description from disk before
decoding parameters and measuring synthesis. For example, the measured
[frame 000, 128-atom description](../runs/ghost_still_chirplet_codec_20260929/frame_000_atoms_128_fsq_8.chp)
contains all required image reconstruction operands:

```python
from pathlib import Path
from src.data.header import (
    decode_chirplet_description,
    normalized_chirplet_coordinates,
    evaluate_parametric_chirplets,
)

description = decode_chirplet_description(
    Path("runs/ghost_still_chirplet_codec_20260929/"
         "frame_000_atoms_128_fsq_8.chp").read_bytes(), device="cuda:0"
)
coordinates = normalized_chirplet_coordinates(
    description.extents, device="cuda:0"
)
image = evaluate_parametric_chirplets(
    coordinates, description.parameters, description.chart
).reshape(*description.extents, description.chart.channels)
```

Evaluation spans at most 4,096 coordinates per atom evaluation; it does not
materialize the complete atom-by-native-pixel dictionary. Initial, middle,
and final fitted parameters and learning histories are also retained in
48 local analysis checkpoint files.

## Measured rate and fidelity

The comparator stores three uint8 mean amplitudes per square raster cell,
plus a 16-byte header, and reconstructs a cell-constant field. Boundary
cells retain their actual available pixels. This is an explicit coarse
patch comparator with the same 256-level scalar alphabet as 8-bit FSQ.
It is not a learned image tokenizer, JPEG, or a neural attention projection.

| Description | Complete bytes | Scalar symbols | Mean native MSE | Mean PSNR, dB |
| --- | ---: | ---: | ---: | ---: |
| Mean patches, side 128 | 421 | 405 | 0.009689 | 20.990 |
| Mean patches, side 64 | 1,546 | 1,530 | 0.006385 | 22.938 |
| Mean patches, side 32 | 6,136 | 6,120 | 0.004073 | 25.063 |
| Mean patches, side 16 | 24,496 | 24,480 | 0.002651 | 27.342 |
| 64 chirplets, FSQ 8 | 1,180 | 1,024 | 0.005095 | 23.971 |
| 128 chirplets, FSQ 8 | 2,204 | 2,048 | 0.004042 | 25.146 |
| 256 chirplets, FSQ 8 | 4,252 | 4,096 | 0.003352 | 26.122 |
| 64 chirplets, FSQ 12 | 1,692 | 1,024 | 0.005035 | 24.047 |
| 128 chirplets, FSQ 12 | 3,228 | 2,048 | 0.003976 | 25.249 |
| 256 chirplets, FSQ 12 | 6,300 | 4,096 | 0.003234 | 26.445 |
| 64 chirplets, FSQ 8 + residual FSQ 4 | 1,692 | 2,048 | 0.005039 | 24.043 |
| 128 chirplets, FSQ 8 + residual FSQ 4 | 3,228 | 4,096 | 0.003978 | 25.246 |
| 256 chirplets, FSQ 8 + residual FSQ 4 | 6,300 | 8,192 | 0.003239 | 26.439 |

![Serialized rate and native synthesis error](../figures/training_evidence/ghost_still_chirplet_codec_20260929/rate_fidelity.png)

At 128 atoms, the paired mean MSE change against side-32 patches is
`−0.0000312`, with a sample standard error of `0.0000858`; error improves
on 9 of 16 frames. **Approximately matched aggregate fidelity** is the
appropriate description. Its useful result is the rate reduction, rather
than an established fidelity improvement.

At 256 atoms, that paired change is `−0.0007213`, with sample standard
error `0.0001340`; 15 of 16 frames improve. At 64 atoms versus side-64
patches, mean MSE falls 20.2%, bytes fall 23.7%, scalar symbols fall 33.1%,
and 15 of 16 frames improve. The summaries retain every paired difference
and the per-frame error range. These 16 frames establish an empirical
advantage over the declared coarse patch comparator on this corpus.
They do not estimate a broad photographic or multimodal population.

Single-stage 12-bit FSQ and two-stage 8+4 residual **scalar** FSQ have equal
stored byte costs and nearly identical fidelity here. Residual scalar FSQ
doubles the number of description digits; it is not learned residual
vector quantization. The former has 4,096 levels per scalar; the latter
uses 256 base levels and 16 residual levels. All three precision variants
are evaluated from the same fitted parameters at each atom budget, after
the 8-bit quantized-forward optimization stage. This compares post-fit
precision, rather than separate precision-specific training campaigns.
Consequently this result supplies no reason to add a learned RVQ bank for
the first coarse image demonstration.

The reconstructions preserve large structures, colour regions, and some
oriented boundaries. Fine writing, texture, and sharp detail remain visibly
lost. The corpus is human-media animation, rather than fields generated
by the chirplet renderer itself.

![All sampled source frames and coarse reconstructions](../figures/training_evidence/ghost_still_chirplet_codec_20260929/natural_image_reconstructions.png)

## Still images as an auxiliary-time limit

Lift each spatial atom into the separable chirplet

$$
\chi_j(s,u)=\psi_j(s)\rho_\sigma(u),\qquad
\rho_\sigma(u)=\frac{e^{-u^2/(2\sigma^2)}}{\sqrt{2\pi}\sigma},\qquad
I'(s;\tau_0)=\operatorname{Re}\sum_j a_j\int_{\mathbb R}\chi_j(s,u)\,du.
$$

The auxiliary temporal envelope is Gaussian with zero temporal chirp;
the spatial phase remains complex. Its unit-mass integral recovers the
spatial image, and the result is assigned to one displayed time `tau_0`.
Narrowing `sigma` approaches a temporal point mass in the distributional
sense. It does not make the atom serialization order a physical clock.

The retained numerical demonstration integrates over `u ∈ [−2,2]` at
8,193 samples for `sigma = 0.25, 0.125, 0.0625`. Integral masses are
`0.9999999999999988`, `1.0000000000000002`, and `1.0`; maximum change in
the displayed reconstruction is at most `1.21e−15`.
[The numerical values are retained](../figures/training_evidence/ghost_still_chirplet_codec_20260929/still_image_time_limit.json).
This construction integrates a separable auxiliary coordinate; a moving
scene's exposure integral would require a different declared functional.

![Auxiliary-time width sweep with identical integrated images](../figures/training_evidence/ghost_still_chirplet_codec_20260929/still_image_time_limit.png)

![Atom locations in their stored, non-raster order](../figures/training_evidence/ghost_still_chirplet_codec_20260929/nonmonotone_atom_order.png)

## Execution and the next architectural boundary

The whole study takes **76.94 seconds**, including 48 per-image fits,
144 chirplet description evaluations, 64 patch comparisons, native
synthesis, and figure publication. It ran in an isolated checkout on
`ws-2`, physical GPU 1, an NVIDIA GeForce RTX 5090, with
`torch 2.13.0+cu130` and the committed frozen dependency lock.
Peak CUDA allocation is **237,021,184 bytes**, approximately 226 MiB.

| Atoms | Mean iterative analysis seconds | Mean native synthesis-and-metric seconds, FSQ 8 |
| --- | ---: | ---: |
| 64 | 0.769 | 0.108 |
| 128 | 0.738 | 0.196 |
| 256 | 0.876 | 0.370 |

Analysis timing includes parameter and least-squares initialization,
optimization, and final synchronization. The native measurement timing
includes synthesis and its scalar-error reduction, which synchronizes
the result; it excludes description serialization and parsing. The whole
study's time includes those operations. These optimizer timings are
not the throughput of a feedforward input encoder.

![First-frame analysis learning traces](../figures/training_evidence/ghost_still_chirplet_codec_20260929/analysis_learning.png)

All **264 runtime-manifest artifacts** were copied locally and their sizes
and SHA-256 hashes matched, including the local analysis checkpoints.
Descriptions, figure data, figures, provenance, and collection receipt
are retained. The experiment completed and its owned dataset server was
stopped after collection.

For the [Engram demonstration plan](../docs/chirplet-engram-demonstration-plan.md),
this supplies a measured natural-image prerequisite: an analytic decoder,
hard finite codes with a synthesis gradient, complete description accounting,
and atom order independent of raster traversal. The **scalar-symbol counts
above are codec digits**, not measured attention-context lengths. Production
coefficient patches and neural embeddings remain governed by their shared
packing law.

The subsequent experiment can feed the full typed codes into a learned
embedding and apply precision-surjective maps only on the canonical
[DeepSeek Engram](https://arxiv.org/html/2601.07372v2) address branch.
Suffix 2/3-gram occupancy, LUT gradients, contextual gating, autoregressive
description likelihood, and learning speed then become measurements of
that connected architecture. This study contains no sequence model and
attributes none of its codec gains to Engram. Audio and moving-image
acquisition remain subsequent demonstrations of the same atom family.
