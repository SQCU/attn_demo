# Chirplet codec implementation audit and repairs

The first natural-image pipeline contained no quadratic NumPy signal
transform. Its NumPy bit packing was linear but expanded scalar codes into
individual bit planes. Its GPU amplitude initializer did contain a dense
atom Gram matrix and a cubic direct solve. Both have been replaced, and
the repaired codec has been measured on the same natural frames.

The audit follows the actually executed path: media sampling, immutable
raster acquisition, per-image parametric analysis, hard FSQ, finite
description packing/parsing, analytic synthesis, metrics, and publication.
It precedes Engram implementation and changes no neural sequence model.

## Cost inventory

Let `N` be evaluated coordinates, `S` sampled initialization/training
coordinates, `K` atoms, `R` support rank, `C` value lanes, `Q` scalar codes,
`b` scalar precision, `I` initialization iterations, and `B` the synthesis
span. Current image runs use `R=2`, `C=3`, `S=2048`, `I=32`, `B=4096`.

| Operation | Audited implementation and cost | Repair |
| --- | --- | --- |
| Source decoding, uint8 normalization, area acquisition | Linear in acquired scalar count. NumPy appears only in the sampler's bounded 256×144 eligibility probe. Native acquisition and area averaging use the existing shared source and CUDA tensors. | No numerical transform replacement needed. |
| Amplitude initialization | The old `D.T @ D` costs `O(SK²)`, stores `O(K²)`, then uses an `O(K³)` direct solve for the `2K` quadrature amplitudes. This was Torch/CUDA, rather than NumPy. | Fixed-iteration diagonally preconditioned conjugate gradients apply `D.T @ (D @ p) / S + ridge*p`. Solve work is `O(ISKC)`, without a Gram matrix or factorization. The sampled design remains `O(SK)`. |
| Analytic chirplet synthesis | Torch/CUDA envelope, phase, and channel sums cost `O(NK(R²+C))`. Cross-coordinate quadratic phase accounts for `R²`; there is no coordinate-by-coordinate or atom-by-atom pair matrix. | Prepare scales, envelope shear, and phase matrices once per synthesis call instead of once per coordinate span. |
| Hard FSQ and STE | Linear in parameter scalars; no search through a learned vector codebook. | The synthesis-only quantized training path skips integer-code allocations that its caller discards. The ordinary code-producing path remains available. |
| Scalar serialization | Old NumPy shifts/unpackbits create `Q×b` temporary arrays, followed by wider integer arrays and reductions. This is linear in `Q` at fixed precision, but unnecessarily large. | Byte-aligned 8/16/32-bit representations use little-endian casts/views. Other widths use fixed byte groups, with at most eight symbols per group and loops over precision-sized slots rather than sequence elements. |
| Progress publication | Sampler progress rewrote all previous attempts; codec progress rewrote all previous measurements. Cumulative serialized history was quadratic in record count. | Publish bounded progress snapshots; publish each complete manifest/measurement relation once at completion. |

The solver uses the same regularized least-squares objective as the original
initializer, with ridge `0.0001`, but runs a declared **32 iterations** rather
than computing a direct solution. This changes the starting amplitudes and
can change the subsequent nonlinear optimization trajectory. The iteration
budget and ridge are explicit in the analysis configuration.

Forward synthesis still evaluates all atoms at each requested coordinate.
It therefore retains the `N×K` arithmetic of this analytic atom sum.
Its point–atom intermediates are bounded by the coordinate span in inference;
full coordinates and output occupy `O(NR+NC)`. In gradient-enabled execution,
autograd retains the span graphs until backward: chunking alone does not
bound saved activation memory independently of `N`. Current fitting uses
the declared 2,048-coordinate stochastic sample per step. The audit does
not present this renderer as a fused sparse GPU kernel.

The optimizer loop performs no NumPy conversions or host convergence
decisions. Host reads occur at the three saved analysis checkpoints,
periodic loss telemetry, explicit timing boundaries, and persisted
description/figure publication. CPU code packing belongs to the durable
codec interface; integer code production for a future Engram forward pass
does not require a CPU round trip.

## Measured implementation costs

The existing [measurement runner](../tools/measure_parametric_chirplet_codec.py)
now supports `--costs-only`. It acquires one natural frame through the same
dataset service, measures code arrays derived from that frame, and uses
persisted fitted chirplet descriptions for synthesis/backward measurements.
It does not substitute another codec implementation.

Baseline revision: `3ac6c5c0825c07d6ef71503fe6ba66757ea79c6b`.
Repaired revision: `c32ba36a746eb14ec8bf8103fb83b47a15da6316`.
Both ran on physical GPU 1 of `ws-2`, NVIDIA GeForce RTX 5090,
Torch `2.13.0+cu130`, with the committed frozen lock.

Initialization and synthesis measurements use one warmup and three timed
repetitions; tables give medians. Packing uses an initial round trip and
three timed repetitions, with allocation tracing performed separately.
Scalar counts are `1023`, `16381`, `262141`, and `1048573`, deliberately
including incomplete final byte groups. Precision widths are 4/8/12/24/32.

At 1,048,573 scalar codes:

| Width | Pack speedup | Unpack speedup | Pack peak traced bytes, old → new | Unpack peak traced bytes, old → new |
| --- | ---: | ---: | ---: | ---: |
| 4 bits | 7.56× | 15.65× | 33,554,724 → 17,302,559 | 37,783,028 → 16,778,004 |
| 8 bits | 136.15× | View creation | 67,109,060 → 2,097,371 | 75,531,668 → 224 |
| 12 bits | 7.82× | 14.12× | 100,663,396 → 18,351,133 | 113,280,284 → 18,351,233 |
| 24 bits | 9.87× | 14.56× | 201,326,404 → 20,972,212 | 226,526,212 → 29,360,864 |
| 32 bits | 348.47× | View creation | 268,435,076 → 4,194,421 | 302,023,532 → 224 |

The 8/32-bit unpack operation now returns a NumPy view. Its constant-size
allocation and tiny construction time exclude consuming, converting, or
uploading that view; they are not whole-decoder throughput. The original
unpacker materialized a uint64 result. The new unpacker returns an unsigned
array containing the same integer values, and existing callers explicitly
convert to Torch float32.

All **20 packing payload hashes match the baseline**, and all measured
integer round-trip difference counts are zero. The bitstream remains
little-endian and existing `CHP1` descriptions remain decodable.

| Initialization atom count | Old median, ms | Repaired median, ms |
| --- | ---: | ---: |
| 64 | 0.677 | 2.391 |
| 128 | 0.898 | 2.307 |
| 256 | 1.536 | 2.293 |
| 512 | 2.875 | 2.330 |
| 1,024 | 5.939 | 3.061 |
| 2,048 | 13.684 | 4.946 |

The fixed-iteration initializer is slower by about 1–2 ms at the smaller
budgets. It is **2.77× faster at 2,048 atoms** and avoids the asymptotic
Gram/factorization cost. At that largest measured budget, whole-call peak
CUDA allocation falls from 260,909,056 to 243,967,488 bytes. At smaller
budgets, the sampled quadrature intermediates dominate the measured peak,
so eliminating the Gram matrix does not reduce that peak materially.

Synthesis/backward measurements sweep 256/1,024/4,096/16,384 coordinates
and 64/128/256 atoms. With fixed stored parameters, measured acquisition
loss and parameter-gradient L2 norms match at all 24 forward/backward
cases. Hoisting preparation produces modest timing differences: for
16,384 coordinates and 256 atoms, forward changes from 2.952 to 2.920 ms
and synthesis/loss/backward from 9.805 to 9.709 ms. This is not evidence
of a large renderer speedup or bitwise equality of every gradient element.

[Exact cost comparisons](2026-09-30-chirplet-implementation-cost-comparison.json),
[baseline measurements](../figures/training_evidence/ghost_chirplet_cost_baseline_20260930/codec_cost_measurements.json),
and [repaired measurements](../figures/training_evidence/ghost_chirplet_cost_optimized_20260930/codec_cost_measurements.json)
retain times, traced allocations, CUDA peaks, hashes, and repeated values.

![Repaired implementation cost scaling](../figures/training_evidence/ghost_chirplet_cost_optimized_20260930/codec_cost_scaling.png)

## Natural-frame reconstruction after repair

The [208-measurement quality run](../figures/training_evidence/ghost_still_chirplet_codec_20260930/codec_measurements.json)
repeats the original 16-frame population, seeds, parameter chart, atom and
precision budgets, and 500 continuous plus 150 hard-8-bit optimization
steps. It uses the repaired source, with the changed initialization.
Its source revision is `d5bb2eff112a6c8b3f404c949a4ea5de6530a669`; that
revision adds retained cost evidence to the repaired implementation.

| FSQ 8 atom count | Original mean native MSE after synthesis | Repaired mean native MSE after synthesis | Relative change |
| --- | ---: | ---: | ---: |
| 64 | 0.00509501 | 0.00511149 | +0.32% |
| 128 | 0.00404178 | 0.00398604 | −1.38% |
| 256 | 0.00335170 | 0.00328794 | −1.90% |

Description bytes and scalar-symbol counts are unchanged. The 64-atom
aggregate error increases slightly; the 128/256-atom aggregates improve.
The renders retain the original coarse character. This is a measured
quality comparison, not a claim of identical fitting trajectories.
[All paired frame differences are retained](2026-09-30-chirplet-natural-frame-quality-comparison.json).

The entire quality study completes in 74.22 seconds, compared with the
original study's 76.94 seconds, with the same 237,021,184-byte peak CUDA
allocation. These are separate whole-study observations, rather than
replicated controlled throughput estimates. The direct cost comparison
above isolates the algorithm changes more narrowly.

[Repaired reconstructions](../figures/training_evidence/ghost_still_chirplet_codec_20260930/natural_image_reconstructions.png)
and [rate–fidelity curves](../figures/training_evidence/ghost_still_chirplet_codec_20260930/rate_fidelity.png)
remain available alongside every persisted description and analysis
checkpoint. Measurement conventions and source provenance are those of
the [first codec report](2026-09-29-natural-image-chirplet-codec.md).
All 264 quality-run artifacts and all six cost-run artifacts were copied
locally and matched their runtime sizes/hashes. Invocation logs and local
receipts are retained, and the owned dataset server was stopped after
collection.

The repaired pipeline retains linear serialization and the declared
point–atom work of the chirplet renderer, with no dense atom-system solve
or cumulative quadratic progress rewriting. These are the codec operations
available for the subsequent Engram address/gradient work.
