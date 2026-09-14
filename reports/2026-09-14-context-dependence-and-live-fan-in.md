# Context dependence and live projection fan-in

The fixed 16-document text cohort does not suffer complete input erasure. Its 16 selected signal fingerprints and 16 metadata fingerprints are distinct. Every observed production tensor in the identical-input repeat is byte-identical. Coefficient packing has zero squared round-trip error; all 56,320 decoded selected-row document IDs and complete ordinals match their source relation exactly. Those observations rule out several gross failures on this cohort, not every possible source/layout defect.

The new paired observation replaces the older conditioning tool's comparisons between neighboring calls. It fixes layout, selection, metadata, preconditioning and weights while changing values, their amplitudes, decoder latents, latent correspondence, or metadata embeddings. A fixed-coordinate RMS pullback pseudometric measures stage response; independent full-byte hashes establish observed bitwise invariance. Per-document task-coordinate errors compare actual conditioning with zeroed values, zeroed latents and a permutation preserving the exact latent-vector multiset. Sensitivity alone earns no reconstruction credit. The precise definitions and limitations are in `docs/context-dependence-measurement.md`.

## A scaling mismatch found using the measurement

`CoefficientPatchProjection` inherited an H-by-H weight bank initialized with fan-in H=512, then used only the live D=K*C=8*3=24 input columns for RGB. Ordinary Kaiming linear initialization gives weight variance 1/(3H); its live rectangle therefore produces D/(3H) output variance for independent unit-variance inputs, rather than 1/3. The initial signal variance is 21.33 times smaller than the live-fan-in law. Measured trained refined embedding RMS was 0.1397, versus metadata embedding RMS 0.9937.

The shared neural affine now scales its input by sqrt(H/D_d), with D_d=K*C_d from the source-declared valid lane count. Vacant slots and the maximum width of other batch members do not change that scale. This is part of the learned projection parameterization; population c_in/c_out and normalized reconstruction targets are unchanged. Full embedding, censored patch-column contributions and standalone composed autoembedding use the same operation. The unembedding consumes H lanes and needs no corresponding gain.

This is a controlled change to the function of the existing checkpoint, not a retrained model or a claim that an independent learned embedding and unembedding must initially be inverses.

## Measured useful dependence

All errors below are pooled float64 coefficient-space MSE, with live int64 scalar counts. This differs slightly from the earlier report's mean of document MSEs. The trained checkpoint is the retained ten-minute attention run, step 10; all three arms use the same source cohort.

| Observation | Initial checkpoint | Trained, old scale | Same trained weights, corrected scale |
|---|---:|---:|---:|
| Actual-input coefficient MSE | 0.858738 | 0.335901 | 0.289701 |
| MSE with coefficient values removed | 0.852952 | 0.361899 | 0.361899 |
| Actual-input gain over removed values | -0.68% | 7.18% | 19.95% |
| MSE with latent rows permuted | 0.886142 | 0.386585 | 0.384434 |
| Correct-latent-placement gain | 3.09% | 13.11% | 24.64% |

The correction reduces actual-input error 13.75% without retraining. Real values and correctly placed latents outperform their controls on all 16 trained-cohort documents. Thus training learned some useful conditioning; “nothing is encoded at all” is not supported. Its weak reconstruction must also not be excused as success.

Doubling the input has relative response 0.632 at the live affine. Under the old scale, response falls to 0.0775 at encoder latents and 0.0409 in reconstructed coefficients. Correcting the scale raises those responses to 0.1707 and 0.1191 respectively. These relative responses include common components; their decline is not a proof of rank loss. Doubling the already corrected input further reduces error to 0.249094 in this intervention, suggesting remaining calibration/optimization issues, but no extra gain was tuned into the model from this observation.

The sequential production embedding/unembedding and fused standalone affine have normalized MSE discrepancy 1.2573e-6 and maximum coordinate difference 0.03125 on these source rows. Their GEMM grouping and intermediate BF16 rounding differ. Packing and metadata identity distances remain exactly zero.

## Harsh terminal assessment

The normal source-synthesis evaluator was run after the scale correction. OCR normalized character error is 0.88144, all eight target-word support scores are zero, and no reconstructed string is exact. The viewed reconstruction remains a colored lattice. This has not recovered readable text. Coefficient MSE and increased causal dependence are intermediate evidence, not an autoencoding acceptance certificate.

## Network size and remaining runtime

The observed image contexts are 1,067 or 1,213 tokens per document: 417/433 metadata tokens plus 650/780 coefficient patches. The configured local attention window is 4,096, but these actual documents are shorter. Both backbones retain eight layers, width 512 and eight heads.

The attention projections retained custom counted-matrix kernels after continuation code had already trimmed carriers to their block-rounded live extent. They now call the configured GEMM implementation. At most one partial attention block remains padded; the attention predicate and counted residual epilogue remove padding influence and gradients. On the same trained checkpoint with corrected input scale, warm 16-document forward/backward improves from 1.49536 to 1.43819 seconds. All 212 gradient parameter names agree; relative gradient L2 difference is 8.043e-5 and cosine 0.9999999968.

Raising only the physical allocator capacity from the legacy leaf override of 8,192 to the default 65,536 reduces backbone calls from 16 to 4 and warm joint forward/backward to 0.600276 seconds. Preparation decreases from 0.270675 to 0.166755 seconds. Encoder/decoder task bodies are still 18,304 block-rounded rows; the two censored field covers contain 17,792 and 2,432 rows. It does not allocate or attend a dense cross-document token matrix. Relative gradient L2 difference under changed cover grouping is 0.002895, cosine 0.9999958100, with all 212 names present. This profile accumulates leaf gradients in model dtype; it is not the production FP32 accumulation transaction.

These are 16-document profiles, not a subsecond 640-document optimizer update. Full 320/640 training bandwidth is being measured separately with the corrected scale, configured GEMMs and default physical capacity. The original under-one-second full-update target is not yet established.

## Executed revisions and evidence

- `f77118c6`: original-scale initial and trained paired sensitivity, with actual checkpoint hydration before observations.
- `e2040f6a`: corrected live-fan-in sensitivity on the same trained checkpoint.
- `f684852a`: sequential/composed affine observation, normal source rendering/OCR, and counted-projection training profile.
- `cc1e5b12`: configured-GEMM profile and full retained gradient comparison.
- `bfac6e6b`: default-capacity profile, with the capacity intervention explicitly recorded.

Artifacts live under `figures/training_evidence/context_sensitivity*_20260914`, the corresponding `profile_*_live_fan_in_20260914` roots, and `text_isowallclock_attention_20260914/haar_tinystories/budget_live_fan_in`. The first attempted observation failed because a temporary runtime environment omitted CUTLASS's package-path initialization; its log and source revision are retained. No model result was produced by that failed attempt. The source-only runtime branch preserves every executed implementation.
