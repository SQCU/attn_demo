# Implementation supersession through functional equivalence

## The repeated form of the work

Most of the dense-to-sparse work is not the introduction of a second image
codec. It is implementation supersession:

```text
old implementation(config A) ~= new implementation(config A)

new implementation(config A)
  -- change only the intended configuration operands -->
new implementation(config B)
```

Ten of the twelve work areas reviewed here have this form. The remaining two
are genuinely additive facilities with an identity setting.

`config A` is the established behavior at the identity limit of the new
feature. For context sparsity, it means that A and B do not author pruning
masks. The new implementation still uses its sparse-native carriers and
kernels, but the complete ground-truth coefficient presentation survives.

`config B` changes only the new feature's actual operands: for example, which
documents sample an A route, which sample a B route, the sampled epsilon, or
the active RVQ prefix length. It does not select another trainer, model, loss,
renderer, normalization rule, or evaluation definition.

Once the first comparison succeeds, the new implementation is the production
implementation for both configurations. The old implementation remains only
as a frozen end-to-end reference for detecting behavioral regression. It is
not a production "dense backend," and no new caller selects between old and
new implementations.

## Comparison method

Each supersession ticket uses two ordinary executions:

1. Load the frozen old configuration A and the candidate new configuration A
   at the same time.
2. Give them the same source identities, source parameters, admitted scale
   depths, epsilons, initial parameters, and RNG operands that are relevant to
   the operation being compared.
3. Call the old and new public functions directly. Do not reproduce either
   implementation inside the comparison code and do not access private
   methods.
4. Record their existing end-to-end outputs in the same metric space. Compare
   values and distributions at the nearest shared public boundary.
5. If config A agrees, retain only the new implementation in production.
6. Run new config A and new config B through that same new implementation to
   measure the effect of the newly introduced operand.

The comparison is development/evaluation work. It adds no wrapper, guard,
type, recordkeeping protocol, conditional branch, or synchronization to the
training NFE. It does not define a list of differences that a sampled run is
"permitted" to have. Config B describes a concrete different operand and the
ordinary task functional evaluates the concrete presentation produced by that
operand.

The important comparisons are outputs, not class names or implementation
shapes. Dense arrays and counted sparse carriers can use different storage and
different kernels. At config A they must nevertheless describe the same
coefficient rows and values and yield the same loss and update distributions,
within the numerical error attributable to the selected physical numerics.

For model and optimizer comparisons, start from one parameter state with an
explicit old-to-new parameter correspondence. Compare the forward outputs,
the individual unweighted loss terms, the weighted objective, parameter
gradients, and the first optimizer update. A lower final reconstruction loss
after ten minutes is useful experimental evidence, but it is not a substitute
for this direct identity-limit comparison.

## Supersession tickets

### T1. Analytic source rendering and Haar publication

- **Old A:** established procedural dragon and TinyStories rendering followed
  by the established Haar coefficient publication.
- **New A:** sparse-native analytic source program with full-support
  publication at the same scale depth and analysis epsilon.
- **Compare:** where source parameters have a literal correspondence, compare
  coefficient addresses, values, per-scale energy, critical-epsilon fields,
  and successor topology directly. Where the superseding generator correctly
  changes the parametric source family, compare distributions of the existing
  held-out image, coefficient, sparsity, covariance, spatial, histogram, OCR,
  and source-diversity evaluation scores over matched sampling mass. Renderer
  equivalence does not require identical random parameters across different
  source parameterizations.
- **After equivalence:** all production data configurations use the new
  analytic sparse producer. The old renderer/publication path is retained only
  for the end-to-end reference comparison.
- **Config B:** vary admitted scale depth and analysis sparsity without
  changing the rendering or coefficient mathematics.

### T2. Coefficient preparation and serialization

- **Old A:** established fixed-depth coefficient ordering and model-row
  preparation.
- **New A:** counted, capacity-backed, scale-major/Morton-minor preparation
  with no sampled pruning.
- **Compare:** logical row count; `(document, scale, Morton ordinal)` address
  sequence; row values; valid scalar counts; scale/document offsets; metadata
  values; normalization operands; and model content ordering.
- **After equivalence:** the counted representation is the only production
  representation. Its full-support configuration is the dense limit.
- **Config B:** supply a smaller ancestor-closed row set through the same
  preparation functional.

### T3. Per-document, per-scale normalization

- **Old A:** normalization statistics and normalized coefficients from the
  endorsed run.
- **New A:** sparse reduction of the same statistics over the same nonzero
  coefficient population.
- **Compare:** document/scale counts, mean, RMS, variance or covariance,
  normalization scale, normalized coefficient values, and inverse-normalized
  values.
- **After equivalence:** every depth and source uses the sparse reduction;
  there is no batch-global or alternate sparse normalization.
- **Config B:** deeper or pruned coefficient presentations change only the
  input population whose statistics the same functional reduces.

### T4. Sparse-native attention carriers

- **Old A:** the established attention operation on the full logical sequence.
- **New A:** counted/ragged attention using the same causal relation and full
  logical sequence.
- **Compare:** attended outputs, input gradients, parameter gradients, causal
  document isolation, and logical prefix behavior. Capacity tails are not
  semantic operands and are excluded by the counted terminal.
- **After equivalence:** the counted attention carrier is used for full and
  pruned sequences alike.
- **Config B:** alter only the sequence rows and causal mask operands resulting
  from sampled context sparsity.

### T5. Encoder and decoder model execution

- **Old A:** the endorsed SIT encoder and decoder at the reference
  configuration.
- **New A:** the new sparse-native model definition with A and B pruning
  selections disabled and otherwise matched scientific configuration.
- **Compare:** embeddings, encoder residual/output, transported latent,
  decoder residual/output, reconstructed coefficients, gradients, and first
  parameter update. Compare distributions when distinct physical numerics
  preclude bit identity.
- **After equivalence:** the new model definition handles both the full-support
  and sparse cases. The old model definition is not selected for production.
- **Config B:** pass A/B selection operands to the same forward operation.

### T6. Reconstruction objective

- **Old A:** the endorsed support-preserving reconstruction functional and its
  established weights.
- **New A:** that same functional consuming the new representation at full
  support.
- **Compare:** every unweighted term by scale, every configured weight, total
  reconstruction objective, reconstructed-coefficient gradients, and model
  parameter gradients.
- **After equivalence:** one reconstruction functional serves both carrier
  forms. A counted carrier adapts storage to its operands; it does not own a
  second formula.
- **Config B:** the sampled mask determines the explicit coefficient
  presentation supplied to the same functional. No new sparse reconstruction
  objective appears.

### T7. Epsilon-successor / epsilon-ZTC objective

- **Old A:** the exact epsilon-field / epsilon-ZTC prediction functional,
  sampling schedule, individual loss terms, detachments, and weights from the
  frozen endorsed run.
- **New A:** the same functional over counted rows at full support.
- **Compare:** exact critical-epsilon and successor-field targets at every
  sampled epsilon, predictions after address alignment, each unweighted loss,
  perplexity/accuracy telemetry, total weighted loss, and gradients.
- **After equivalence:** one epsilon-ZTC loss functional remains. Counted
  execution supplies its row domain without defining another estimator task.
- **Config B:** A/B observation sites may contain sampled row presentations;
  their address mapping supplies operands to the unchanged functional.

### T8. A/B estimator placement and routing

- **Old A:** the endorsed shallow and late epsilon-ZTC heads trained but not
  sampled for context pruning.
- **New A:** the common estimator operation at A and B with both execution
  selectors set to ground truth.
- **Compare:** head inputs at their graph sites, target fields, estimator
  outputs, loss terms, route codes, and the identity traversal
  `ground truth rows = A rows = B rows`.
- **After equivalence:** A and B use the same estimator and route-lowering
  functions. Their graph locations and loss pedagogy differ; their forward ABI
  and field representation do not.
- **Config B:** estimator-selection tensors and sampled RVQ indices author the
  route actually executed by the same encoder and decoder.

### T9. Public decoding and evaluation

- **Old A:** established checkpoint evaluation, coefficient reconstruction,
  dragon metrics, text metrics, and evidence rendering.
- **New A:** sparse-native public decode with ground-truth/full-support route
  operands where the comparison requires the identity limit.
- **Compare:** decoded coefficient addresses and values, reconstructed image
  metrics, histograms, spatial statistics, OCR metrics, and evidence figures
  for the same held-out sample identities.
- **After equivalence:** evaluation calls the production model's public decode;
  it does not reimplement route traversal, unembedding, or reconstruction.
- **Config B:** evaluate the route-selection operands drawn by the configured
  task distribution through that same public decode.

### T10. HumanSand forward/backward and optimizer integration

- **Old A:** established numerical projection/FFN result and optimizer update
  at a supported reference precision.
- **New A:** packed HumanSand 4-over-6 forward and its corresponding packed
  backward, with matched scientific model configuration.
- **Compare:** projection outputs, activation gradients, weight gradients,
  optimizer inputs, first updated weights, finiteness, and end-to-end loss
  descent. Performance evidence additionally reports forward, backward, and
  step latency at the same batch and row geometry.
- **After equivalence:** the fast implementation replaces the slower one for
  the selected execution recipe. It does not introduce a different loss,
  model, batch subdivision, or recomputation task.
- **Config B:** changes physical numerics through the execution recipe only;
  scientific module configurations do not select private precision paths.

T10 is a numerical/performance backend qualification, not part of the
scientific dense-to-sparse parity gate. A dense FFN implementation has no
thesis-level mechanism for selectively changing coarse versus fine coefficient
energy. Backend defects are still operational defects, but their expected
failure modes are failed or numerically perturbed optimization rather than a
new scale-dependent task or inductive bias.

## Genuinely additive tickets

These do not supersede an old implementation, although each retains config A
as its identity endpoint.

### A1. Scheduled sparsity and description-rate operands

Add configured sampling distributions for A selection, B selection, epsilon,
admitted depth, RVQ temperature, and RVQ prefix length. With all new sampling
masses zero and the reference depth/epsilon operands selected, this feature is
the identity. Nonzero settings are explicit experimental configurations, not
silent baseline edits.

### A2. Asynchronous checkpoint and evaluation transport

Double-buffer checkpoint publication, evaluation, and mirroring without
changing model state, optimizer state, checkpoint contents, or evaluation
semantics. Compare produced checkpoint tensors and evaluation outputs with the
established synchronous path, then retain the asynchronous implementation.

## Ticket completion record

A supersession ticket is complete only when its repository record names:

- the frozen old config A and revision;
- the new config A and revision;
- the shared source/sample identities and initialization;
- the public outputs and metric space used for the direct comparison;
- the observed numerical differences;
- the config B operand change, if exercised;
- the production call sites from which the old implementation was removed.

This is an experiment record, not executable policy. It creates no runtime
authority. If equivalence has not been measured, the ticket remains unfinished
regardless of whether the candidate compiles, runs quickly, produces finite
values, or descends on some loss.

## Measured record: 2026-08-11

Reference config A is
`configs/sit_continuous_dragon_text_haar_morton_1472_support_preserving_epsilon_ztp_10min.json`.
Candidate config A is
`configs/sit_sparse_multilod_candidate_bf16_smoke.json`, resolving through the
ten-minute sparse candidate with A sampling, B sampling, RVQ prefix dropout,
and all continuous-field aggregate weights set to zero. The candidate revision
for the measurements below is `18d0765`; its DFT revision is
`79230ddcfc5c3f5bf50e40bfc6c6c58f09513160`.

The following boundaries are now measured:

- **T1 source-render distributions:** old and new held-out reports were
  compared through the existing 56-coordinate geometry-null score vectors,
  rather than by requiring two different parametric generators to share
  literal source parameters. For dragon, old/new wrong-image and oracle-8x8
  score ranks had Spearman correlations `0.9060` and `0.9522`; black-null
  score vectors had Pearson correlation `0.9893`. Target spatial variance
  changed by only `5.9%`, although the covariance-null distances were about
  `0.54x` and `0.58x` the old values because the native shape distribution
  changed. Text moved more: wrong-image and oracle-8x8 rank correlations were
  `0.8263` and `0.8069`, target spatial variance was `0.386x`, and the
  unit-Gaussian covariance distance was `2.368x`. Thus dragon preserves a
  strong source-metric signature; the superseding open-dyadic text generator
  is a measurably shifted source distribution, not a literal old-render clone.
- **T2 literal coefficient preparation:** one deterministic 32-by-32 Haar
  document was presented to the fixed-depth Morton preparation and reframed
  into the counted carrier at full support. Both paths produced scale row
  counts `[1, 1, 4, 16]` and total row count `22`. Coefficient values, valid
  scalar counts, scale IDs, Morton ordinals, document offsets, model sequence
  indices, and per-scale RMS normalization operands were all exact
  (maximum absolute difference `0`).

- **T1 canon-parity remeasurement (2026-08-12, post-restoration):** after the
  canon statistical restoration (`SPARSE_DATA_PARITY_SPEC.md`, commits
  `09a7616` through `5f39d24`), the source-render comparison was repeated
  through the revived RCA instruments
  (`sit_continuous_sparse_multilod_text_distribution_restore_10s`,
  `sit_continuous_sparse_multilod_dragon_data_rca_10s`) against the canon
  held-out reports. Text target spatial variance moved from `0.386x` to
  `0.8055x` and the target unit-Gaussian covariance distance from `2.368x`
  to `1.1482x`; oracle-8x8 null score ranks correlate at `0.9833` (dragon)
  and `0.8167` (text) and the channel-mean null vectors at `1.0` for both
  sources over the nine shared coordinates. Dragon target spatial variance
  is `1.0544x` with covariance distance `0.6454x`; the remaining dragon and
  text covariance gaps are consistent with the one sanctioned deviation
  (open-dyadic shape sampling in place of the fixed shape lists). The
  superseding sparse text generator is no longer a measurably shifted
  source distribution at the previous magnitudes.
- **T1 matched-wallclock both-split measurement (2026-08-12):** the
  canon-parity mixture (both subsets, equal weights, canon seeds) trained for
  the canon 600-second wallclock on the revived instrument chain
  (`sit_sparse_multilod_canon_parity_10min`, 984 updates, canon 120-second
  checkpoint cadence) and was evaluated on both canon profiles at the canon
  sample keys. Ground-truth-routed reconstruction shows one consistent
  pattern on both splits: boundary and high-frequency geometry at or above
  the canon run (dragon gradient cosine `0.8217` vs canon `0.4936`, dragon
  boundary recovery `0.7465` vs `0.5902`, text boundary recovery `0.9135`
  vs `0.6981`, text boundary transport `0.0089` vs `0.0135`) while
  low-frequency photometric calibration lags (text MSE `0.0687` vs
  `0.0031`, dragon MSE `0.0133` vs `0.0022`, centered R2 and color
  histogram W1 behind on both). The deepest scale prefix is exercised and
  reduces coefficient error on every split; the deficit is coarse-band
  level calibration, not scale utilization.
- **Epsilon-ZTC field validity pair, sakugabooru arm (2026-08-12):** a
  five-minute field probe trained on the canon dragon distribution at the
  canon anchors was evaluated without training on the evaluation-only
  sakugabooru frame arm (420 posts, 1140 frames across four titles). The
  field is more valid out of distribution than in distribution: A-field
  accuracy `0.9566` on cel frames vs `0.7559` in-distribution, B-field
  `0.8583` vs `0.7961`, total NLL `2.17` vs `3.34`, with the advantage
  widening toward looser epsilon (A at 0.03: `0.8815` vs `0.5855`). Flat
  fills and hard contours produce unambiguous critical-epsilon thresholds;
  the cel-paint statistical signature is a favorable regime for the ZTC
  algorithm, measured with zero training exposure to the arm.
- **Sakugabooru arm reconstruction, open-depth checkpoint (2026-08-12):**
  the matched-wallclock canon-parity sparse checkpoint evaluated eight cel
  frames directly through the frame_sparse_documents carrier source
  (ground-truth routes from real coefficient magnitudes at the canon
  epsilon schedule, no fixed-depth path, no training on the arm).
  Structure transfers gracefully: zero collapse, spatial correlation
  `0.8343`, boundary recovery `0.5961`, gradient cosine `0.6289`, image
  MSE `0.0515` (below the in-distribution text MSE `0.0687`; cel flat
  fills are cheap in L2). Level calibration does not transfer (centered
  R2 `-9.73`), consistent with the coarse-band photometric deficit
  already measured in-distribution. Together with the field validity
  pair, the arm evidence reads: the epsilon-ZTC machinery and the sparse
  geometry generalize to cel statistics; photometric calibration is the
  single lagging axis everywhere.
- **T6 reconstruction reducer:** on identical dense and counted coefficient
  tensors, the total, prefix, document mean, document RMS, document covariance,
  and marginal terms were exact. Maximum absolute differences were
  `3.725e-9` for band-relative and `4.657e-9` for inactive leakage. The maximum
  coefficient-gradient difference was `3.260e-9`, with cosine `1.0`.
- **T7 epsilon-successor reducer:** total and component values were exact on
  identical operands. Maximum gradient difference was `1.164e-10`, with
  cosine approximately `1.0`. Resolved old/new configurations agree on all
  four epsilon targets, target normalization epsilon, and the established
  teacher/student/decoder/information-gap weights
  `0.1/0.05/0.1/0.05`.
- **T8 config-A route identity:** a public no-routing NFE accepted a
  billion-pixel-edge, 27-scale, 42-row sparse document without a dense raster,
  coefficient field, or mask. Input, A, B, and decoded logical row counts were
  all `42`. A real mixed-source trainer update similarly reported
  `ground_truth_rows = A_rows = B_rows = 198` and
  `executed_to_ground_truth_row_ratio = 1.0`.
- **T4 full-terminal causal-head carrier:** the public dense and counted head
  operations were called on the same two-document, 32-row causal sequence with
  the same module parameters and full query/packed terminals. Outputs and
  scalar losses were exact. Maximum input-gradient difference was
  `1.490e-8` with cosine `0.99999964`; maximum parameter-gradient difference
  was `1.221e-4`, and the minimum parameter-gradient cosine was `0.99999034`
  under BF16 projection numerics.
- **T3 normalization transport:** mixed dragon/text preparation now produces
  independent document-major cosine descriptors. For the measured two-document
  batch, exact scale RMS rows were approximately
  `[0.12649, 1.82837, 3.28235, 6.96644]` and
  `[0.12002, 0.94228, 2.30395, 5.18671]`; decoded quantized rows were
  `[0.12691, 1.83148, 3.28685, 6.93873]` and
  `[0.12058, 0.94517, 2.29830, 5.17023]`. This certifies document isolation and
  the expected quantization approximation, not equivalence to an unquantized
  normalization operand.
- **Public training boundary:** the mixed-source config-A smoke run completed
  nine finite forward/backward/optimizer updates. All inspected decoder,
  encoder, A-head, B-head, packed-prefix, and parameter gradients were finite.
  The last update used one model call, applied the optimizer update, and
  reported decoded-coefficient finite fraction `1.0`.
- **T9 public ground-truth decode:** evaluation of the resulting checkpoint on
  eight held-out dragon samples emitted evidence PNGs and contour SVGs through
  the public evaluator. It decoded exactly `1384/1384` target rows, including
  exact per-document/per-scale row counts. The corresponding held-out
  TinyStories evaluation decoded exactly `1550/1550` rows and likewise matched
  every per-document/per-scale count. The locally collected reports and
  figures are under
  `figures/training_evidence/sit_sparse_multilod_candidate_bf16_smoke/`.
- **T5 paired full-model identity limit:** two common-configuration model
  instances were given identical shared encoder, decoder, successor-head, and
  metadata-prefix state, the same two-document 38-row coefficient program,
  and full-support A/B operands. Source, A, and B row counts remained
  `38/38/38`. Shallow embeddings and encoder content residuals were exact.
  Transported-latent, decoder-content-residual, and decoded-coefficient
  cosines were `0.9999961`, `0.9999788`, and `0.9999690`; the common
  coefficient objective differed by `3.5636` on a roughly `1934` loss scale
  (`0.184%`). Across 194 shared parameters, minimum gradient cosine was
  `0.99882`. The configured FP32-master AdamW first step produced global
  parameter/update cosine `0.99999994` and global update-delta cosine
  `0.9996586`; the largest absolute difference, `0.04150`, was in the coarse
  decoder output weight. This measures the residual BF16 counted-projection
  neighborhood rather than a scientific task change.
- **Config-A route numeric correction:** this paired execution found BF16
  locations and precisions reaching a Triton exponential in counted route
  supervision. Forward and backward now explicitly accumulate the logistic
  expression in FP32. Before the correction, the ordinary BF16 public forward
  failed at kernel compilation; after it, the paired full forward/backward and
  configured optimizer step completed.
- **T10 single-projection HumanSand numerics:** the public configured-projection
  boundary compared BF16 and cached HumanSand 4-over-6 using identical
  512-by-512 parameters, 256 input rows, targets, and squared-error objective.
  Forward cosine was `0.99130088`; input-gradient cosine was `0.99050677`;
  weight-gradient cosine was `0.98641789`; and bias-gradient cosine was
  `0.99819660`. Applying the reference learning rate to both gradients produced
  first-update weight cosine `0.99999988` and maximum absolute update
  difference `5.588e-9`. This certifies the projection's expected low-precision
  numerical neighborhood and finite native backward, but not the grouped MoE
  kernel or a complete optimizer-backend update.

The resolved old and new configs agree on every support-preserving
reconstruction name, operand, and weight: Charbonnier parameters; prefix,
document mean/RMS/covariance, band-relative, marginal-gain, and leakage
weights; scale weights; relative epsilons; temperatures; denominator; and
float32 accumulation. The new config's field aggregate weights are all zero,
so those additive heads do not alter config A's optimization objective. The
observed difference between the trainer's reconstruction `loss` and complete
`optimization_objective` is the inherited weighted epsilon-successor
objective, as in the endorsed run.

T1, T2, and T5 now have direct evidence under their appropriate comparison
spaces. T1 records a distributional shift for text rather than incorrectly
calling unlike generator parameters unequal implementations. T2 is exact. T5
is exact through embedding and encoder residual construction and remains in a
tight BF16 numerical neighborhood through decode, gradient, and one configured
optimizer update. T10 is outside the scientific parity gate; its recorded
single-projection evidence remains backend qualification only.
