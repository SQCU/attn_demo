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
- **Compare:** source identities and parameters; coefficient addresses, valid
  scalar counts, coefficient values, per-document RMS, per-scale energy, exact
  critical-epsilon fields, and successor topology.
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
