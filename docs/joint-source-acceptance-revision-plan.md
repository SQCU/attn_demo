# Joint-source acceptance revision plan

## Authority

`docs/literal-metadata-coefficient-sequence-revision-plan.md` already states
the representational claim under test:

> The four immediately required source cases are applications of this one
> representation and model path, not four source-specific representations or
> model paths.

The user has additionally rejected, in advance, the acceptance shape this
repository is currently converging toward:

> "i suspect they're gnna try to test fake this one by doing 4 independent
> policies which encode images vs audio vs motion vs twerking amongus phased
> pulsed fields, insetad of using a representational scheme so non-redundant
> and so un-duplicated that training on all 4 in the same batch samplings and
> training runs is possible and reduces loss on all 4, improves eval on all
> 4, etc."
>
> — User, 2026-08-26

Therefore: acceptance for the arbitrary-support-rank unification is ONE
training run whose 640-document optimizer batches comprise two physical
microbatches of 320 independent, uniform draws from all four sources through
one model, one optimizer, and one policy distribution, with loss decreasing and
evaluation improving on all four inside that single run. A source draw is
independent of configuration/import order. No physical microbatch or optimizer
batch has an every-source coverage requirement.
A collection of per-source runs — however many pass — does not test the
claim and is not acceptance.

## Rejected acceptance shape

The sibling single-source configurations remain useful development
scaffolding, but they cannot establish arbitrary-support-rank unification.
Each can demonstrate only that the shared path executes for one source.  The
claim is joint sufficiency of one representation and one learned model, and
only the joint run below measures it.

## The acceptance gate

A run passes acceptance when all of the following hold in that one run:

1. One leaf experiment configuration declares all four sources. One model,
   one optimizer state, one learning-rate schedule, one policy distribution.
2. `microbatch_size` and `batch_size` are separate operands. The current
   physical cover contains 320 independently sampled ragged documents and the
   optimizer batch contains 640. Each document independently selects one
   configured source case. A valid physical cover or optimizer batch may
   repeat or omit a case; source membership is present only in expectation.
   There is no source phase, fixed cycle, one-of-each quota, coverage filter,
   resampling rule, same-shape stack, or per-source allocation count.
3. Training telemetry contains exactly documents/second, loss, and
   `d_loss/d_second`, beside structural step/time/document coordinates. The
   backbone objective has no production-autoembedding term or additional
   autoembedding backward. The backbone still updates the production embedding
   and unembedding through its ordinary end-to-end loss; autoembedding-specific
   training and measurement occur only in the separate trunk-free policy.
4. Initial/middle/final checkpoints of that run, evaluated with the existing
   identical-identity checkpoint series, report every source's
   task-coefficient MSE, named source-form MSE, and channel-histogram-KL
   generalization. The rendered metric reports are
   `mse_over_training.png`,
   `channel_histogram_kl_generalization_over_training.png`,
   `spatial_source_form_quality_over_training.png`, and
   `color_source_form_quality_over_training.png`. Each representative also
   publishes target, reconstruction, and
   `4 * (target - reconstruction)` false colour in its source form: image,
   audio, or video.
5. The shared policy distribution is sampled without source-specific weights
   or parameters. Evaluation may apply declared policy coordinates to the same
   identities, but it publishes only the four metric reports named above and
   source-form reconstructions for selected representative documents; rate
   pages, policy-response pages, covariance
   pages, model-free pages, and matched-wallclock pages are not run outputs.
6. The task-coefficient MSE aligns target and reconstruction only through the
   stable source-authored `complete_row_positions` relation and zero-extends
   only the absent value side. Its bounded device reduction does not retain a
   per-coefficient comparison table or publish additional support-statistic
   columns.
7. Both coefficient scaling laws are versioned literals in the source
   configuration and checkpoint training contract. Exact per-document
   `support_rms` and its metadata summary belong exclusively to epsilon/ZTC
   significance. A source-declared sparse statistical-class/resolution-band
   table supplies one fixed positive population sigma for each coefficient row;
   this table alone supplies network `c_in` and `c_out`. Refinement-graph stage
   is not a resolution band and may not select a sigma. A checkpoint whose
   support or population-sigma contract differs from the configured source is
   refused; an evaluator may not silently rescale it. Changing the support law
   or its epsilon score recalibrates policy coordinates. Changing either law
   requires a new joint run under the same declared contracts.
   Pre-change and post-change results are explicitly non-comparable and may not
   be placed on one acceptance curve by relabeling, analytic conversion, or
   decoder-side compensation.

A report of the form "N passing runs, one per field kind" must be refused as
not testing the claim.

## Work items

### 1. Uniform source-case population

The source-definition mapping is an orderless sample space. The population
fragment declares `uniform_task_basis_source_microbatches_v1`, one sampling
seed, and source-owned identity coordinates. The training fragment separately
declares `microbatch_size` and `batch_size`; dataset population configuration
does not own optimizer scheduling. A permutation-invariant uniform draw
selects one case for every document ordinal. Import order, JSON key order,
member ordinals, and presentation order cannot alter the draw. A singleton
configuration is the ordinary one-element sample space.

### 2. Separate ragged microbatch execution

One physical cover contains `microbatch_size` independently drawn documents.
Source-owned analysis receives the identities selected for that source in the
cover and returns one ragged packed relation; no same-shape tensor stack or
padding establishes batch membership. The selected encoder stream,
epsilon-ZTC censored-encoder stream, and complete decoder stream each retain
literal document IDs, offsets, and document-local positions through bounded
continuation. Spans own disjoint output rows and recompute only same-document
causal predecessors. A carrier boundary never creates another header, source,
or logical document.

`execution.task_basis_document_continuation.physical_row_capacity` bounds one
raw-input continuation carrier. It never bounds or partitions the scientific
coefficient document.
It also bounds every H-rank intermediate that implements that carrier:
embedding cannot precede span selection, owned span outputs cannot be
concatenated into a whole-document hidden tensor, and epsilon-ZTC cannot form a
whole censored-stream QKV product before selecting candidate/K/V spans.
Every span contributes only its newly owned coefficient rows. Each document's
normalized objective is divided by `batch_size`; after all physical covers
contribute, the sole optimizer step occurs. Production autoembedding is absent
from this path. The physical row-capacity default changes neither the logical
target, the 320-document physical cover, the 640-document optimizer batch, nor
source sampling.

### 3. One objective, per-member metric dispatch

The primary objective is source-generic: complete-document coefficient error
is computed in population-normalized coordinates before `c_out`. The joint
loss is the mean over the 640 independently drawn documents, every draw using
the same global loss weights. Raw task-coefficient MSE and named source-form
MSE/KL relations are measured after `c_out` at checkpoint evaluation.

Per-source loss weights, per-source learning rates, per-source RVQ
codebooks, or per-source loss terms are forbidden: any of these converts the
joint run back into four independent policies sharing a process, which is
the rejected shape. Uniform source sampling may not be retuned per source.
The declared statistical-class/resolution-band population sigmas are the
admitted coefficient preconditioning operands; document `support_rms` is not a
loss balance operand. The one global accumulation count changes optimizer
granularity, not source weight.

For measurement, `conditioned_task_basis_metric_relation` applies the selected
case's task metric functional to reconstructed logical documents on device.
Publication selects only task-coefficient MSE, named source-form MSE, and the
channel-histogram-KL generalization report.

### 4. Haar standardization

Haar declares `R = 2, T = 0`, emits
`ExplicitChirpletCoefficientDocuments`, lowers them through
`lower_declared_chirplet_documents`, and uses the shared
`task_basis_encoder_packet`. Its empty temporal key is the ordinary empty
product, and its declared four-column task address is retained independently
of physical-cover composition.

Every imported Haar, audio, motion, and pulse-echo source configuration
declares the epsilon/ZTC support literal
`document_coefficient_row_l2_rms_v1` and the network-preconditioning literal
`edm_population_root_mean_square_by_statistical_class_and_resolution_band_v1`;
the resolved
source mappings are retained verbatim in the checkpoint training contract and
therefore in its digest. For complete coefficient rows
`v_0, ..., v_(N-1)`, where each `v_r` is exactly the live scalar prefix of
that row, its support scale and row score are

```text
document_coefficient_row_l2_rms_v1(v) =
  sqrt((1 / N) * sum_r ||v_r||_2^2)

serialized_log_epsilon(r) =
  log(max(||v_r||_2 / document_coefficient_row_l2_rms_v1(v), tiny))
```

This is a per-row L2 RMS, not a per-scalar RMS. A real row has `C` live lanes;
a complex chirplet row has `2C` interleaved real/imaginary live lanes. Storage
padding beyond those live lanes contributes neither energy nor a denominator,
and the denominator is always `N`, never `N*C` or `N*2C`. This exact document
`support_rms` is used exclusively by source epsilon/ZTC preparation. Its Q16
base-2 logarithm is the support summary carried in the geometry prologue; that
summary is derived from the exact tensor and is not an independent scale
authority. Finite-product sources compute it only
after complete zero-extended block analysis, over the resulting complex
coefficient rows. RMS of the pre-analysis real source field is a different
quantity and may not populate this summary.

Separately, every coefficient row declares one source statistical class and
one resolution band. The unique observed pair indexes the source's sparse
population-sigma table; graph refinement stage cannot supply or infer either
coordinate. For row sigma `sigma_r`, the encoder receives `v_r / sigma_r`, the
decoder emits a normalized row, and `c_out` multiplies it by `sigma_r`. The
   normalized error before `c_out` is loss-bearing. Task-coefficient MSE and
   source synthesis consume the restored row after `c_out`.

For Haar specifically, root placement is already exact in the source-owned
complete coefficient layout through each row's
`(basis_round, row, column, orientation)` task address. It is not duplicated as
one metadata record per causal root. No epsilon/tail policy record remains in
`metadata_img`; selection consumes the same complete-row PDF and scalar
document budget used by every other source.

### 5. Motion source

Implement the motion signature (`R = 3, T = 1`) as one more application of
the same construction: declared axis records, dyadic schedule, causal root
spans keyed by the single temporal axis, chirplet coefficient support via
the shared finite-product functional, lowering through
`lower_declared_chirplet_documents`, `task_basis_encoder_packet`, and the
shared metric primitives. One new entry in
`src/data/task_basis_source_case.py` and the source-operations dispatch; no
shared train, model, or evaluation edits beyond that registration.

### 6. Joint evaluation configuration

Checkpoint evaluation accepts the same member composition: one checkpoint,
every member source evaluated with identical sample identities and policy
coordinates, and one report retaining only the per-member MSE/KL relations and
full source-authored target/reconstruction/4x-difference artifacts for selected
representative documents.

## Prohibitions carried forward

- No source-kind or modality value in any document, batch tensor, or model
  path; the sampler receipt supplies the source-case name for metric
  partitioning outside the neural sequence.
- No per-source model parameters, embedders, unembedders, heads, or
  codebooks. The joint run uses exactly the parameters the single-source
  runs use.
- No continuation span may resample or reprepare its logical source document,
  repeat its header, or acquire independent loss/metric ownership for overlap
  rows. The 640-document optimizer batch denotes independent uniform source
  draws executed through two physical microbatches of 320, never a per-source
  quota, repeated execution presented as another sample, or a same-shape
  tensor stack.
- The test embargo stands. Acceptance is training and evaluation runs with
  retained metric relations and figures — not test files. Nothing in this
  plan authorizes creating a test.
