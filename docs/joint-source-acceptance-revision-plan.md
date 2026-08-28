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
training run whose logical microbatches draw uniformly from all four sources
through one model, one optimizer, and one policy distribution, with loss
decreasing and evaluation improving on all four inside that single run. A
source draw is independent of configuration/import order. No optimizer update
has an every-source coverage requirement.
A collection of per-source runs — however many pass — does not test the
claim and is not acceptance.

## Rejected acceptance shape

The sibling single-source configurations remain useful development and
matched-wallclock operands, but they cannot establish arbitrary-support-rank
unification.  Each can demonstrate only that the shared path executes for one
source.  The claim is joint sufficiency of one representation and one learned
model, and only the joint run below measures it.

## The acceptance gate

A run passes acceptance when all of the following hold, verified from the
retained telemetry and evaluation relations of that one run (with the
figures, distributions, and rate–quality curves the post-run review gate
already requires):

1. One leaf experiment configuration declares all four sources. One model,
   one optimizer state, one learning-rate schedule, one policy distribution.
2. Every logical microbatch contains one independently sampled ragged document
   from one uniformly selected configured source case. A valid optimizer
   update may contain repeated cases or omit cases. Each microbatch executes
   separately, the configured global number of microbatch objectives
   accumulates gradients, and only then does the sole optimizer step occur.
   There is no source phase, fixed cycle, member order, curriculum block, or
   per-source allocation count.
3. Telemetry retains the loss-bearing complete-document
   `population_normalized_total_coefficient_mse` before `c_out` and the raw
   task-coordinate `total_coefficient_mse` after `c_out` (with the other shared
   document metric columns), partitioned by source membership. Each source's
   normalized-loss column descends over the run. Complete-target support,
   histogram, covariance, and
   time-indexed metrics may not substitute the selected conditioning document
   as their target. The separately named
   `conditioning_reconstruction_coefficient_mse` measures the zero-extended
   conditioning-to-decoder relation. The production embedding/unembedding
   diagnostic remains selected-to-selected. Training telemetry retains
   additive normalized target, output, and error energies plus
   `selected_autoembedding_normalized_coefficient_mse_before_c_out` and
   `selected_autoembedding_normalized_coefficient_error_to_target_energy_ratio_before_c_out`.
   Production evaluation retains the same normalized energy context and its
   separately named raw post-`c_out` relation.
4. Initial/middle/final checkpoints of that run, evaluated with the existing
   identical-identity checkpoint series, improve every source's primary
   coefficient-task metrics from initial to final. Secondary named
   presentations (audio waveform, haar plane, pulse-echo range–Doppler–beam
   animation) are per-source evidence, not the pass criterion.
5. Under the existing iso-comparison rule in `AGENTS.md`, the joint
   checkpoint is compared per-source against the standalone single-source
   baselines over their shared wallclock support. A 10-minute trajectory and
   a 12-minute trajectory are iso-wallclock comparable on `[0, 10 minutes]`;
   equality of nominal budgets or final timestamps is neither required nor
   meaningful. Initial/middle/final evaluation means are retained at their
   realized time coordinates and compared after piecewise-linear transport
   onto the union of knots inside that pairwise intersection. The joint run
   is not required to beat every baseline, but the comparison must be retained
   and reported; a collapse on any source is a finding, not something to hide
   by re-running that source alone. Each observed knot retains its population
   count, undefined count, mean, variance, extrema, and the report reference
   carrying any retained population values; variance is not fabricated by
   interpolation. A bounded per-source figure shows both transported means
   and the original observed knots. Before loading a joint checkpoint, the
   evaluator resolves every supplied standalone series and compares the model,
   duration-independent training algebra, execution, selected source, and
   selected training-population operands. Each series' declared duration must
   agree with its own retained training contract; durations need not agree
   across series.

A report of the form "N passing runs, one per field kind" must be refused as
not testing the claim.

6. Policy-response validity (added 2026-08-27, from the confirmed audio
   defect): every member's preparation must actually be conditioned by the
   supplied `(critical_epsilon, child_logit_tail_mass)` coordinate. For each
   member, the retained per-policy relations must include the achieved
   selected/conditioning row counts, and those counts must differ across
   distinct swept policy coordinates (decreasing in `critical_epsilon` for a
   fixed identity set). Identical retained-row counts across distinct policy
   coordinates invalidate that member's sweep. A source may keep an
   independently sampled rate budget as a training-time rate-example
   augmentation, but the evaluated policy coordinate must drive selection
   through the shared realization
   (`realize_basis_rejection` / `select_refinement_nodes`) or an explicitly
   declared, retained policy-to-budget functional — never be discarded.
   The same run-level consequence must be checked in training telemetry:
   for every retained document and shared policy draw, telemetry carries the
   actual conditioning-row count beside the policy-row budget produced by that
   same preparation. Standard shared graph rejection retains its achieved row
   count as the budget receipt; audio retains the shared-policy ceiling before
   donor-priority allocation. Budget slack and budget violation are derived on
   that same document; successive updates with different source identities are
   not treated as a monotonicity experiment. A positive violation, or a member
   whose same-document preparation does not respect the shared budget,
   reintroduces a per-source policy family — the rejected shape.

7. Coefficient-support metrics are measured on the true support union. For
   target support `A` and reconstruction support `B`, the retained relation
   contains every coordinate in `A ∪ B`; target and reconstruction values are
   zero-extended only on the side where that coordinate is absent. Therefore
   `invented_coefficient_rows` counts `B \ A`, support precision includes
   those inventions, and total coefficient error includes their value energy.
   A target-side left join cannot satisfy this clause and may not retain a
   `coefficient_union`, `support_precision`, `invented_coefficient_rows`, or
   `total_coefficient_mse` name. If a separately useful target-supported
   relation is retained, its name and columns must say that reconstruction-only
   coordinates were excluded.

8. Both coefficient scaling laws are versioned literals in the source
   configuration and checkpoint training contract. Exact per-document
   `support_rms` and its metadata summary belong exclusively to epsilon/ZTC
   significance. A source-declared sparse statistical-class/resolution-band
   table supplies one fixed positive population sigma for each coefficient row;
   this table alone supplies network `c_in` and `c_out`. Refinement-graph stage
   is not a resolution band and may not select a sigma. A checkpoint whose
   support or population-sigma contract differs from the configured source is
   refused; an evaluator may not silently rescale it. Changing the support law
   or its epsilon score recalibrates policy coordinates. Changing either law
   requires the joint run and every standalone matched-wallclock operand to be
   retrained and reevaluated under the same declared contracts.
   Pre-change and post-change results are explicitly non-comparable and may not
   be placed on one acceptance curve by relabeling, analytic conversion, or
   decoder-side compensation.

Standalone comparison evidence is an optional declarative reference while it
is being collected. Every supplied reference is resolved and checked against
the joint configuration before any joint checkpoint is loaded. An absent
reference does not invalidate or prevent the initial/middle/final task
evaluation; it means that no matched-wallclock relation exists yet. Once all
four references are present, the evaluator publishes the complete four-member
relation using each pair's intersection of realized training-time support.
No equality or tolerance rule over nominal budgets or realized endpoints is
introduced by reference availability.

## Work items

### 1. Uniform source-case population

The source-definition mapping is an orderless sample space. The population
fragment declares `uniform_task_basis_source_microbatches_v1`, one sampling
seed, one global `microbatches_per_optimizer_update`, and the source-owned
identity coordinates. A permutation-invariant uniform draw selects one case
for each global microbatch ordinal. Import order, JSON key order, member
ordinals, and presentation order cannot alter the draw. A singleton
configuration is the ordinary one-element sample space.

### 2. Separate ragged microbatch execution

One source draw prepares one complete ragged document and one literal header.
The selected encoder stream, epsilon-ZTC censored-encoder stream, and complete
decoder stream each use their own bounded continuation schedule. Spans own
disjoint output rows and recompute only their exact raw-input causal predecessor
intervals before the next draw. A carrier boundary never creates another
header, source, or logical document. Each source therefore keeps its native
ragged address, refinement rank, geometry, and runtime value width; there is no
cross-source maximum-rank padding, packet concatenation, stacking, or shape
bucket.

`execution.task_basis_document_continuation.physical_row_capacity` bounds one
raw-input continuation carrier. It never bounds or partitions the scientific
coefficient document.
It also bounds every H-rank intermediate that implements that carrier:
embedding cannot precede span selection, owned span outputs cannot be
concatenated into a whole-document hidden tensor, and epsilon-ZTC cannot form a
whole censored-stream QKV product before selecting candidate/K/V spans.
Every span contributes only its newly owned coefficient rows; exact receipts
reconstruct the one complete logical document. Production autoembedding,
metadata, graph fields, epsilon-ZTC, and their metrics are each evaluated once
for that document rather than once per span. The document's normalized
objective is divided by the global microbatch accumulation count before
backward. After all separately executed microbatches contribute, the sole
optimizer step occurs. Gradients and compact metric receipts compose; model
input tensors do not. The 65,536-row default changes neither the logical target
nor source sampling.

### 3. One objective, per-member metric dispatch

The primary objective is already source-generic: the shared
`basis_coefficient_document_metrics` document table computes coefficient error
in population-normalized coordinates before `c_out`. The joint loss is the
mean of the separately executed logical-microbatch objectives inside one
accumulation window, every draw using the same `alpha_*` weights. Raw task
coefficient metrics and named synthesis relations are measured after `c_out`.

Per-source loss weights, per-source learning rates, per-source RVQ
codebooks, or per-source loss terms are forbidden: any of these converts the
joint run back into four independent policies sharing a process, which is
the rejected shape. Uniform source sampling may not be retuned per source.
The declared statistical-class/resolution-band population sigmas are the
admitted coefficient preconditioning operands; document `support_rms` is not a
loss balance operand. The one global accumulation count changes optimizer
granularity, not source weight.

For measurement, `conditioned_task_basis_metric_relation` applies the selected
case's task metric functional once to each reconstructed logical document on
device. Only compact post-model metric receipts concatenate after execution,
keyed by sampled source-case name; source-named tables remain secondary
relations.

### 4. Haar standardization

Haar declares `R = 2, T = 0`, emits
`ExplicitChirpletCoefficientDocuments`, lowers them through
`lower_declared_chirplet_documents`, and uses the shared
`task_basis_encoder_packet`. Its empty temporal key is the ordinary empty
product, and its declared four-column task address is retained independently
of joint-packet padding.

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
normalized error before `c_out` is loss-bearing. Raw coefficient metrics and
source synthesis consume the restored row after `c_out`.

For Haar specifically, one source-owned policy record remains inside
`metadata_img`, carrying Q16 `log2(critical_epsilon)` and Q16
`child_logit_tail_mass`. Root placement is already exact in the source-owned
complete coefficient layout through each row's
`(basis_round, row, column, orientation)` task address. It is not duplicated as
one metadata record per causal root. The policy tag parses the already selected
Haar synthesis grammar; it does not select Haar or create a model branch.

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

Extend checkpoint evaluation to accept the same member composition: one
checkpoint, every member source evaluated with its identical sample
identities and policy coordinates, one report retaining per-member primary
relations plus the iso-wallclock baseline comparison of item 5 of the gate.

## Prohibitions carried forward

- No source-kind or modality value in any document, batch tensor, or model
  path; the sampler receipt supplies the source-case name for metric
  partitioning outside the neural sequence.
- No per-source model parameters, embedders, unembedders, heads, or
  codebooks. The joint run uses exactly the parameters the single-source
  runs use.
- No continuation span may resample or reprepare its logical source document,
  repeat its header, or acquire independent loss/metric ownership for overlap
  rows. The one global accumulation count denotes independent uniform source
  draws, never a per-source quota, repeated execution presented as another
  sample, or a same-shape tensor stack.
- The test embargo stands. Acceptance is training and evaluation runs with
  retained metric relations and figures — not test files. Nothing in this
  plan authorizes creating a test.
