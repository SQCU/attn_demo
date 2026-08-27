# Joint-source acceptance revision plan

## Authority

`docs/literal-metadata-coefficient-sequence-revision-plan.md` already states
the representational claim under test:

> The four immediately required signatures are applications of this one
> construction, not four source or model cases.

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
training run whose every update batch contains documents from all four
sources through one model, one optimizer, and one policy distribution, with
loss decreasing and evaluation improving on all four inside that single run.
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
2. Every update batch contains documents from every declared source,
   allocated by the declared population composition. No update is
   single-source, no source is presented in its own phase, epoch block, or
   curriculum stage.
3. Telemetry retains the complete-document
   `total_coefficient_mse` objective (and the other shared document metric
   columns) partitioned by source membership, and each source's column
   descends over the run. The production embedding/unembedding diagnostic
   remains selected-to-selected and retains
   `selected_autoencoding_coefficient_mse` separately.
4. Initial/middle/final checkpoints of that run, evaluated with the existing
   identical-identity checkpoint series, improve every source's primary
   coefficient-task metrics from initial to final. Secondary named
   presentations (audio waveform, haar plane, pulse-echo range–Doppler–beam
   animation) are per-source evidence, not the pass criterion.
5. Under the existing iso-comparison rule in `AGENTS.md`, the joint
   checkpoint is compared per-source against the standalone single-source
   baselines at matched wallclock. The joint run is not required to beat
   every baseline, but the comparison must be retained and reported; a
   collapse on any source is a finding, not something to hide by re-running
   that source alone.

A report of the form "N passing runs, one per field kind" must be refused as
not testing the claim.

## Work items

### 1. Composite training population

Add a declared population composition: a configuration fragment listing the
member sources, each with its dataset, source-sampling, and identity-cycle
fragments, plus per-update document allocation counts. The trainer opens
every member source once, and each update prepares every member's allocated
documents. Source order within the concatenated batch is the declared member
order; it is data layout, not semantics. The single-source configuration
remains the degenerate one-member case — there is no separate joint code
path.

### 2. Cross-source batch concatenation

Concatenating prepared encoder packets is already almost free:
geometry-record documents are ragged and self-describing, values pad to the
batch scalar capacity, and `pack_product_refinement_indices` packs graph
indices. The one real gap is the task-address relation:
`PackedBasisRows.addresses` is dense per batch while sources declare
different address ranks (audio 4; pulse-echo block + four frequency + four
chirp-rate coordinates; haar its own). Concatenation pads to the batch maximum address
rank with each document's declared address-column count carried in its
geometry — declared, never inferred from tensor width, and never embedded.
Task addresses remain source-side operands for alignment, synthesis, and
metrics only.

Logical-document authority is retained across physical cover execution. At
the start of one optimizer update, every configured cursor lane samples and
prepares its logical document exactly once, and the coefficient-node cover
relation is grouped exactly once from that complete target. Cover ordinals
are then interleaved across the retained documents and partitioned into
bounded execution tranches. Every cover in a tranche is an independent
ragged physical document passed to `pack_basis_encoder_packets`; no
same-shape stacking, source branch, row deletion, or target truncation is
introduced by this physical schedule.

The bound is the pure-data execution operand
`execution.task_basis_covers.maximum_physical_documents_per_model_call`.
It limits only the number of physical cover documents in one differentiable
model call. Every retained cover contributes its exact coefficient and
selected-production-autoembedding receipt, all tranches accumulate gradients
under the one shared objective, exhaustive receipts reconstruct each complete
logical document, and only then does the sole optimizer step occur.
The current task-basis execution defaults used by the H200 run declare one
physical cover document per differentiable model call, a grouped-cover target
row capacity of 65,536, and `backbone_activation_recomputation: false`. These
are explicit physical execution operands selected below the measured
131,072-row failure point; none licenses a Python fallback or any change to the
logical target. Exhaustive ownership makes the cover objective and complete-row
receipts exact. It does not claim that one cover has the activations of a
monolithic full-prefix forward: its model context is the cover's transmitted
conditioning and ancestor closure.

### 3. One objective, per-member metric dispatch

The primary objective is already source-generic: the shared
`basis_coefficient_document_metrics` document table under each document's
declared normalization. The joint loss is the existing loss expression over
the whole mixed batch — the mean over all documents, every source entering
through the same `alpha_*` weights.

Per-source loss weights, per-source learning rates, per-source RVQ
codebooks, or per-source loss terms are forbidden: any of these converts the
joint run back into four independent policies sharing a process, which is
the rejected shape. If one source dominates the batch objective, the
admitted remedies are the declared allocation counts and the declared
per-document normalization — both configuration operands, not new model or
loss structure.

For measurement, `measure_task_policy_outputs` applies each member's task
metric relation to that member's sub-batch; the shared document tables
concatenate across members (they share the schema), and source-named tables
remain per-member secondary relations.

### 4. Haar standardization

Haar declares `R = 2, T = 0`, emits
`ExplicitChirpletCoefficientDocuments`, lowers them through
`lower_declared_chirplet_documents`, and uses the shared
`task_basis_encoder_packet`. Its empty temporal key is the ordinary empty
product, and its declared four-column task address is retained independently
of joint-packet padding.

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
  path; member identity for metric partitioning derives from document
  membership in the composed batch, not from a tag inside the sequence.
- No per-source model parameters, embedders, unembedders, heads, or
  codebooks. The joint run uses exactly the parameters the single-source
  runs use.
- No physical-cover call may resample or reprepare its logical source
  document. `documents_per_update > 1` denotes independent ragged logical
  documents, never repeated covers of one preparation and never a
  same-shape tensor stack.
- The test embargo stands. Acceptance is training and evaluation runs with
  retained metric relations and figures — not test files. Nothing in this
  plan authorizes creating a test.
