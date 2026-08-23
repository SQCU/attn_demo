# Cell-major and learned-metadata integration ledger

This is the live, diegetic implementation record for the integration order
approved on 2026-08-22.  It is part of the repository's account of what the
codec actually does, not a retrospective promise or a substitute for executed
end-to-end evidence.

> “i sign off on this integration order; write it as a literal diegetic
> document in the worktree somewhere and score each section with [ ] for
> unaddressed, [ / ] for partial completion, completion without review, or
> demotion of seemingly completed work to partial completion, and [ X ] for
> total completion. id like it if the full integration order up to and
> including the corrected reports are addressed.”
>
> — User, 2026-08-22

Status syntax is literal throughout this document:

- `[ ]` means unaddressed.
- `[ / ]` means partially implemented, implemented but not reviewed through
  the committed end-to-end path, or formerly presented as complete and now
  demoted after contradictory evidence.
- `[ X ]` means the implementation, review, committed execution, and report
  are all complete for that item.

No item earns `[ X ]` from source inspection alone.  All source and
configuration must be committed before execution.  No test may be added and
pytest may never be invoked.  Evidence comes from the repository's existing
end-to-end deployment and evaluation paths plus admitted metric spaces.

### [ / ] 2026-08-22 directive supersession

Later 2026-08-22 direction deletes component-major/model scalar-order and
fixed-C projections rather than comparing or preserving them.  Archive
`scalar_order` survives only as the literal `cell_major_component_minor` I/O
identity; missing or other tags refuse/rebuild.  The replacement has one
cell-major prefix law, exact RVQ geometry-derived per-document C, shared B/3B
channel-lane projection, learned recurrent channel embedding/unembedding, and
one attention token per retained brick.  Channel capacity is high-water storage
only.  The recurrence is a named `[ / ]` ablation, not baseline admission.
Commits `30860d00`, `571544de`, and `e6849430` contain the implementation and
its mixed-C workspace/API corrections.  The work is committed and statically
reviewed, but has not constructed or executed on an accelerator, so all new
implementation claims remain `[ / ]`.
Earlier candidate/reference and fixed-C language below is historical
unless explicitly superseded by sections 1–3; it is not a live plan.

## [ X ] 0. Freeze the signed integration order

The order is:

1. delete component-major/model scalar-order selection and make the sole
   cell-major partial-row law explicit;
2. make archive format identity and rebuild/refusal behavior honest;
3. replace fixed-C coefficient projections with dynamic per-document channel
   lanes without increasing attention-token count;
4. replace the fixed digit-literal metadata detour with learned ragged RVQ
   token series;
5. condition estimators on the ordered series rather than a pooled bag;
6. remove hand-written byte/radix address features from network inputs;
7. carry source-owned gauge and chirp programs through the same learned token
   boundary and integrate their coefficient mechanics as named ablations;
8. correct every report whose completion claim exceeds the implementation or
   evidence.

The variable-width B=5/B=10 brick law is not part of this order.  Physical
brick width remains model-owned and constant across scales, one retained
physical brick remains one content token, and the four-child law remains
intact.

## [ / ] 1. Sole cell-major sparse scalar law

The sole scalar law is:

```text
approximation row: [brick, cell, channel]
detail row:        [brick, cell, orientation, channel]

approximation_column = cell * C + channel
detail_column = cell * (3 * C) + orientation * C + channel
```

Component-major/cell-minor and `model.coefficient_serialization.scalar_order`
are deleted, not retained as a reference/candidate choice.  A scalar prefix
under component-major cannot retain a partial cell vector without a forbidden
support mask; cell-major makes every live cell's complete vector contiguous.

Completion requires all of the following:

- [ / ] no model or public-data scalar-order operand, specialization, or
  component-major branch remains;
- [ / ] fixed/open-depth sparse producers, inverse views, and counted metrics
  use the sole law;
- [ / ] open-depth analytic, point/text contribution, child-moment, spinner,
  fixed-to-counted, and any other sparse producer use the same law;
- [ / ] sparse inverse projection and bounded display export consume the same
  law;
- [ / ] `valid_counts` metrics are wired to demonstrate complete
  live-component coverage for
  partial approximation and detail rows;
- [ / ] no wider coalesced content rows, per-scale Python coefficient object
  graph, or capacity mask was introduced.  Commit `6361ece3` supersedes
  spinner's former `frames=[]; torch.stack(frames)` analysis with one flat,
  doc-major, source-owned device pixel carrier and vectorized coefficient
  analysis.  The bounded transient raster remains source-local and is not a
  dense data-module publication; execution evidence is still required.

The current implementation is committed and statically reviewed, including
mixed-C reconstruction and width-changing workspace replay.  It has not run
through an accelerator producer/inverse/evaluation transaction, so it stays
`[ / ]`.

## [ / ] 2. Serialization and artifact identity

Cell-major is the sole in-memory ABI, not a model serialization choice.

Completion requires:

- [ / ] archives carry the literal `cell_major_component_minor` tag only as
  artifact identity; it is not exposed through model/layout/public data APIs;
- [ / ] archive readers refuse missing or other tags, requiring rebuild rather
  than reinterpretation;
- [ / ] runtime-generated analytic archives remain reusable because they store
  source artifacts rather than prepacked coefficient rows;
- [ / ] old component-major or untagged prepacked archives rebuild or refuse at
  the artifact boundary.

No archive rebuild/refusal path has been executed on the committed source.

## [ / ] 3. Dynamic-C shared lane projection

Fixed-C projection banks are deleted.  Physical coefficient rows retain a
high-water channel capacity, but actual C is taken per document from exact RVQ
geometry.  The shared B/3B input/output projection banks operate on channel
lanes, use learned recurrent channel embedding/unembedding, and reduce back to
exactly one content token per retained physical brick before attention. No
per-channel attention token, capacity mask, or support tensor is admitted.

The implementation is `[ / ]`: commits `30860d00`, `571544de`, and `e6849430`
remove fixed-C parameter and constructor authority, use exact per-document C,
and replay token/model/loss workspaces when physical channel width changes.
Commit `1f9fc4eb` corrects projection accounting to charge channel-lane rows,
including direct, tied, independent, and factorized banks.  The recurrence is
a named ablation and not baseline admission; no accelerator performance or
quality claim is recorded.

## [ / ] 4. Learned ragged metadata image header

Demotion reason: commits `f25c74ab`, `573e1430`, and `5922f0e6` removed one
geometry projection and added header rows, but the completed-looking carrier
is a zero-stage, fixed-width base-256 literal expansion.  Three header rows
cost 174 tokens, only the first seven fields are emitted, and the resulting
360-second campaign failed its registered M3 quality gate.

The corrected carrier uses the existing integer metadata RVQ grammar:
learned joint-vector stages first, with exact sparse residual literals only
where bitstream parsing requires exact recovery.  Stage-prefix dropout selects
a shorter learned representation and recomputes the residual against that
prefix; arbitrary body-coordinate distortion is not used.

Completion requires:

- [ / ] delete the special fixed eight-byte-per-field header vocabulary and its
  encoder/decoder helpers in a committed supersession;
- [ / ] tokenize normalization, geometry/order, recipe, and optional source
  extension rows with active learned RVQ stages;
- [ / ] retain exact residuals for parser-critical rows without demoting the
  learned stages to zero;
- [ / ] use ragged row/document offsets and one device logical token terminal;
- [ / ] treat arena capacity as storage only, with grow-and-replay at the outer
  boundary rather than semantically padded header documents;
- [ / ] charge every emitted metadata token in evaluation;
- [ ] measure exact parser recovery plus semantic recovery and downstream
  quality across active RVQ stage counts and prefix dropout.

Commit `5e223531` removes the base-256 carrier and emits every framed row
through the configured learned RVQ stages, followed by exact residuals where
requested.  Commit `6c8f2c02` adds the opaque source-row extension.  Commit
`6361ece3` replaces the fixed four-row reservation with the selected source's
one declared public-row bound plus the three framing rows; it converts that
bound and the model's maximum per-row token count into workspace storage for
all three execution layouts.  Spinner declares one source row and the current
analytic, chain, and video sources declare zero.  The public execution entry
receives that source-owned capacity while its existing outer row-arena
grow-and-replay remains the only replay path; public decode derives its bound
from emitted ragged document offsets.  This has not run, and no dynamic source
with a different declared bound has been exercised, so the item remains
partial.

## [ / ] 5. Ordered header conditioning for the estimators

Demotion reason: the coefficient encoder and decoder receive a metadata token
prefix, but the A/B field estimators receive one raw-embedding mean per
document.  That bag discards row framing, token order, stage order, and the
distinction between geometry, recipe, and gauge program rows.

Completion requires:

- [ / ] pass the complete ragged metadata token series and its document offsets
  into each estimator prefix;
- [ / ] preserve causal header-before-field ordering without copying a header
  into every content row;
- [ / ] remove `_metadata_header_states` mean pooling;
- [ / ] expose full-series header states in execution receipts;
- [ ] demonstrate estimator behavior across learned-stage prefix dropout.

The full series and live ragged terminal are present in commit `5e223531`.
Unused arena slots are excluded from document terminals and observation
charging.  No estimator-quality or prefix-dropout campaign has executed.

## [ / ] 6. Remove handwritten address payloads

Demotion reason: the former geometry projection is gone, but the epsilon-ZTC
field network still decomposes exact `(scale, Morton ordinal)` integers into
base-256 digits, embeds the digits, and projects the resulting hand-authored
address feature.  Therefore the claimed global positional purge is incomplete.

Completion requires:

- [ / ] remove the counted and non-counted byte/radix position embedding paths
  from the field RVQ/estimator;
- [ / ] keep scale and Morton ordinal only as exact execution operands for
  canonical ordering, routing, joins, ordinary Q/K position operators, and
  scatter/gather;
- [ / ] use metadata RVQ tokens to explain serialization, aspect ratio, ordering
  law, and any document gauge in context;
- [ / ] do not replace the byte path with bit vectors, additive coordinate
  projections, elementwise content distortions, or per-position tables;
- [ / ] audit encoder, decoder, A estimator, B estimator, public decoder, and
  evaluation paths rather than stopping at the coefficient encoder.

Commit `6c8f2c02` deletes both handwritten byte/radix embedding modules.  One
learned RVQ query is split into scale and Morton halves, transformed only by
the contextualizer's configured standard RoPE phases, and contracted with
learned code atoms.  Scale and ordinal remain route/layout operands and the
field query's ordinary positional geometry; they are not added to content as
numeric payloads.  Static source-shape for this tranche moved from 6 files,
92 definitions, 88 normalized behaviors, and 83 call edges to 4/80/78/82,
with no selected finding.  The generated historical lowering receipt is stale,
old checkpoints require migration or retraining for the new learned query,
and no end-to-end recovery result exists.

## [ / ] 7. Source-owned gauge and chirp programs

Demotion reason: gauge and chirp coefficient mechanics and several useful
ablation artifacts exist, but the modeltrue sparse path does not carry them.
Spinner records pose in a Python list, `prepare_ground_truth_batch` never
passes `gauge_pose`, and the always-present public gauge row is therefore zero.
Some chirplet registrations were also refuted or numerically degenerate and
cannot serve as admission evidence.

Completion requires:

- [ / ] selected dataset modules publish opaque, packed, device-resident public
  metadata rows without adding named source axes to shared data/model/trainer
  interfaces;
- [ / ] spinner pose is derived in batched device tensors rather than a Python
  per-document list;
- [ ] gauge/chirp operands used by coefficient analysis are the same public
  program represented by learned metadata tokens and recovered for synthesis;
- [ / ] no pose, rate, aspect, Morton bit, or gauge vector is added elementwise
  to content embeddings;
- [ ] identity, gauged lifting, and chirp/cascade families remain explicit
  named ablations under matched rate and wallclock;
- [ X ] the v1 refutations and v2 partial confirmations remain visible rather
  than being rewritten as universal wins;
- [ / ] source preparation exposes only sparse coefficient documents plus the
  compact public metadata program across the shared boundary.

Commit `6c8f2c02` introduces `PackedSourceMetadataProgram`.  Non-spinner
sources publish zero rows; spinner publishes one exact-residual tag-4100 row
per document with int64 theta/shear literals at 1/256 precision.  Those same
literals, not a second Python pose authority, drive rendering.  This does not
complete the section: commit `6361ece3` has removed same-shape frame stacking
in favor of a flat Triton-rendered doc-major transient carrier, but its
analysis is still ordinary Haar, decoded metadata does not drive synthesis,
and no selected sparse source consumes a chirp or gauged-lifting program.
Commit `7ed2a94f` corrects the spinner's Morton source/destination relation for
ceiling partial bricks and supplies source-owned metadata capacity to its
modeltrue evaluator.  Component-major is now deleted; its partial-prefix loss
is retained only as the adverse reason a mask/support ABI was not added.  The
sole cell-major law makes each valid prefix cell-complete.

## [ / ] 8. Correct implementation and evidence reports

Demotion reason: current reports describe the metadata image header, gauge
transport, global positional purge, and chirplet integration more strongly
than the source and scored campaigns support.

Completion requires:

- [ / ] record the sole cell-major/dynamic-C contract without inventing an
  admission comparison;
- [ X ] mark metadata M3 as failed and describe the 174-token literal carrier,
  seven-field truncation, and zero gauge row;
- [ / ] correct the estimator-header claim from “token series” to the historical
  bag mean, then record its actual replacement when completed;
- [ X ] correct the positional audit to include the historical field byte/radix
  embedding and the unexecuted learned-RoPE replacement;
- [ X ] distinguish gauge/chirp mechanism demonstrations from modeltrue token
  integration;
- [ X ] preserve every refuted or degenerate registered prediction in the
  report rather than deleting adverse evidence;
- [ ] attach commit IDs, execution recipes, artifact locations, metric rows,
  and user acceptance verdicts to every `[ X ]` campaign item.

Commits `5e223531`, `6c8f2c02`, `5758964f`, `6361ece3`, and `7ed2a94f` correct
`reports/metadata_img_header_20260822.md`,
`docs/dual-metadata-header-design.md`,
`reports/gauged_truncation_20260821.md`,
`reports/chirplet_lifting_20260821.md`, and
`docs/bricks-per-scale-design.md`.  They retain the failed and degenerate
results and distinguish current source state from execution evidence.  The
three admission-result receipts and user verdicts do not exist yet.

## Execution and review ledger

Each implementation tranche follows this sequence:

1. inspect the tree for unauthorized tests;
2. commit the complete non-ignored worktree;
3. execute only the committed source/configuration through existing
   end-to-end paths;
4. preserve an executed rejection in its own labeled commit before a separate
   removal or supersession commit;
5. compare the changed source tranche with its pre-edit source-shape snapshot;
6. inspect every cited structural finding and quotient only genuine duplicate
   behavior;
7. update this ledger from `[ ]` to `[ / ]` or `[ X ]` in a separate evidence
   commit.

Parallel workers may prepare independent source tranches, configuration and
metric work, or report corrections.  They may not execute uncommitted source,
add tests, invoke pytest, introduce dataclasses, change the baseline without
the admission gate, or bypass source-owned sampling and packed ragged ABIs.

### 2026-08-22 committed review receipt

- `b5259b45` froze this signed order before implementation.
- `5e223531` committed cell-major fixed/open-depth mechanics and the learned,
  ragged, ordered metadata carrier before any execution.
- `6c8f2c02` committed the matched campaign configurations and metric,
  source-owned metadata program, handwritten-address removal, report
  corrections, and integration-review fixes before execution.
- `c8756c8a` recorded the first evidence ledger and its explicit blockers.
- `5758964f` committed ragged metadata stage-prefix dropout, the sparse
  checkpoint admission receipt surface, and direct spinner candidate staging
  before execution.
- `6361ece3` committed source-owned metadata-capacity propagation through
  execution/export/evaluation paths and the flat Triton spinner renderer before
  execution.
- `7ed2a94f` committed the missing modeltrue capacity call, correct
  Morton-ordinal partial-row scatter, ledger reconciliation, and the five
  corrected reports before execution.
- `30860d00` deleted component-major/model scalar-order and fixed-C projection
  architectures, retired the fixed-C LogSNRCat/probe surfaces, and committed
  the shared runtime channel-lane ABI.
- `571544de` lowered channel order into one learned C-independent GRU relation
  and made token/model/loss workspaces replay when physical row width changes.
- `e6849430` removed the ignored fixed-width constructor operands from the
  production and reference codec APIs.
- `e4863b6b` preserved the first executed lane-accounting reporter, whose
  direct-bank path failed because it still assumed an independent backend.
- `1f9fc4eb` corrected that reporter for direct, tied, independent, and
  factorized runtime channel-lane banks before its successful rerun.
- The unauthorized-test scan was empty before the implementation commits;
  no test was added and pytest was not invoked.
- The committed backend-free configuration composer loaded the three mandatory
  channel-agnostic arms: spinner, analytic dragon, and mixed dragon+text.  Each
  resolved to 600 seconds, `cells_per_brick=16`, variable depth, its registered
  source identity, and no `coefficient_channels` or model/archive
  `scalar_order` key.  This is a composition receipt, not typed construction
  or campaign evidence.
- The committed projection-accounting relation executed for direct, tied,
  independent, and factorized B/3B banks.  With illustrative lane row counts
  `(6, 27)`, direct/tied/independent each reported four actual matmul launches;
  factorized reported eight strip+basis launches.  The first direct-bank
  failure remains preserved in `e4863b6b` rather than being erased.
- Typed model-configuration construction could not start because this local
  `.venv` has no `triton` module.  This is an environment blocker, not a passed
  model-construction result.
- The exact 11-file channel-agnostic source-shape comparison moved from 212
  definitions/202 normalized behaviors/146 call edges to 232/222/171, with
  832 added lines.  It reports `MEANDERING_QUA_MEANDERING`, two residual
  `LOOP_SCHEDULER` findings in the selected legacy data surface, and existing
  large-module/thicket findings.  The new `learned_channel_sequence.py` has an
  absolute 5-definition/5-behavior/1-edge scan with no finding after its Python
  loop was replaced by one resident GRU call.  The measured growth buys mixed-C
  packet geometry, lane gather/reduce/scatter, and one-token-per-brick
  projection mechanics; it remains visible structural debt.
- The spinner/metadata-capacity static source-shape scan has no valid
  pre-change snapshot.  Its current absolute scan covers
  `spinner_sparse_documents.py`, `sparse_multilod_autoencoding.py`,
  `sit_capacity_execution.py`, `sit_sparse_multilod_checkpoint_evaluation.py`,
  `sparse_multilod_model.py`, and `spectral_image_tokenizer_encoder.py`: 5,279
  lines, 124 definitions, 114 normalized behaviors, and 89 quotient (90 raw)
  call edges.  It reports `MEGAFILE_GRAVITY`, `FUNCTION_THICKET`, existing
  `BEHAVIOR_COSPLAY` among coefficient-program lifecycle methods,
  `FUNCTION_LEDGER`, `POSITIONAL_SWAMP`, `LOOP_SCHEDULER`, and
  `CONTROL_THICKET`; direction is unknown without a baseline and the findings
  are structural review obligations, not execution evidence.
- This host is Darwin and exposes no `nvidia-smi`.  The three matched
  accelerator series, parser/semantic recovery sweep, structured-projection
  speedup, generated lowering receipt, checkpoint migration, and user
  acceptance gates remain outstanding.
