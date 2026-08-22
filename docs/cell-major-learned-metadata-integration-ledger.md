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

## [ X ] 0. Freeze the signed integration order

The order is:

1. repair coefficient scalar order and partial-row semantics;
2. make serialization identity and artifact compatibility honest;
3. compare the named cell-major ablation with the planar reference on three
   distributions under matched wallclock or FLOPs;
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

## [ ] 1. Cell-major coefficient scalar order

The candidate scalar law is:

```text
approximation row: [brick, cell, channel]
detail row:        [brick, cell, orientation, channel]

approximation_column = cell * C + channel
detail_column = cell * (3 * C) + orientation * C + channel
```

The existing reference is component-major/cell-minor.  For a full row and an
unrestricted dense projection the two are column permutations.  For a partial
row, the existing counted ABI's `column < valid_count` prefix is semantically
wrong under the reference order: it admits early component planes and drops
later components of live cells.  Cell-major makes every live cell's complete
coefficient vector a contiguous prefix.  It also places correlated components
together for structured 2:4, factorized, and block-scaled projections.

Completion requires all of the following:

- [ ] model-owned scalar-order configuration in the complete default model
  configuration, with explicit planar reference and cell-major candidate;
- [ ] fixed-depth `CoefficientBatch` pack, unpack, rectangular-patch, and
  Morton-chunk paths use the declared scalar order;
- [ ] open-depth analytic, point/text contribution, child-moment, spinner,
  fixed-to-counted, and any other sparse producer use the same law;
- [ ] sparse inverse projection and bounded display export consume the same
  law;
- [ ] `valid_counts` metrics demonstrate complete live-component coverage for
  partial approximation and detail rows;
- [ ] no same-shape document stacking, wider coalesced content rows, per-scale
  Python object graph, or capacity mask is introduced.

## [ ] 2. Serialization and artifact identity

Scalar order is architecture-defining serialization, not an undocumented
projection convention.

Completion requires:

- [ ] one model-owned scalar-order value in
  `model.coefficient_serialization`, without Python fallback defaults;
- [ ] public field metadata identifies the coefficient scalar law;
- [ ] fixed-depth layouts and open-depth sources cannot silently reinterpret
  planar storage as cell-major storage;
- [ ] runtime-generated analytic archives remain reusable because they store
  source artifacts rather than prepacked coefficient rows;
- [ ] genuinely prepacked archives expose native order and are rebuilt or
  refused at the artifact boundary when it disagrees with the model;
- [ ] old checkpoints remain explicitly bound to their original order.

## [ ] 3. Cell-major end-to-end admission campaign

The current planar order is the explicitly approved reference.  Cell-major is
a named candidate until three increasingly complex distributions pass user
acceptance gates.

The matched series are:

1. procedural spinner, including gray and chromatic arms;
2. analytic dragon;
3. mixed dragon plus text/multiaspect documents.

The metric space records:

- [ ] live-scalar coverage after the counted valid-prefix operation;
- [ ] per-channel and per-orientation retained energy on partial bricks;
- [ ] reconstruction correlation and histogram W1;
- [ ] route row rate, coefficient-token rate, and charged metadata rate;
- [ ] quality versus wallclock, throughput, and peak device memory;
- [ ] matched reference/candidate configuration, sample identities, execution
  recipe, and evaluation profiles.

Cell-major admission requires complete partial-row coverage and a measured
quality-versus-wallclock speedup on the structured projection path.  Until all
three series are accepted, the default reference remains closed.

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

- [ ] delete the special fixed eight-byte-per-field header vocabulary and its
  encoder/decoder helpers in a committed supersession;
- [ ] tokenize normalization, geometry/order, recipe, and optional source
  extension rows with active learned RVQ stages;
- [ ] retain exact residuals for parser-critical rows without demoting the
  learned stages to zero;
- [ ] use ragged row/document offsets and one device logical token terminal;
- [ ] treat arena capacity as storage only, with grow-and-replay at the outer
  boundary rather than semantically padded header documents;
- [ ] charge every emitted metadata token in evaluation;
- [ ] measure exact parser recovery plus semantic recovery and downstream
  quality across active RVQ stage counts and prefix dropout.

## [ / ] 5. Ordered header conditioning for the estimators

Demotion reason: the coefficient encoder and decoder receive a metadata token
prefix, but the A/B field estimators receive one raw-embedding mean per
document.  That bag discards row framing, token order, stage order, and the
distinction between geometry, recipe, and gauge program rows.

Completion requires:

- [ ] pass the complete ragged metadata token series and its document offsets
  into each estimator prefix;
- [ ] preserve causal header-before-field ordering without copying a header
  into every content row;
- [ ] remove `_metadata_header_states` mean pooling;
- [ ] expose full-series header states in execution receipts;
- [ ] demonstrate estimator behavior across learned-stage prefix dropout.

## [ / ] 6. Remove handwritten address payloads

Demotion reason: the former geometry projection is gone, but the epsilon-ZTC
field network still decomposes exact `(scale, Morton ordinal)` integers into
base-256 digits, embeds the digits, and projects the resulting hand-authored
address feature.  Therefore the claimed global positional purge is incomplete.

Completion requires:

- [ ] remove the counted and non-counted byte/radix position embedding paths
  from the field RVQ/estimator;
- [ ] keep scale and Morton ordinal only as exact execution operands for
  canonical ordering, routing, joins, ordinary Q/K position operators, and
  scatter/gather;
- [ ] use metadata RVQ tokens to explain serialization, aspect ratio, ordering
  law, and any document gauge in context;
- [ ] do not replace the byte path with bit vectors, additive coordinate
  projections, elementwise content distortions, or per-position tables;
- [ ] audit encoder, decoder, A estimator, B estimator, public decoder, and
  evaluation paths rather than stopping at the coefficient encoder.

## [ / ] 7. Source-owned gauge and chirp programs

Demotion reason: gauge and chirp coefficient mechanics and several useful
ablation artifacts exist, but the modeltrue sparse path does not carry them.
Spinner records pose in a Python list, `prepare_ground_truth_batch` never
passes `gauge_pose`, and the always-present public gauge row is therefore zero.
Some chirplet registrations were also refuted or numerically degenerate and
cannot serve as admission evidence.

Completion requires:

- [ ] selected dataset modules publish opaque, packed, device-resident public
  metadata rows without adding named source axes to shared data/model/trainer
  interfaces;
- [ ] spinner pose is derived in batched device tensors rather than a Python
  per-document list;
- [ ] gauge/chirp operands used by coefficient analysis are the same public
  program represented by learned metadata tokens and recovered for synthesis;
- [ ] no pose, rate, aspect, Morton bit, or gauge vector is added elementwise
  to content embeddings;
- [ ] identity, gauged lifting, and chirp/cascade families remain explicit
  named ablations under matched rate and wallclock;
- [ ] the v1 refutations and v2 partial confirmations remain visible rather
  than being rewritten as universal wins;
- [ ] source preparation exposes only sparse coefficient documents plus the
  compact public metadata program across the shared boundary.

## [ / ] 8. Correct implementation and evidence reports

Demotion reason: current reports describe the metadata image header, gauge
transport, global positional purge, and chirplet integration more strongly
than the source and scored campaigns support.

Completion requires:

- [ ] record the cell-major reference/candidate contract and all three
  admission results;
- [ ] mark metadata M3 as failed and describe the 174-token literal carrier,
  seven-field truncation, and zero gauge row;
- [ ] correct the estimator-header claim from “token series” to the historical
  bag mean, then record its actual replacement when completed;
- [ ] correct the positional audit to include the field byte/radix embedding;
- [ ] distinguish gauge/chirp mechanism demonstrations from modeltrue token
  integration;
- [ ] preserve every refuted or degenerate registered prediction in the
  report rather than deleting adverse evidence;
- [ ] attach commit IDs, execution recipes, artifact locations, metric rows,
  and user acceptance verdicts to every `[ X ]` campaign item.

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
