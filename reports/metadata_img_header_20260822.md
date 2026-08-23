# metadata_img header: frozen registrations and corrected implementation record

## Historical correction and current implementation state (2026-08-22)

### [ / ] 2026-08-22 ABI supersession

Component-major and model-level scalar-order selection are deleted, not active
reference/candidate arms.  Prepacked archives retain the literal
`cell_major_component_minor` tag only as an I/O identity: missing or other
tags refuse/rebuild, never reinterpret.  Fixed-C coefficient projections are
also deleted.  The committed implementation takes per-document C from exact RVQ
geometry, applies shared B/3B channel-lane projections with learned recurrent
channel embedding/unembedding, and reduces to one attention token per brick.
Physical channel capacity is high-water storage only. Commits `30860d00`,
`571544de`, and `e6849430` contain this implementation and its mixed-C
workspace/API corrections.  This named `[ / ]` ablation has not constructed or
executed on an accelerator, so it is not evidence for the historical
registrations below.

The implementation has landed, but it does not satisfy the completed-header
claim in the frozen registration below.  It is a three-row, **174-token**
fixed-width base-256 literal carrier with zero active learned-RVQ stages, not
a complete learned ragged RVQ token series.  It emits only the first seven
declared fields; it does not establish that an eighth field is represented.

The 360-second M3 campaign **failed** its registered quality gate.  M3 is not
evidence that the trained path holds, and no replacement campaign has been
executed for the later metadata/dropout/capacity changes.

The estimator prefix is historically a per-document mean of raw metadata
embeddings.  That is a bag: it does not retain token, row, or stage order, and
must not be described as ordered-token-series conditioning.

The zero gauge-row observation is historical: it describes the committed
literal-carrier path that produced the M3 result.  It remains adverse evidence
against any claim that M3 established a transported gauge program.

Commit `5e223531` replaces that carrier with learned ragged RVQ metadata rows
and passes the complete ordered metadata token series into the A/B estimator
prefix.  Commit `5758964f` extends the shared per-document RVQ-prefix dropout
to those ragged metadata rows: their learned stage counts and any flagged exact
residual are recomputed at the selected prefix, and the existing metadata-RVQ
fit measure therefore covers that selected grammar.  Commit `6361ece3` makes
metadata workspace capacity source-owned: the data module combines three
standard framing rows with the source's one scalar public-row bound before
allocating the token arena.  Spinner declares one such row; current other
sources declare none.  The same commit emits spinner candidates as one flat
row relation, never a same-shape document raster batch.  These are source and
capacity corrections, not campaign evidence.  Recovered-program synthesis is
still absent, so spinner/gauge integration and chirp remain blocked.
Commit `7ed2a94f` additionally repairs Morton packing for ceiling partial
bricks and the modeltrue evaluator's metadata-capacity call; neither repair has
accelerator evidence yet.

Commit `6c8f2c02` also deletes the handwritten base-256/radix address embeddings
and uses one learned RVQ query with standard scale/Morton RoPE phases in the
learned atom contraction.  It has been statically reviewed but not executed;
no final positional admission claim follows from that source state.  The
historical base-256/radix finding remains in the record rather than being
silently converted into execution evidence.

Delta 3 of docs/dual-metadata-header-design.md: the metadata_img header
becomes a complete RVQ token series framing each document's sequence —
geometry, ordering law, knockout recipe operands (and gauge pose where
a gauge program exists) — and the hand-featurized geometry header
(sparsity_geometry_projection over field_geometry_log2) is deleted,
with the estimator field prefix sourced from the tokenized metadata
path instead.

## Consumer enumeration (pre-implementation)

sparsity_geometry_projection / field_geometry_log2 consumers, complete:
- sparse_multilod_model.py:171 (module init), :766 (sole use — field
  prefix header for both estimators), :1137/:1558 (workspace fills)
- sparse_multilod_indices_triton.py (workspace array + fill kernel)
No other consumer in src/, codec/, tools/.

## Registered expectations

M1 (inventory delta): after the change, the modeltrue spinner driver's
executed-module inventory shows (a) the widened metadata token span
(three descriptor rows per document: normalization, geometry+law,
recipe — geometry/recipe rows emitted with exact residual), and (b)
the ABSENCE of sparsity_geometry_projection (module deleted, zero
references). Estimator header rows come from pooled embeddings of the
document's metadata tokens through the encoder's existing metadata
embedding module — no new hand features anywhere.

M2 (document boundary immobility): modeltrue input-side videos remain
byte-identical after the change: modeltrue_input_gray.mp4 = 963,005 B,
modeltrue_input_iso.mp4 = 808,148 B (the header change must not touch
the coefficient serialization).

M3 (trained path holds; **FAILED in the corrected record above**): the 360s probe
(configs/sit_sparse_multilod_rvq_overfit_2min.json) under the
tokenized header lands in the post-purge band: GT >= 0.985, a_only >=
0.91 (mean over 8 draws), b_only/public reported per rate bucket with
mean AND std, no new failure class (no blacks, no checkerboards, no
crashes), post-run-review gate in full.

Gauge-pose row: registered as a hook — implemented if the spinner
batch plumbing exposes per-document gauge scalars within this session;
otherwise the row tag and residual-flag plumbing land now and the
source wiring is named as the follow-up. The current source-program wiring
satisfies only the packed-row part of that hook; it does not
yet recover the program for synthesis. Budget-law note: the recipe
row carries the operands as staged in the prepared batch; the
forward-time budget redraw remains execution state (budget law stays
model-side, never data configs).
