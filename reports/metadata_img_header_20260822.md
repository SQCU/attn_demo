# metadata_img header completion: registrations (frozen before implementation)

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

M3 (trained path holds): the 360s probe
(configs/sit_sparse_multilod_rvq_overfit_2min.json) under the
tokenized header lands in the post-purge band: GT >= 0.985, a_only >=
0.91 (mean over 8 draws), b_only/public reported per rate bucket with
mean AND std, no new failure class (no blacks, no checkerboards, no
crashes), post-run-review gate in full.

Gauge-pose row: registered as a hook — implemented if the spinner
batch plumbing exposes per-document gauge scalars within this session;
otherwise the row tag and residual-flag plumbing land now and the
source wiring is named as the follow-up. Budget-law note: the recipe
row carries the operands as staged in the prepared batch; the
forward-time budget redraw remains execution state (budget law stays
model-side, never data configs).
