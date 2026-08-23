# Gauged truncation demonstration: registration and results

## Integration correction and current implementation state (2026-08-22)

### [ / ] 2026-08-22 coefficient ABI supersession

The current committed sparse ABI deletes component-major/model scalar-order and
fixed-C projections.  It has one cell-major prefix law, archive-only
`cell_major_component_minor` refusal/rebuild identity, per-document C from
exact RVQ geometry, shared B/3B lane projection with learned recurrent channel
embedding/unembedding, and one attention token per retained brick. Channel
capacity remains storage only. Commits `30860d00`, `571544de`, and `e6849430`
contain this implementation and its mixed-C workspace/API corrections.  This
named ablation remains `[ / ]` because it has not constructed or executed on
an accelerator; it does not alter the mechanics-only status of this report.

This report demonstrates coefficient-space gauged lifting, truncation, and a
real-AE inventory path.  It does **not** demonstrate modeltrue gauge-token
integration.  The historical committed path supplied no `gauge_pose` to
`prepare_ground_truth_batch`, so its public gauge row was zero; that fact and
P-G1's refutation remain controlling adverse evidence.

After commit `5e223531`, commits `5758964f` and `6361ece3` complete the
current source-side header plumbing: RVQ-prefix dropout is expanded through
ragged metadata rows, and the metadata arena uses the source-declared public
row bound plus the three standard framing rows.  Spinner declares one device
resident exact-residual pose row per document; current other sources declare
zero.  The same 1/256 pose literals drive spinner rendering and enter learned
ragged RVQ metadata framing.  Spinner now emits flat candidate rows without a
same-shape document raster batch.  No decoded token program is recovered for
gauged synthesis, and no campaign has executed this path.  The receipt-level
gauge metadata below therefore remains mechanics evidence, not proof of
end-to-end token transport.
Commit `7ed2a94f` repairs ceiling-partial Morton packing and the modeltrue
spinner capacity call; it supplies no missing recovery or synthesis result.

## Registered predictions (committed BEFORE any run, 2026-08-21)

Baseline facts on record: identity-basis mid-anchor retained rows swing
with pose (428-507 aligned -> ~2,740 full shear); the gauge is an exact
lattice permutation (Paeth three-shear + signed 90-degree permutation),
invertible and Parseval-exact per the 2026-08-20 gauged-carrier pilot.

- P-G1: at the mid anchor (3e-2), gauged-basis ZTC retained rows are
  pose-FLAT — near the aligned-pose 428-507 level at ALL poses —
  versus the identity basis's 428 -> ~2,740 swing.
- P-G2: at MATCHED row budget (both bases capped at the identity-
  aligned level), the identity-basis truncation video shatters at
  off-axis poses in AXIS-ALIGNED blocky artifacts, while the gauged
  truncation degrades ALONG THE CONTENT'S POSE (artifacts tracking
  shear/rotation) — scored from videos/kymographs viewed AND by
  per-frame coefficient MSE + hist-W1 series (gauged strictly better
  off-axis, equal at aligned poses).
- P-G3: gauged coefficient documents flow through the real-AE arm with
  the IDENTICAL module inventory and zero mechanism changes
  (basis-indifference of the machinery); output is the same class of
  init-contractive speckle; the gauge program (theta, shear per frame)
  rides as header-operand metadata beside the stream, never in payload.

## Results (runs on ws-2; figures/evidence_mirror/gauged_truncation/)

**P-G1: REFUTED.** Gauged mid-anchor rows are NOT pose-flat: 428 ->
5,436 total (interior-only 4 -> 1,418, vs identity interior 4 ->
1,114). Mechanism: the board is rendered with per-pose anti-aliasing
(2x supersample + pool), so posed content is not lattice-transportable;
the exact permutation canonicalizes GEOMETRY, not SAMPLING — pose-
dependent aliasing residue populates fine-scale edge cells (plus wrap
seams at borders). The registered premise over-extended the pilot's
exact-transport result (valid for coarsest-cell translations) to
resampled rotations.

**P-G2: CONFIRMED, both halves.** At matched budget (507 rows,
identity-aligned level): equal at aligned poses (MSE 0.00000 both,
frames 0 and 96); gauged strictly better on 190/190 off-axis frames —
MSE 0.0088 vs 0.0392 (4.4x), hist-W1 0.0177 vs 0.0466 (2.6x). Viewed
kymographs: identity-budget shows blocky AXIS-ALIGNED coarsening
exactly in the curved (off-pose) trajectory regions; gauged-budget is
near-indistinguishable from gt through the whole schedule at the same
row budget — degradation tracks the content's pose, as registered.

**P-G3: CONFIRMED for the stated mechanics demonstration only.** Gauged documents flow through run_realae with the
IDENTICAL module inventory (the run_realae docstring inventory:
project_scale_values -> IndependentInputProjectionBank, backbone,
latent_projection, decoder.latent_embedding, metadata_embedding,
decoder backbone, project_content_rows) and zero mechanism or shape
accommodation — the gauged mode touches only data-boundary image ops
(canonicalize pre-analysis, invert post-synthesis). Output is the same
init-contractive speckle class (brightness mean 5.1e-4). The gauge
program (theta, shear per frame, 192 entries) rides as header-operand
metadata in the receipt, not in any payload.  This is not modeltrue learned
token transport; the current unexecuted source-row plumbing does not revise
that verdict (see the integration correction above).

**Video inventory (ws-2 ffmpeg/x264):** gt 963,005; ztc_identity_mideps
963,472; ztc_gauged_mideps 964,363; ztc_identity_budget 426,246 (heavy
truncation destroys content, compresses small); ztc_gauged_budget
1,306,536 (detail preserved); autoencode_realae_gauged 7,838,266 (ztc
variant byte-identical — output-relative rms keeps everything).

**Reading.** The demonstration the chirplet conversation presumed now
exists in the checkable medium: at equal rate, the gauged lifting
family preserves what the identity basis shatters, failure tracks the
content's pose rather than the lattice axes, and the machinery is
basis-indifferent with the gauge as transmitted metadata. The refuted
P-G1 sharpens the object: canonicalization buys per-ROW efficiency
(what each retained row explains), not raw row-count flatness, because
sampling residue is not gauge-transportable — the honest boundary of
the exact-transport theorem.
