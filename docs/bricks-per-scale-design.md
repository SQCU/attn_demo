# Bricks-per-scale: round-number packing and cell-atomic embedding

User-directed redesign of data processing and embed/unembed, 2026-08-21.

## Scope correction (2026-08-22)

### [ / ] 2026-08-22 channel-lane supersession

Fixed-C matrix banks are deleted.  Exact RVQ geometry supplies per-document C
to shared B/3B channel-lane projection banks; a learned recurrent channel
embedding/unembedding ablation contracts those lanes back to one attention
token per physical brick.  Physical channel capacity remains high-water
storage only.  Component-major/model scalar-order
is deleted; `cell_major_component_minor` is an archive-only refusal/rebuild
identity tag, never a model or public-data option.  Commits `30860d00`,
`571544de`, and `e6849430` contain the implementation and the mixed-C
workspace/API review corrections.  The learned recurrence is a named `[ / ]`
ablation, not a baseline admission; accelerator execution and acceptance
evidence remain absent.

The fixed-count B=5/B=10 brick proposal is outside the current integration
order and is not implemented.  Open-depth storage instead keeps one constant
model-owned physical width and one retained physical brick row per content
token at every scale.  The scalar ABI is explicit: approximation columns are
`cell*C + channel`; detail columns are
`cell*(3*C) + orientation*C + channel`. This is the sole cell-major physical
law; component-major storage is not a supported reference or artifact format.

The later metadata-header commits (`5758964f`, `6361ece3`, `7ed2a94f`) do not
change that scope: they add ragged metadata-prefix dropout, a source-owned
metadata arena bound, flat spinner candidate publication, and correct
ceiling-partial Morton scatter without a same-shape document raster batch.
They execute no bricks-per-scale, cell-major, recovered-program, or
gauged-synthesis campaign; all such admission claims remain pending.

The remainder records the earlier B-law proposal and its rejected/queued
assumptions; it must not be read as a current layout contract.

## Diagnosis of the current layout

cells_per_brick = 16 fixed at all scales; bricks retain each cell's complete
channel vector (48 floats at C=3) before their projection. Token
cost grows 4x per scale (measured dragon ladder ~16/16/42/136 per
doc): a k=128 budget cannot cover scale 3; selectivity per marginal
token is constant while information density grows with depth. The
cell-major layout preserves complete partial cells for cross-channel
correlation, block-scaled numerics, and the 2:4 projection constraint.

## The bricks-per-scale = B law

Fix the COUNT per scale (B = 5 or 10; any round number), brick covers
cells_at_scale / B. Full S-scale coverage costs B*S tokens (B=10:
~12 scales inside k=128 vs 3.5 today). The marginal token at scale s
buys 1/B of the image at 4^s cell resolution — selectivity per token
grows exponentially with depth at constant cost. k becomes a depth
dial; the field chooses WHICH B-th at each depth (arity = B, declared
per document in the header). Packings need not be grid-aligned: the
10-square packing, tilted n=17 packing, or any per-scale region
partition with a parent-overlap DAG is admissible — closure and the
norm-significance statistic require only regions and overlaps. The
machinery already consents: child_capacity is already ragged and
prepare_epsilon_ztc_field_targets already takes per-scale
cells_per_patch.

## Embedding/unembedding: per-scale matrix banks (corrected)

An embedding is the token's feature vector times a matrix — nothing
else. Embed: W_s in R^{(cells_s*C) x d}, one plain multiply per brick;
variable widths under the B-law are handled by one matrix per scale
(precedented: cells_per_patch is already a per-scale Sequence).
Unembed: U_s in R^{d x (cells_s*C)}, one multiply, scatter by address.
C is absorbed by matrix width. REJECTED: the earlier phi/sum-pool
"cell-atomic" scheme — a weight-tied factorization that is also
permutation-invariant over cells and therefore deletes intra-brick
spatial arrangement (the amax mistake in embedding form).

Partial-row scope: the counted ABI selects the `column < valid_count` prefix.
Cell-major makes that prefix end only between complete cells, including in
structured paths — 2:4 sparsity tiles, blockwise fp4/fp8 scales, and
factorized banks. This is a layout contract correction, not an archive
reinterpretation.

## Campaign (queued after the in-flight purge/sweep agent reports)

1. Per-scale brick law in serialization + pool-12 probe archive
   rebuild (B = 10; also try B = 5).
2. Cell-atomic phi/psi projections for the mandatory cell-major brick
   projection.
3. nanogpt-speedrun the counter-example: probe sweep on the new layout
   vs the old under the post-run-review gate; the demonstration
   criterion is selectivity per marginal token in the k:128 range
   (quality-vs-k curves) and the trichromatic threshold-family render.
