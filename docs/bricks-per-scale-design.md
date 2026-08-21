# Bricks-per-scale: round-number packing and cell-atomic embedding

User-directed redesign of data processing and embed/unembed, 2026-08-21.

## Diagnosis of the current layout

cells_per_brick = 16 fixed at all scales; bricks are C channel-planar
sub-pictures concatenated (48 floats at C=3) into hidden 512. Token
cost grows 4x per scale (measured dragon ladder ~16/16/42/136 per
doc): a k=128 budget cannot cover scale 3; selectivity per marginal
token is constant while information density grows with depth. The
planar layout additionally fights cross-channel correlation,
block-scaled numerics, and the 2:4 projection constraint.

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

## Cell-atomic embedding/unembedding (rips out the planar projection)

Embed: brick_embed = W( sum over cells of phi(cell_C_vector) ), with
one shared phi: R^C -> R^e. C absorbed exactly once; any
cells-per-brick, any B, any packing, any C flows through unchanged;
archive planar bytes are reshaped at load (no archive rebuild for the
embedding fix; the per-scale brick law itself needs a pool-12 probe
artifact rebuild only).
Unembed: per-cell readout psi(brick_latent, learned cell-slot query),
<= cells_per_brick slots — I/O boundary, not payload.

## Campaign (queued after the in-flight purge/sweep agent reports)

1. Per-scale brick law in serialization + pool-12 probe archive
   rebuild (B = 10; also try B = 5).
2. Cell-atomic phi/psi projections replacing the planar brick
   projection.
3. nanogpt-speedrun the counter-example: probe sweep on the new layout
   vs the old under the post-run-review gate; the demonstration
   criterion is selectivity per marginal token in the k:128 range
   (quality-vs-k curves) and the trichromatic threshold-family render.
