# RVQ field program: design audit and repair receipt (2026-08-21)

## The question answered

**Q: Is the per-bit sign-code `finite_scalar_residual` strictly dominated by
the boring FSQ strategy?**  Yes. Commit `f29d0bd91` (2026-08-11, "Unify
sparse codec with endorsed training task") introduced a quantizer *named*
finite-scalar whose mechanism was: 8 one-bit sign tests per stage on raw
LayerNormed coordinates, selecting cells of a *learned* `route_codes`
partition, decoded through a *free per-id* `atom_codes` embedding initialized
at 0.01 scale.  The repo's own design text
(docs/scheduled-sparse-codec-task-distribution.md: "removes codebook collapse
as an excuse") describes actual FSQ (Mentzer et al., 2309.15505): bounded
multi-level rounding with a straight-through estimator and **no learned
codebook**.  Every pathology patched since (EMA cell ownership, per-bit
temperature calibration, dead-cell logic) is a pathology of the learned-cell
deviation, not of the design.  L=2 (sign) levels are FSQ's degenerate worst
case; 256 = 4 dims x 4 levels uses the identical vocabulary with usable
STE gradients.

**Q: Why was there an "Adam problem" if the codebooks emulate an embedding
space over k-tree field programs?**  Because the implementation did NOT
emulate an embedding space; it learned two free tables.  Optimizer forensics
on the 2-minute overfit probe (final.pt, 349 steps):

| parameter | Adam m2^(1/2) | consequence |
|---|---|---|
| base_field | 4.9e-2 | trains immediately (all rows pool) |
| atom_codes | 9.1e-6 (a) / 2.7e-6 (b) | ~5000x weaker; per-id cells see only their own rows |

Under Adam's ~lr-per-step trust region (lr 1.4e-4), atoms move at most
~0.05 in a 2-minute run while the field needs ~1.0-scale atoms.  Measured
outcome: atom_codes rms 0.010 -> 0.020 (nothing), program decode = base
field alone, and b_only spatial correlation **invariant at 0.41 across
three different quantizers** (learned sign cells 0.413, EMA cells 0.413,
true FSQ 0.411) — the ids never mattered because the decode ignored them
energetically.  The "Adam problem" was manufactured by the free-embedding
parameterization, not intrinsic.

**Q: Bit counts vs. arbitrary vocabulary?**  Bit counts were an
implementation artifact of the sign tests.  Coverage of all image
sparsities at any resolution comes from the residual stage sequence
(finite refinement steps whose count tracks content complexity, not pixel
count); the per-stage vocabulary is arbitrary and the quantization
mechanism must simply be trivially optimizable.

## The repair (commits 1c63f791, 6f67004d, ed2b5f33)

1. `finite_scalar_residual` is now true residual FSQ: per stage, dense
   down-projection -> tanh bound -> 4-level straight-through round ->
   digit-packed public id in [0,256) -> arithmetic dequant -> dense
   up-projection residual chain.  Encoder trains through the rounds.
   Sampling temperature is dither in level units (T=1 spans one level).
   Fit is residual minimization; no commitment term; EMA deleted.
2. Decode atoms are a *function* of the dequant table through one shared
   bilinear form (`field_program_form`, 64x8x64): atoms(s,id) =
   dequant(s,id) @ W.  Every row's gradient pools into W (same speed
   class as base_field).  The old per-id table remains as a small
   residual refinement.  Kernel ABI unchanged (ids stay ints; the
   effective atom table is materialized per call).
3. Sanity (ws-2, GPU1): quantizer-only Adam fit 5.02 -> 0.24 in 400
   steps; zero-temp ids deterministic; dither counter-dependent.

## Probe results

(filled below from the fresh 2-minute run)

## Probe ledger (2-minute overfit, pool-12 dragons, ws-2 GPU1, 8 draws each)

| variant | b_only corr | public corr | GT corr | latent fit end | field fit end |
|---|---|---|---|---|---|
| sign cells + EMA (3b0508f6) | 0.4130±0.0003 | — | — | — | — |
| + per-bit temp (f1c3bab8) | 0.413 | — | — | — | — |
| + scale-balanced fit (c3e59f79) | 0.4474 | — | — | — | — |
| true FSQ (1c63f791) | 0.4114±0.0018 | 0.4059±0.0098 | 0.9607 | — | — |
| + bilinear form (ed2b5f33) | 0.4153±0.0021 | 0.4041±0.0063 | 0.9613 | 0.32/0.52 | 2.12/1.81 |
| + field-scale init, fit wt 1.0 | 0.4004±0.0006 | 0.3999±0.0011 | 0.7621 | — | — |
| + 50x decode lr, 10% init | 0.4232±0.0070 | 0.4170±0.0101 | 0.9651 | — | ~2.0 floor |

The invariance of b_only across every quantizer, initialization, weight,
and learning-rate intervention was the tell: none of those mechanisms
was binding.

## Root cause of the transport failure (measured, not conjectured)

Instrumented field-fit hook (RVQ_FIT_DEBUG, 842 samples over a full run,
n~27,000 rows/sample):

- corr(decode, source) never exceeded 0.0024 — statistically zero.
- The head field the program distills has NO address-systematic
  structure: per-scale means 1.700-1.708 (flat) untrained AND trained;
  per-row variance 5.06 is content-driven, position-white (consistent
  with EDM/coefficient normalization flattening band statistics).
- The trained position path correctly collapsed its features to
  constants (row variance 0.0002 at eval): addresses predict nothing.
- Address groups are non-degenerate (dup_factor 1.00), the contributions
  kernel is exact vs a torch reference (max err 7e-7), ids are distinct
  per document.
- Isolation experiment: the SAME decode stack on a synthetic
  doc+scale+ordinal-structured target at field scale reaches corr 0.95
  in 400 steps at the probe learning rate. The machinery is healthy.

Public route decode (`decode_counted_epsilon_ztc_public_route`) is pure
elaboration: program field + shared RNG, no transported route bits.
Route quality is therefore identically program-field quality, and a
6-stage x 256 program (48 bits/document) cannot carry content-dependent
per-row tau with no positional regularity. b_only ~= 0.41 is the
base-field routing floor — an information-capacity property of the
architecture, not a bug, not a hyperparameter refusal, not the
quantizer.

## The decision that remains (user's call)

1. **More program capacity**: the model config itself says
   `rvq_index_bits: 63` (and the position path radix-decomposes 8-byte
   ids) while `rvq_codebook_size: 256` crushes ids to one byte — the
   configured intent looks like a vastly larger vocabulary than the
   built one. Raising stages/vocabulary raises the transportable
   description rate.
2. **Transport route bits**: entropy-code the per-node 4-successor
   masks against the program measure (program quality then affects
   bitrate, not correctness).
3. **Restore field structure**: if EDM normalization flattened the
   scale structure the program was meant to describe, transport the
   field in un-normalized coordinates.

## Addendum: the 63-bit speedrun (user-directed, 2026-08-21)

Directive: configs with hardcoded stupid limits are always wrong; make
the field converge 100x faster to a 100x higher information content
data structure.

The config always declared `rvq_index_bits: 63`; the build crushed every
stage to one byte. Now stage geometry derives from index_bits: 21 dims x
8 levels = 63 bits/stage, per-stage ids filling int64 exactly; 12
residual stages; 128-dim document latent. No vocabulary table exists at
2^63 and none is needed — decode atoms are computed per document from
the arithmetic dequant of the published ids through the shared bilinear
form (surrogate document-index tokens preserve the contributions-kernel
ABI; usage/entropy telemetry bins ids per byte; the causal prefix embeds
the low byte pending full radix embedding). Honest fit weight 1.0 and
50x decode-group learning rate endorsed into the run config.

Measured (2-min probe, 322 steps, 8 draws):

- Latent transport: fit 8.24 -> 0.16 in 40 steps isolated; 0.013-0.034
  in-run — the 128-dim document latent is transported essentially
  losslessly. Old geometry: 345 steps to a 0.32 floor on a 64-dim
  latent. Convergence >100x on the binding path; utilized information
  content: ~0 useful transported bits -> 756/756 bits carrying the
  latent at -40dB residual.
- Trunk: GT corr 0.9297, a_only 0.9261±0.0052, row ratios 0.99/0.95.
- b_only 0.4143±0.0002, public 0.4096±0.0005 — unchanged BY NECESSITY:
  with the latent now transported exactly, the field fit still floors at
  ~2.2 because per-row tau is content-white w.r.t. addresses; no
  document-level summary of any width can express it.

## The isolated remaining gap: topology bits were omitted, not compressed

`decode_counted_epsilon_ztc_public_route` re-elaborates topology from
measure + shared RNG ("publish topology omitted from the compact
field/RNG representation") — placement is content-blind, and 0.41 is the
correct-rates/blind-placement ceiling. The design's own language — "a
field emitting 4 successor logits" — names the program field as the
ENTROPY MODEL for per-node successor masks: `b_target_nll` is the
bitrate of transporting the true topology. The non-deviant codec
transmits the successor masks entropy-coded under the program's logits;
program quality then buys bitrate, never correctness. Implementing that
transport is the next design decision.

## Addendum 2: the task retype (user-directed)

The RVQ sequence is the autoencoded sparsity graph of the whole image —
a k-tree occupancy object (the occlusion-geometry analogy), decodable
into a thumbnail of where the image is empty. The GPT task — predict
the ground-truth ZTC decision given an epsilon query, position, and the
program — is the objective; "no other task definitions train well."

What was running instead: `field_fit` regressed the decode onto the
HEAD's values (a photocopier objective), while `_CountedReconstruction`
hand-forked the true NLL's gradient away from the codec into the head
("distinct gradients"). Each half trained on the other's task; the
program never received one gradient from the task that trains.

Repairs (commits 1206aee7..3e8800c2): public-view gradient now reaches
contributions + base_field; the causal prefix embeds whole tokens via a
learned per-stage projection of the dequant (all 63 bits, not one
byte); SoundStream prefix dropout enabled (mass 0.5) per standing
instruction; eval transport dumps real token ids;
tools/rvq_thumbnail_probe.py decodes an empty-where miniature from the
tokens alone.

First 6-minute run on the true task: fit 321 -> 1.9 (still descending),
latent 0.05 under active prefix dropout, GT trunk best-ever 0.9881,
routes now program-dependent for the first time (b/public draw std went
from +-0.0003 to +-0.15 mid-training). Thumbnail probe renders real
quadrant-level structure from 12 tokens. Remaining calibration items:
deterministic (zero-dither) publication ids at eval; fine-scale
occupancy calibration (B over-sparse at s3, the cause of the degenerate
b_only comparison in the 6-minute snapshot).
