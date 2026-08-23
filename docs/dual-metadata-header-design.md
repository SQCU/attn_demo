# Dual metadata header: the intended positional and structural design

User-dictated design statement, 2026-08-21. Supersedes every prior
positional/metadata mechanism description.

## Historical correction and current implementation boundary (2026-08-22)

### [ / ] 2026-08-22 coefficient ABI supersession

There is no model scalar-order choice or component-major reference.  The sole
cell-major prefix law is archived only by the literal
`cell_major_component_minor` I/O tag, whose missing/other values require
refusal or rebuild. Fixed-C projections are replaced by shared B/3B
channel-lane banks: exact RVQ geometry supplies each document's C, and a
learned recurrent channel embedding/unembedding ablation contracts lanes to
one attention token per physical brick. Capacity is storage, not a channel
semantic. Commits `30860d00`, `571544de`, and `e6849430` contain this source
state and its mixed-C workspace/API corrections.  The named `[ / ]` ablation
has not constructed or executed on an accelerator and cannot upgrade any
historical result or erase the adverse record below.

This document states the intended design; it is not evidence that every
stated mechanism is integrated.  The 174-token fixed-width base-256 carrier,
its seven-field truncation, its bag-mean estimator prefix, zero gauge row, and
failed 360-second M3 campaign are historical adverse evidence and remain in
the record.

Commit `5e223531` implements learned ragged RVQ metadata rows and passes their
complete ordered token series to the A/B estimator prefix.  Commit `5758964f`
extends the ordinary per-document RVQ-prefix dropout to every ragged metadata
row, recomputing flagged exact residuals after its selected learned prefix.
Commit `6361ece3` makes the metadata arena capacity source-owned: three
standard rows plus one scalar source maximum, converted once to a token bound
outside model semantics.  Spinner declares one public pose row and current
other sources declare zero.  Its candidates are emitted as a flat relation,
not a same-shape document raster batch.  No token program is recovered for
synthesis and no campaign has exercised these changes; chirp and
gauged-lifting remain coefficient-mechanics ablations, not learned-token
integration.
Commit `7ed2a94f` repairs ceiling-partial Morton packing and the modeltrue
spinner capacity call without changing that unexecuted integration boundary.

Commit `6c8f2c02` also deletes the handwritten byte/radix `EmbeddingBag` address
path.  Its replacement rotates one learned RVQ program query with the
configured standard RoPE over separate scale and Morton phases before the
learned atom contraction.  That source change is statically reviewed but has
not been exercised end to end; it is not an admission result.  The following
remains a specification and admission target, not a completion report.

## The one positional innovation this repository wants

A coefficient indexing scheme that is STRUCTURALLY LEGIBLE UNDER
KNOCKOUT: canonical dyadic/Morton order plus ancestor closure, designed
so any recipe-conformant subset of body tokens remains parseable. The
recipe itself, and the positional ordering map of the exact aspect
ratio and image in hand, are LITERALLY ENCODED IN-CONTEXT. Ordinary
RoPE and ordinary NoPE then suffice: the residual stream infers
Morton-adjacency <-> Cartesian-adjacency to the small extent it is
ever needed (SWA over Morton order — swa, swa, ..., fsa, Gemma-style —
makes spatial locality nearly free because Morton is space-filling).

Depth argument: scatter/gather has analytic depth <= 1 block, so every
transformer block is a NoPE encoder able to write a position-effect
into the residual stream within one unit of depth, on demand, from the
in-context map. No positional payload is ever injected into content
embeddings.

## The header law is embedded TWICE

Two RVQ code systems, both sequences of embeddings AT THE SAME
DIMENSIONALITY AS THE LATENTS (real tokens with their own codebooks;
never hand-written features inside latent representations), both in
context, REDUNDANTLY explaining the image structure two different ways:

1. metadata_img — the layout law: geometry, aspect ratio, ordering
   map, knockout recipe operands. How the sequence maps to space.
2. metadata_sparsity — the eps-ZTC field program: where structure
   lives, hence WHY tokens are absent. Its purpose: THE CONTEXT IS AN
   EXPLANATION OF OMITTED TOKENS. Training drops data embeddings
   chiefly from sparse regions; the sparsity tokens in the same
   context make every absence interpretable, so a short series of
   embeddings is richly readable through both descriptions even under
   heavy dropout.

Deferred (explicitly not to be tested now): a third header item
re-embedding the post-dropout image's metadata after the field.

## Why the three corruptions were one crime

Each destroyed metadata_sparsity's single purpose:
- frontier recursion made the transported field non-topological — the
  context's explanation of absences was wrong;
- the channel amax made the statistic monochrome — absences in
  chroma-structured regions were inexplicable in principle (and NOTHING
  in this codebase is entitled to know 'channels' exist as an inductive
  bias; the reduction axis was a betrayal from the first commit);
- the gradient fork left the program untrained — the tokens explained
  nothing because nothing taught them to.
The additive radix position channel was, simultaneously, a fraudulent
substitute for metadata_img doing its job in-context.

## Implementation deltas

1. Channel-resolved eps-ZTC targets (no reduction axis; the statistic
   is over the cell lattice as-is).
2. metadata_sparsity = the field program tokens embedded at latent
   dimensionality in the header (continuous dequant projection, no
   byte hacks), causally visible to the body.
3. metadata_img completed as compressed header tokens carrying
   geometry, ordering map, and knockout recipe operands.
4. Strip additive address vectors from body rows and pooling; plain
   RoPE on Q/K; SWA-dominant attention schedule per the Gemma pattern.
5. Dropout curriculum concentrated in sparse regions, with the
   context's dual descriptions as the interpretive teacher.

## Mask algebra, uniformity, and the two-address-pathway failure

Segment-wise rotary on one causal band: body->header attention uses
UNROTATED (NoPE) keys — registers are position-invariant; body->body is
RoPE'd causal under SWA windows (Morton order makes |i-j| a spatial
neighborhood); header->header causal. One banded mask, invariant
intact. Equivalence to 2D-RoPE: rotations are block-diagonal operators
on Q/K; a depth<=1 gather (selection matrix) recovers (x,y) from the
in-context map, after which learned Q/K functions of in-stream
coordinates span the same bilinear class — with the map as data, so
any aspect ratio or geometry is exact.

Length generalization: no absolute tables anywhere; SWA bounds the
relative distances that matter (exact extrapolation); closure makes any
truncation a legal sequence.

Modality uniformity: one code path parameterized by (arity, basis
dictionary, brick geometry): audio arity-2, images arity-4, motion
arity-8; the eps/ZTC statistic is basis-agnostic; chirplet parameters
(rate/shear/rotation) are per-region metadata in the tokenized header,
never features in latents. Hard 2/3-D RoPE would fork per modality;
the register design needs zero variants.

Five-minute optimization rule: every parameter must receive dense,
pooled, label-parallel gradient from step 0. Fast: shared dense maps,
FSQ chains, parallel NLL, register retrieval, SWA. Never: per-id
tables under Adam trust region, learned separation of superposed
signals, credit through resampled draws, usage-balancing codebook
dynamics.

All-black renders, explained: the additive hand-featurized subspace is
a SECOND addressing system beside the authoritative index arrays. Black
render = the shadow pathway loses (reorderings break learned
shortcuts; joins empty; scatters miss). Checkerboard/lattice = the
shadow pathway wins (positional basis rendered as content). A correct
image required both pathways to agree — hence the fragility. With
position out of the payload there is exactly one pathway, exact,
depth<=1, quantization-proof; both failure modes lose their mechanism.

## Guarantees audit: swizzle learning is NOT assumed

The depth<=1 gather argument is an existence proof, not a convergence
proof. Emergent 3-D swizzle recovery (ordinal -> x,y,t bit
deinterleave) by attention is NOT guaranteed and is not relied upon.
Resolution: the harness knows every row's coordinates exactly at the
I/O boundary; the discipline forbids position in the PAYLOAD, not
position as an OPERATOR on Q/K. Therefore: data-conditioned rotations
— coordinates deinterleaved in exact integer arithmetic at layout
time, per-axis rotations on Q/K under an axis-gauge DECLARED IN THE
HEADER (spacetime anisotropy: bits of t per bit of (x,y); chirp shear
gauges likewise). Exact at all distances, zero payload, nothing
learned that is knowable.

Corrected comparison: hard Cartesian n-D RoPE = exact but fixed-metric,
forks per modality, cannot express per-document gauges; pure
MortonNoPE = uniform but geometric relations beyond the SWA window are
learned with no guarantee (mitigated, not proven, by the dense
geometric supervision the eps/ZTC task supplies); the synthesis
(header-gauged rotations + NoPE registers + SWA-over-Morton) = exact
where structure is known, in-context where the document varies,
learned only for content. Context-length transfer exact by
construction; multimodal transfer = interpolating header laws over one
code path. "Always better" is not claimed for any learned component;
the standing rule remains: nothing load-bearing may depend on an
emergent capability lacking dense label-parallel gradients.

## Gradient analysis: NoPE swizzle learnability, quantified

Pure-NoPE index machinery: a constant-logit causal head writes u = 1/i
(one head, exact); iterated averaging generates the Cesaro basis with
polynomial resolution. Readout of Morton bit b at sequence scale 2^B
from that carrier has condition number ~2^(2B-b): two mantissa bits
lost per length octave, capping reliable fine-bit recovery near 10-12
index bits — the empirical NoPE context ceiling. Dimensionality d
enters only as a divisor of the bit budget (per-axis bits = B/d).
Dispatch: position-selective attention at analytic depth 2 (one layer
writes the carrier, one applies masked-bit-equality Q/K), width O(d*k).

What moves the wall: (1) a LEARNED embed/unembed positional code with
an explicit recovery objective onto the featurization vector — the
carrier becomes a matched multi-scale basis, per-bit readout O(1),
condition O(1); this is a third learned code system, co-adapted with
quantizers, and is NOT the banned fixed hand-featurization. (2)
Contraction: averaging kernels are contractive; timescale matching is
quasi-convex over a convex family — benign landscapes, reliable
emergence. (3) Muon-class whitening equalizes the exponentially
unbalanced timescale gradients, refunding the conditioning penalty.
(4) Dense tree labels supervise coarse scales explicitly (stronger
than language). Note: EDM band-flattening removed per-scale content
statistics and thereby also starved content-driven position inference.

Division of labor by conditioning regime: fine/relative offsets =
exact header-gauged rotations (kappa-hostile to NoPE, free to
algebra); coarse/global = NoPE carriers + learned positional code
(kappa ~ 1, learnable in speedrun time at d <= 4). The swizzle is
learnable in the corrected geometry — and still should not carry the
fine scales, because exactness is free there.

## Correction: with RoPE present, the question is perturbation geometry,
## not recovery

The conditioning-wall analysis priced a pure-NoPE Cesaro carrier; with
1-D RoPE lending sequentiality to all embeddings, the carrier is the
exact phase set and no recovery (of bits, or of Cartesian coordinates —
which attention has no reason to prefer) ever occurs. The object is an
ATTENTION PERTURBATION: a low-rank delta on W_Q W_K composing
Morton-GRAPH selectivity from existing phase channels.

- Intra-scale (the dominant Q/K mass): canonical order makes the tree
  metric translation-structured in sequence offset; with a base-arity
  frequency ladder, sibling/block/depth-m kinship are phase-equality
  tests on rungs >= m — per-head linear-in-parameters, dense
  gradients, minutes-scale.
- Cross-scale (the minority relation): parenthood m -> m>>2 is affine,
  outside relative-phase matching — UNLESS the rotary argument is the
  leaf clock theta(s, m) = m * arity^(S - s), computed exactly at the
  layout boundary under the header gauge. On the leaf clock the whole
  tree metric is uniform phase geometry: ancestry = shared leading
  phase digits; the affine relation becomes translational by choice of
  clock.
- Head budget: SWA within scale segments carries intra-scale work; a
  few phase-prefix heads in FSA layers carry ancestry. Arity is the
  only d-dependence (base-2^d ladder). The "maximum swizzler
  dimensionality" question dissolves: selectivity is composed ON the
  phase representation, never decoded OUT of it.
