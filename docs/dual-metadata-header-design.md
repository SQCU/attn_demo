# Dual metadata header: the intended positional and structural design

User-dictated design statement, 2026-08-21. Supersedes every prior
positional/metadata mechanism description.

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
