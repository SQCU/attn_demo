# The encoder does not need bidirectionality

Question (user, 2026-07-27): drop bidirectional attention in the encoder entirely --
based on Morton coding we do not seem to need it, and might have been causal all along.

Answer: yes, and the innovations representation is the theorem-shaped reason.

## Chain rule: rate never needed the future

    H(x) = sum_i H(x_i | x_{<i})

is exact for any distribution -- no Gaussian assumption, no approximation. A rate model
conditions on the past by definition: an arithmetic coder cannot condition on symbols
the decoder has not received. The classical coding literature was always causal on the
encode side -- DPCM, EZW/SPIHT significance scans, EBCOT context modeling. Bidirectional
encoders are a representation-learning import (BERT era), not a coding requirement.

## The Gaussian identity: causal whitening achieves the KLT gain exactly

x ~ N(0, Sigma). Two factorizations of the same covariance:

    KLT ("bidirectional"):   Sigma = Q Lambda Q^T     components with variances lambda_i
    innovations ("causal"):  Sigma = L D L^T          L unit-lower-triangular in the
                                                      CHOSEN ORDER; e = L^{-1} x,
                                                      e_i = x_i - E[x_i | x_{<i}],
                                                      independent, variances d_i

    det Sigma = prod_i lambda_i = prod_i d_i          (det L = 1)

High-rate transform coding gain depends only on the geometric mean of component
variances, which the identity makes equal. Predictive (causal) coding in a fixed order
achieves the KLT coding gain; WHICH order is a coordinate convention, and coarse-first
Morton is the convention aligned with the scale tree. The equality is the
linear/Gaussian/high-rate idealization; outside it the chain rule still forfeits no
information, and the residual question is parameterization efficiency -- measurable on
fullcoeffs dragons at equal parameter count, not structural.

## What bidirectionality buys, and where it already lives

Smoothing beats filtering pointwise: E[(x_i - E[x_i | x_all])^2] <= E[(x_i - E[x_i |
x_{<i}])^2]. But the codec does not transmit per-position estimates. It transmits a
T-token summary formed after the whole prefix has been read, and reconstruction
conditions on ALL tokens: the decoder's ordinal queries attend the full token set.
Bidirectional inference lives on the decoder side, where it already is. And the
per-position estimate is worth defining ANYWAY -- causally, on both sides -- see
"Per-position estimates on both sides", below.

## What causality buys here

1.  Tokens inherit innovations semantics. A causal trunk over the coarse-first stream
    with ordered emission pressures token t toward "what the prefix adds" -- successive
    refinement (exactly achievable in the Gaussian/MSE case). The 7/17/27 prefix
    property arises on the token side instead of being imposed there.

2.  Architectural unification. Encoder, prior, and the eventual joint text+image GPT
    become the same species under one mask family: doc-packed, causal, locally
    windowed, full every k layers. This is the imported stack's HOME configuration --
    DCAttentionConfig.mask_types is exactly ["packed_doc", "causal_local"], and the
    shipped lightning indexer is causal-only (its top-k applies a causal mask). The
    bidirectional mask family in codec/masks.py becomes deletable under the
    one-mask-family rule.

3.  Anytime encoding. An encoder state over a prefix is a valid state; encoding can
    proceed while coefficients stream coarse -> fine, symmetric with prefix decode.

4.  The online mask-distillation recipe (docs/online-mask-distillation.md) applies to
    the encoder trunk verbatim -- same masks, same certificates.

## Per-position estimates on both sides: three GPT losses, one codelength

Revision (user, 2026-07-27): define the per-position estimate anyway -- causally masked
per-position-so-far mixing on BOTH the encoder and the decoder, in the manner of the
decoder-only GPT loss.

Three sequences, one causal species, three codelength losses. x is the coefficient
stream in coarse-first Morton order; z is the token stream:

    encoder trunk   GPT over [x]        L_E = sum_i -log q( x_{i+1} | x_{<=i} )
    token prior     GPT over [z]        L_R = sum_t -log q( z_t     | z_{<t}  )
    decoder (bits)  GPT over [z ; x]    L_D = sum_i -log q( x_i     | x_{<i}, z )

The decoder is a decoder-only stack whose PREFIX is the tokens; the loss sits on the x
positions only. Prefix-causal is still lower-triangular in the concatenated order, so
the single mask family (doc-packed, causal, windowed, full every k) covers all three.

Well-defined, and none is a proxy: each loss is an exact codelength. L_E upper-bounds
H(x) in the model class -- it is the learned innovations representation of the section
above, its conditional mean at i IS E[x_{i+1} | x_{<=i}], now supervised at every
position instead of implied. L_D is the RESIDUAL rate: the bits an arithmetic coder
pays for x given the tokens. Total transmission is the MDL two-part code

    bits(field) = L_R(z) + L_D(x | z)

and the tokens' worth is a measured column, per field and per budget T:

    Delta(T) = L_D(x | empty) - L_D(x | z_{1:T})

-- the reconstruction-per-bits curve in actual bits. The unconditional-decode and
code-transplant controls become loss columns of the same model (L_D with z, with empty
z, with another field's z) rather than external audits. The prior defect "R is
bits/token, not bits/image" is structurally gone: everything is summed bits per field.

Training strength per example and per GFLOP:

1.  Gradient rank. Under a terminal loss the encoder trunk's gradient factors through
    the bottleneck read-out and lies in a subspace of dimension <= T*d_code -- every
    position's error squeezed through 7..27 vectors. Per-position heads open N parallel
    paths; supervision rank rises toward N*d.
2.  Density per FLOP. The trunk matmuls at all N positions are already paid; the heads
    are linear (~0.2-0.6 GF against a 2.6-8.7 GF trunk at page scale). Supervision goes
    from one terminal quantity to N + N + T likelihood targets per forward. This is the
    economics that made decoder-only LMs the compute-optimal pretraining shape.
3.  No objective waste: every loss is bits of one MDL objective; nothing trains a proxy
    to be reconciled later by a lambda.
4.  Teacher forcing is EXACTLY correct here, uniquely: in compression the decoder
    conditions on the losslessly-decoded true prefix, so AR generation's exposure bias
    does not exist for the codec use.

Two decoder read-outs, deliberately different conditionals: the lossy RENDER uses the
z-only conditional-mean head (the ordinal-query decoder -- parallel, no confabulation
channel, since sampling is never the evaluation); the BITS use the causal likelihood
head over [z ; x]. They may share the token-side computation; they must not share the
x-side mixing.

Freebies:
- With a scale-predicting likelihood (mu_i, sigma_i per position), calibration is
  auditable against the corpus: on lowfloornoise the predicted sigma at content-free
  positions must recover the DECLARED floor -- a per-position falsifiable check.
- Fixed-sigma Gaussian NLL is the existing MSE up to an affine map, so the current loss
  already was the likelihood at frozen scale; predicting sigma makes the bits adaptive,
  discretized likelihoods make them exact over quantized coefficients.
- The encoder head's predicted innovation variance is the span router's teacher and the
  per-position signal for the mask-distillation certificates.

Cost, named: the encoder trunk serves two masters -- next-coefficient prediction and
the bottleneck read-out. Aligned but not identical tasks; the weighting is a thing to
measure, not to assume.

## Costs, named

Z-adjacency is one-directional: ordinal-adjacent implies spatially near, but spatial
neighbours straddling a Z seam are ordinally far, and a causal window sees only PAST
neighbours. The full-attention-every-k layers do the stitching, causally. And the
filtering-vs-smoothing gap above is a real parameter-efficiency cost at interior
positions -- measurable, and the alignment corpus is built to measure exactly such
things.
