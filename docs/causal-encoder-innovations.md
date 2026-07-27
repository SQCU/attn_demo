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
Bidirectional inference lives on the decoder side, where it already is.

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

## Costs, named

Z-adjacency is one-directional: ordinal-adjacent implies spatially near, but spatial
neighbours straddling a Z seam are ordinally far, and a causal window sees only PAST
neighbours. The full-attention-every-k layers do the stitching, causally. And the
filtering-vs-smoothing gap above is a real parameter-efficiency cost at interior
positions -- measurable, and the alignment corpus is built to measure exactly such
things.
