# Counterfactual: a bidirectional tokens -> coefficients decoder

Question (user, 2026-07-27): forecast the scaling curves (decoder training FLOPs /
training tokens in) if the decoder were bidirectional -- tokens -> embeddings ->
coefficients -> field -- instead of the causal [z ; x] stack. Hypothesis to locate: at
some (model, data) scale the bidirectional decoder is absolutely stronger, while being
weaker per FLOP, per unit accelerator bandwidth, or per unit wallclock.

This is a loose forecast: an ansatz with unmeasured constants, plus the measurement plan
that replaces it. Register kept explicit throughout.

## The two families

    causal      p(x | z) = prod_i p(x_i | x_{<i}, z)      teacher-forced GPT over [z ; x]
    bidir       p(x | z) = prod_i p(x_i | z)              N parallel queries, mixing
                                                          among themselves and z, no
                                                          conditioning on other x

Both are per-position and fully parallel at training time, so supervision DENSITY does
not separate them. What separates them is the factorization.

## The floor separation

The bidirectional family's loss floor carries the residual total correlation:

    L_inf_causal = H(x | z)
    L_inf_bidir  = H(x | z) + TC(x | z),   TC = sum_i H(x_i | z)  -  H(x | z)  >=  0

TC is the information in the residual field's JOINT structure that independence cannot
express and therefore pays for at every scale, forever. TC depends on the budget T:
tokens carry at most T * stages * log2(entries) bits (27 * 4 * 9 = ~10^3 bits at our
config) against fields of ~10^5..10^6 coefficients, so at T = 7..27 the residual field
retains essentially all of the page's joint structure: TC is LARGE at exactly our
operating points, and decays toward 0 only as T grows toward dense rate.

## The crossover, if it exists

Scaling ansatz with a shared exponent (same module family, same data):

    L_c(C) = H(x|z) + a_c * C^(-alpha)
    L_b(C) = H(x|z) + TC + a_b * C^(-alpha)

The bidirectional model may have the SMALLER prefactor (a_b < a_c): one loss, one task,
no read-out competition, and its objective is literally the render metric. Then the raw
losses cross at

    C* = ( (a_c - a_b) / TC ) ^ (1/alpha)

- Bits, at T = 7..27: TC is enormous, so C* is tiny -- the causal family is ahead on
  codelength almost immediately, and the bidirectional curve flattens into the TC wall:
  its marginal return per FLOP goes to zero while the causal family's does not. On the
  bits axis there is no scale at which bidirectionality wins.
- Render MSE, small scale or large T: this is the conceded region. The MSE-optimal
  output is the posterior mean either way; the bidirectional decoder trains exactly that
  and nothing else, so at small C (and especially at large T, where TC -> 0) it can sit
  below the causal run's render numbers while the causal run spends capacity on bits the
  render eval does not see. The hypothesis in the prompt is located HERE: absolutely
  stronger on the render metric at (small C, large T); never stronger on bits.

## Per FLOP, per byte, per second

    per FLOP        The TC wall caps bidirectional bits-progress; causal has none.
                    Causal attention also skips the upper triangle (~2x on scores) and
                    the sparsification end-state (Gemma windows + lightning indexer +
                    IndexShare) is shipped CAUSAL-ONLY in dc_attention -- the
                    bidirectional family forfeits it or rebuilds it. Measured shapes:
                    the causal sparse path runs ~1,280 -> ~90 GF at N = 25k bricks.

    per byte        Attention traffic: block-skipped triangle + O(N*w) windows vs full
                    O(N^2) mixing among output queries. Same 14x-class gap at the
                    largest drawn pages.

    per second      Teacher forcing costs no sequential step at training time, so the
                    causal family gives up nothing in parallelism -- and the batch
                    dividend B(tau) = B_0 * C(0)/C(tau) rides the mask homotopy, which
                    is defined on causal masks (its certificates are prefix attention
                    masses). Wallclock scaling inherits it; the bidirectional family
                    does not.

## Structural forfeits, independent of scale

A conditional-independence decoder has no sequential factorization, so it cannot
arithmetic-code x given z: no residual bits, no lossless mode, no progressive
tokens+bits transmission. bits(field) = L_R + L_D stops being available as a number.
Teacher forcing -- exactly correct for compression, uniquely -- has nothing to attach to.
The codec becomes render-only. That is not a scaling disadvantage; it is a smaller thing
being built.

## Measurement plan (replaces this forecast)

Train both families at 2-3 compute scales on the three imagespaces, same data order:
- fit (a, alpha) per family from the loss curves; the shared-alpha assumption is itself
  a checkable output, not an input;
- estimate TC(T) directly on held-out fields as [sum of marginal NLLs] - [joint NLL] at
  matched trunks, per budget T in {7, 17, 27, dense};
- report the Delta(T) = L_D(x | empty) - L_D(x | z_1:T) column for the causal family and
  the render-MSE column for both;
- calibration audit: predicted sigma at content-free positions must recover the declared
  lowfloornoise floor in both families.

Caveats owned: shared-alpha is an assumption; a_c > a_b is a hypothesis about multi-task
tension, not a law; TC estimates at small T require trunks good enough that the gap is
not dominated by optimization error. The forecast's only strong claim is the floor
separation, which is arithmetic, not fitting.
