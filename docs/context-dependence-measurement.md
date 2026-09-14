# Context dependence and autoencoding failure

> "construct a measure or pseudomeasure that identifies outputs which are completely invariant to the input ctx, and use it to identify whether your embedding inputs are invariant to the input signals, whether the transformer's outputs are invariant to their embedded inputs, etc., and use this for extremely callous eval emasurement of whether your autoencoder fails to autoencode anything at all"
>
> — User, 2026-09-14

For a fixed source-authored row layout and a production stage h, define

    d_h(x, x') = ||P h(x) - P h(x')||_2 / sqrt(m).

P selects m fixed seeded coordinates (all coordinates when small). This is a
pullback pseudometric: zero means indistinguishable under this observation,
not necessarily identical hidden states. The evaluation also hashes the full
contiguous tensor bytes, recording bitwise equality independently of P. Full
activations are streamed through host memory one at a time and discarded; only
bounded samples and scalar receipts survive. Hash equality is evidence of
bitwise invariance, subject to the usual cryptographic collision limitation.
These transfers are evaluation instrumentation, not training throughput.

For magnitude comparisons report

    response = sqrt(sum ||P h(x') - P h(x)||^2 /
                    sum (||P h(x')||^2 + ||P h(x)||^2)/2).

This relative statistic is not itself claimed to satisfy a triangle inequality.
Raw distances remain available. Report identical-input repetition alongside
all interventions so floating-point/nondeterministic variation cannot be
mistaken for input dependence. Nonfinite values are reported as failures of the
observation, never hidden by a finite denominator replacement.

The production evaluator prepares source values, selection, geometry, literal
metadata, and sequence ordering once. It runs the actual embedding, 8+8 SiT
layers, latent maps, and unembedding with these interventions:

- original coefficients and an identical repeat;
- coefficient sign inversion, amplitude doubling, seeded coordinate sign scrambling, and zeros;
- zero encoder latents and a seeded permutation of latent rows at the decoder latent embedding input;
- zero metadata embeddings in both backbones, preserving sequence extents.

Value interventions deliberately hold metadata fixed. Sign interventions
preserve individual scalar magnitudes and support significance; they isolate
value transmission from possible metadata shortcuts. Metadata and latent
ablations are causal diagnostics, not valid replacement training tasks.

At every coefficient terminal, targets and outputs align through the original
`complete_row_storage_positions`, with live scalar lanes and population c_out
from the shared header. The evaluation sums float64 task-coordinate errors and
int64 cardinalities per document. No inferred coordinate identity or retained
per-coefficient comparison table is introduced.

Autoencoding credit requires more than a nonzero response. Compare original
squared error E to coefficient-zero and latent-zero errors E0, reporting
`(E0-E)/E0` both in aggregate and per document, with undefined ratios explicit.
Nonpositive gain means the actual values/latents do not improve reconstruction
over that model's own ablated output on that population. Also report the zero
predictor error (target energy). Coefficient-negation output is measured against
both the original and negated target; a responsive but wrong map earns no
reconstruction credit. The full-source zero predictor and ablated model are
different controls and must not be conflated.

This experiment cannot prove input invariance over all possible signals or
identify all rank-deficient directions. Nor does a positive gain establish
readable text or generalization. OCR and existing synthesis diagnostics remain
necessary, and a repeatable common lattice is not successful autoencoding.

Run through the existing checkpoint/session/source path:

    python tools/measure_task_basis_conditioning.py \
      --configuration configs/text_isowallclock_attention_20260914.json \
      --checkpoint runs/text_isowallclock_attention_20260914/budget.pt \
      --output figures/training_evidence/context_sensitivity_20260914

Latent-row permutation preserves the exact multiset of decoder input vectors per continuation, including zero rows. It breaks their assignment to output positions without changing their marginal scale. Improvement over this control is stronger evidence of useful correspondence than improvement over a potentially out-of-distribution all-zero latent alone. It is still an intervention, not a valid alternate source sample.

## Live projection fan-in

The observed RGB patch projection consumes D = K*C = 8*3 = 24 lanes. Its
parameter bank is H by H with H = 512, and `_TorchLinear` initializes using
fan-in H. Selecting the live H by D rectangle retained variance 1/(3H), rather
than the ordinary live-fan-in variance 1/(3D). Under independent unit-variance
inputs, the output variance is D/(3H), a factor D/H below that initialization
law. This is a projection scale mismatch; it is not evidence of rank loss.

The corrected production embedding is

    E_d(x) = W[:, :D_d] (sqrt(H/D_d) x) + b,
    D_d = K * source_declared_channel_count[d].

The unembedding consumes H lanes and needs no analogous gain. Missing patch
slots do not change D_d. Batch carrier capacity does not change D_d. Population
c_in/c_out and normalized coefficient targets remain unchanged. The same
`coefficient_projection_input` operation precedes the full embedding, each
censored patch-column contribution, and the fused standalone affine replay.
The replay's intercept remains W_out*b_in + b_out; only its input-dependent
term receives the gain. This changes the function of an existing checkpoint
and is reported as a controlled model intervention, not as retrained recovery.

For the standalone affine pair, write normalized coefficient column `c`, live
embedding rectangle `E`, unembedding rectangle `U`, and `g=sqrt(H/D)`. Then

    z = g E c + b_E
    c_hat = U z + b_U
    c_hat = g U E c + U b_E + b_U.

There is no claim that `U E = I`; these are independently learned parameters.
For live-coordinate mean squared error, let `delta = 2(c_hat-c)/D`. The exact
single-patch derivatives are

    dL/dU = delta z^T
    dL/dE = g U^T delta c^T
    dL/dc_input = g E^T U^T delta.

The last expression treats the target as fixed, as the training computation
does. In the full model, replace `U` in the input-gradient chain by the actual
Jacobian of the intervening encoder, latent projection and decoder. A nonzero
input derivative proves neither correspondence nor useful reconstruction.
Layer normalization can cancel a uniform amplitude change in its normalized
branch while the unnormalized residual branch still changes; it does not make
the observed fan-in mismatch irrelevant. Gradient gains also cannot be inferred
from the input multiplier alone after the network state and residual change.
