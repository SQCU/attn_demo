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

Revision `0ed6f4a7` corrected the input variance but applied the gain only on
embedding. This note originally described that incomplete construction as
correct. Revision `2860c909` superseded it with reciprocal unembedding gain;
the former statement that unembedding needed no gain was wrong for the shared
variable-width affine pair.

The current forward, composed-affine intercept and backward law are owned by
the [coefficient-boundary specification](literal-metadata-coefficient-sequence-revision-plan.md).
Missing patch slots and batch carrier capacity do not redefine the declared
live width. Population `c_in/c_out` remain separate. The production full and
standalone paths use the same coefficient modules and gain configuration.

The [OCR recovery and regression record](autoencoding-ocr-regression-recovery-20260914.md)
distinguishes the proven width inconsistency from measured reconstruction
recovery. In particular, nonzero gradients or input response are not evidence
that a model reconstructs text.

Named encoder/decoder output-normalization bypass interventions retain and
return the actual final residual stream from each production backbone. They
are diagnostic interventions only. Their presence in the observer is not a
change to production normalization or evidence that normalization caused the
OCR failure.
