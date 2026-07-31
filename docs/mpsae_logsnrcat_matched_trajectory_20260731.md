# MPSAE versus Morton LogSNRCat: matched wallclock and byte trajectory

This report records the first completed matched comparison after replacing the
dense selected-attention and relaxed sparse-cross feature expansions. Both
codecs consume the same ragged dragon coefficient source, use the same Morton
prefix policy and held-out sample keys, train for approximately ten active
minutes, and decode from their serialized center representation alone.

The generated evidence is under:

- `figures/training_evidence/mpsae_ragged_logsnrcat_comparison/`
- `figures/training_evidence/logsnrcat_morton_ragged_comparison/`
- `figures/training_evidence/mpsae_vs_logsnrcat_comparison/`

The comparison rate is 1,293 MPSAE tokens, or 5,500.75 framed bytes, versus
the 5,731-byte mean payload of LogSNRCat level 3. MPSAE is therefore 4.02%
smaller at this comparison point. This is a rate match, not a quality match.
Neither codec reaches recognizable conditional reconstruction, so no honest
compression advantage at a shared quality threshold has yet been attained.

## Training transaction

MPSAE completed 31 optimizer updates over 607.112 active seconds and consumed
440 independently shaped images. Its active rate was 0.7247 images/s.
LogSNRCat completed 84 updates over 600.520 active seconds and consumed 352
images, or 0.5862 images/s. At the configured reference image sizes these are:

| codec | images/s | JPEG-Q2-equivalent bytes/min | JPEG-Q80-equivalent bytes/min |
|---|---:|---:|---:|
| MPSAE | 0.7247 | 238,861 | 942,398 |
| Morton LogSNRCat | 0.5862 | 193,186 | 762,194 |

The measured MPSAE critical-batch estimate moved from approximately 70 early
in the run through lower estimates and ended at 324, with the configured cap
requesting an effective batch of 64. The runner increased accumulation from 8
to 16 within the run. Its per-update reconstruction objective is not monotone:
different sampled rates and fields move the raw covariance-dominated objective
over roughly 79 thousand to 1.14 million. Held-out fixed-rate evidence is the
meaningful descent measurement.

Both runs remain within the same 16,384-image linear learning-rate warmup. At
440 and 352 images respectively, neither experiment completed even 3% of that
warmup. The result is an early-trajectory comparison under a shared protocol,
not a claim about either architecture's converged fit.

## Matched-rate held-out trajectory

| codec | time | coefficient metric bundle | color-histogram W1 | SDF/SVG transport | spatial correlation |
|---|---:|---:|---:|---:|---:|
| MPSAE initial | 0 s | 2,217,074 | 19.3594 | 0.229816 | -0.001543 |
| MPSAE final | 607.1 s | 2,170,260 | 19.2578 | 0.227663 | -0.001525 |
| LogSNRCat initial | 0 s | 0.801686 | 0.496871 | 0.467357 | -0.000513 |
| LogSNRCat final | 600.5 s | 0.801558 | 0.496568 | 0.466214 | -0.000950 |

MPSAE does have a measurable held-out descent: 2.11% in the coefficient metric
bundle, 0.52% in histogram W1, and 0.94% in SDF transport. LogSNRCat is much
flatter: 0.016% in the coefficient metric bundle, 0.061% in histogram W1, and
0.245% in SDF transport. MPSAE's absolute final regret remains overwhelming:
its matched-rate coefficient bundle is 2.71 million times the LogSNRCat value
and its histogram distance is 38.8 times greater.

The apparently better MPSAE SDF transport is not evidence of better image
reconstruction. Its rendered output is high-energy, high-frequency chromatic
texture, while LogSNRCat is a near-black low-energy null. The spatial
correlations remain approximately zero for both. The evidence panels show that
the present contour transport summary assigns a favorable distance to some
noise-induced level sets. It must therefore be read jointly with histogram,
covariance, coefficient, and literal render evidence.

## Rate behavior

The final MPSAE coefficient metric bundle is:

| tokens | framed bytes | coefficient metric bundle |
|---:|---:|---:|
| 7 | 35.25 | 0.8929 |
| 17 | 77.75 | 3.3338 |
| 27 | 120.25 | 13.8733 |
| 1,293 | 5,500.75 | 2,170,260.5 |
| 5,100 | 21,680.5 | 4,582,165.5 |

More tokens make the current reconstruction much worse. The rendered spatial
variance grows from approximately 0.1 at seven tokens to hundreds or more at
JPEG-sized rates. This is the signature of an unconditioned additive writer:
every token emits hard-forward writes and destinations sum them, but there is
no destination-wise partition of unity or other rate-invariant aggregation
contract. The output energy consequently grows with token count before the
network has learned cancellation.

## Deficit order established by the reference class

1. **Make decoder aggregation rate-invariant.** Replace the unbounded sum of
   hard-forward token writes with a learned destination-wise normalized
   aggregation. A sparse selected-attention output followed by the permitted
   learned output-support gate is the direct formulation: the token weights at
   each destination form a normalized simplex before sparsification, so adding
   token opportunities does not increase field energy merely because the
   sequence is longer. This is an algebraic conditioning repair, not a fitted
   EMA or corpus scale.

2. **Remove triple physical decoder execution for prefix supervision.** A
   causal token stream already contains the states required at every prefix.
   Accumulating token effects once and taking loss taps at the configured
   prefix budgets preserves the three prefix objectives without constructing
   three decoder documents. This is the clearest immediate route from 0.72
   images/s toward useful training bandwidth.

3. **Normalize the metric bundle only after output energy is controlled.** Raw
   covariance error currently dominates by orders of magnitude and produces
   gradient norms from 5.7 million to 196 million. Dimensionless target-relative
   mean, RMS and covariance terms can make batches and rates comparable, but
   adjusting those weights before repairing the additive explosion would only
   disguise the decoder error.

4. **Rebase the warmup on an attainable optimization clock.** A ten-minute
   acceptance run must contain a meaningful fraction of Adam's warmup. The
   current 16,384-image schedule exposes both codecs only to tiny learning
   rates. This should be stated in optimizer-update or processed-byte units
   appropriate to the measured transaction, while retaining identical rules
   for both codecs.

5. **Treat FSQ as secondary.** Relative quantization error stayed near
   0.31--0.35 without categorical collapse. That is imperfect, but it is not
   the source of the multi-million-fold matched-rate regret. The public
   one-token Cartesian FSQ boundary should remain while decoder aggregation and
   loss geometry are corrected.

6. **Do not claim compression until a quality contour is crossed.** MPSAE uses
   4.02% fewer bytes at the plotted comparison point, but both outputs fail the
   conditional reconstruction gate and MPSAE is much worse in histogram and
   coefficient geometry. The next comparison must report bytes at a shared
   histogram/covariance/reconstruction threshold; until one codec reaches it,
   common-quality compression is undefined.

The reference class therefore separates stability from acquisition. Morton
LogSNRCat is a well-conditioned stable null whose loss barely moves. MPSAE has
a larger useful gradient and measurable held-out descent, but its decoder
parameterization turns additional rate into additional energy rather than
additional conditional detail. Destination-normalized sparse attention and
single-stream prefix taps are the two source changes that precede any further
scale experiment.
