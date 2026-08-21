# RVQ overfit intervention receipt, 2026-08-21

Causal probe demanded by the user: if a k-tree critical field for a
point corpus cannot be overfit in two minutes, the mechanism was
misidentified or the procedure carries a defect.  Probe: twelve fixed
dragon documents (pool-12 artifact, epsilon fixed 0.003, fixed
geometry and weights, unbudgeted), 120 seconds, 264 applied updates,
zero skips.  Config `sit_sparse_multilod_rvq_overfit_2min.json`;
evidence mirrored to `figures/training_evidence/rvq_overfit_probe/`.

## Result (final evaluation, n=8 draws, mean +- std)

| route mode | decoded/target rows | spatial corr | coefficient MSE |
| --- | ---: | ---: | ---: |
| ground_truth | 1.000 +- 0.000 | 0.9435 | 0.0120 |
| a_only (field -> sampler) | 0.825 +- 0.035 | **0.9207 +- 0.0075** | 0.0159 +- 0.0009 |
| b_only (field -> RVQ -> sampler) | 0.924 +- 0.033 | **0.4113 +- 0.0023** | 0.2237 +- 0.0034 |
| public (both) | 0.850 +- 0.060 | 0.4105 +- 0.0091 | 0.2301 +- 0.0068 |

Training trajectory: B field NLL 2.88 -> 0.579, A NLL -> 0.555, still
descending at cutoff; `epsilon_ztc_field_rvq_fit_loss` plateaued at
1.554.  RVQ sampling temperature 0.139 (near-modal), prefix dropout
0.0, six active stages, all field operands finite.

## Verdict

The continuous field learns and routes: A's directly-sampled routes
reconstruct at 0.92 correlation on the memorized corpus.  The
RVQ-compressed field program does not: B retains MORE rows (0.92
count ratio) yet reconstruction collapses to 0.41 because the retained
addresses are wrong - the program is count-calibrated and
address-miscalibrated.  A six-stage 256-way code failing to fit twelve
field maps in 264 updates is not slow learning; it is the RVQ fit
optimization defect the 2026-08-11 campaign already documented (Adam
neutralizing the RVQ weight, shots 12-14) and that was never repaired
when field supervision was.  Public-route transport collapse is
therefore fully attributed: field healthy, sampler healthy,
quantized-program optimization broken.  "The RVQ is young" is
retracted; the RVQ does not converge on a memorization task.

Instrument gap found en route: the per-stage RVQ usage-entropy and
codebook-utilization telemetry promised by the scheduled-distribution
note is absent from training telemetry, so dead-codebook collapse
versus gradient starvation cannot yet be distinguished from reports;
that telemetry is the next diagnostic requirement, followed by the
gradient-path inspection of the RVQ fit term.
