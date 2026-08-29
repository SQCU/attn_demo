# Joint production-autoembedding shakedown (r6)

First joint run to take a training step under the pyramid contract (every
2026-08-28 series before it — codex's included — died in audio analysis
with zero steps at the H200-sized 320/640 batch). 28 steps / 604 s on
ws-2 GPU0 (RTX 5090 32GB), batch 32/64, revision `eeb40f64`, invocation
`d2bf8b79607ed21d`, receipt `evidence_complete` (initial/middle/final
checkpoints + telemetry). One shared policy, all four sources in every
batch; conditioning sigma bound online from the run's own stream
(`online_population_root_mean_square_v1`) — no frozen entries anywhere.

Backbone-free recovery estimate (task-coefficient MSE after `c_out`, per
source):

| step | seconds | loss | haar_dragon | audio | motion | pulse_echo |
|---|---|---|---|---|---|---|
| 1 | 18 | 9.4570 | 5.184 | 0.04257 | 0.1644 | 7.924e-05 |
| 7 | 153 | 3.5719 | 3.08 | 0.008835 | 0.01682 | 6.917e-05 |
| 14 | 327 | 5.6428 | 3.275 | 0.02704 | 0.07426 | 5.665e-05 |
| 21 | 474 | 4.8948 | 2.693 | 0.02576 | 0.03363 | 0.0001092 |
| 28 | 604 | 2.4040 | 0.9844 | 0.01188 | 0.02378 | 6.507e-05 |

Every column falls monotonically-ish across the run: the shared
embedding/unembedding pair reduces recovery error on all four sources
jointly — the acceptance-doctrine direction (one run, joint batches, no
per-source policies). Declared shakedown, not acceptance: epsilon policy
coordinates remain uncalibrated for the pyramid contract, and throughput
(~3.9 docs/s) is dominated by the audio complete relation (~6 rows per
sample), a standing allocation-hygiene item.
