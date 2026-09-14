# Training attention regression investigation

The user requested source/history review and removal of dense materialization, masking, attention, and repeated-streaming regressions. The pre-change production profile is retained under `figures/training_evidence/training_profile_20260914` (runtime revision c54d9c2b; initial corrected checkpoint). Sixteen fixed evaluation documents are a profiling workload, not a change to the 320/640 training batch.

Warm preparation took 0.288329 seconds and joint forward/backward 4.336633 seconds. The profile contains 838 epsilon estimator attention calls, 966 total attention calls, and 1,932 RoPE applications. The estimator loops in 128-query chunks and passes the full K/V carrier to each chunk. Each attention invocation repeats the full K rotation and its backward work.

History: 4d5543a8 removed a dense token-by-key-block incidence construction but retained this query loop. Its contiguous interval band is the useful recovered construction. The new lowering batches all candidate blocks and obtains the backward transpose from monotone interval endpoints with searchsorted. It retains the exact element predicate: same document, physical key interval ending at the accepted parent, and induced key position no later than the parent. No query-by-key incidence table is constructed. BlockMask requires rectangular sparse neighbour lists; their two maximum degrees cross to the host once per candidate cover to allocate only these lists. This is an explicit remaining compact synchronization, not a claim of a completely synchronization-free call.

Historical 9402b989's 1695.52 documents/s record uses identity_v0 with zero encoder and decoder layers. The historical full SiT configuration at b524ee5c has the same 8+8 layers, width 512 and 4096-token attention window as the contemporary model. The H200 runtime is shared with an unrelated VLLM process; GPU process telemetry is retained with the wallclock comparison.

## Measured deregression

All measurements use the same initial checkpoint, 16 fixed documents, 56,320 selected coefficient rows and 16 backbone calls. These are warmed production forward/backward profiles, not optimizer throughput. There is no change to loss weights, head stop-grad/STE semantics, row budget, model width/depth or attention visibility.

| Runtime revision / change | Preparation (s) | Joint forward/backward (s) | Relative speed |
|---|---:|---:|---:|
| c04b320e, original | 0.287124 | 4.308447 | 1.00x |
| 47912f42, one sparse attention per cover | 0.286683 | 1.950614 | 2.21x |
| 4f4cf63f, shared embedding/geometry and head backward | 0.286668 | 1.648367 | 2.61x |
| 3879e292, compact scatter and known row extents | 0.270373 | 1.460509 | 2.95x |

The complete preparation-plus-backward workload improves 2.66x. Estimator attention calls fall from 838 to 20, total attention calls from 966 to 148, RoPE applications from 1,932 to 296, mask builds from 838 to 10, and censored input materializations from 20 to 10. The backbone still performs all 128 layer calls. Both field objectives participate in the same per-cover backward traversal; the deep field remains detached as the shallow target.

Ragged owner expansion now receives already-known extents where available, avoiding redundant device reductions. Literal/continuous interleaving reuses those extents for allocation. Patch packing uses a compiled masked scatter-add instead of two Boolean-compacted index arrays; vacant lanes contribute exact zeros. Ordered document offsets are obtained by searches rather than dynamically sized bincount results where the relation is already sorted. RVQ token carriers may have excess physical capacity; their logical offsets, not carrier shape, define concatenated token counts. The first compact-packing attempt incorrectly equated these quantities and failed before completing a workload. That committed revision and its failure log are retained; revision 3879e292 fixes the mistake.

The final gradient comparison retains every gradient tensor and reports all 212 participating parameter names, with no missing or additional parameters. Relative L2 differences from the original: all parameters 1.62905e-5 (0.001629%); shallow estimator 2.70908e-4; deep estimator 4.78693e-4; backbone 2.18447e-8. Overall cosine similarity is 0.999999999867. Remaining differences are consistent with regrouped floating-point reductions; the aggregate objective differs by 0.5 out of 6,844,364. Full per-parameter energies, inner products and maximum coordinate differences are retained, rather than a pass/fail threshold.

## Remaining cost and full training measurement

The device trace of the shared-input revision records 445 cudaStreamSynchronize calls totaling 628 ms, 1,515 cudaMemcpyAsync calls and 16,495 cudaLaunchKernel calls. Of the synchronized time, about 369 ms is under explicit or Boolean-index nonzero and 168 ms under repeat_interleave. These figures include preparation and profiling instrumentation, precede the final compact-packing change, and are not estimates of a dedicated-GPU training step. They demonstrate substantial host overhead remains; this work does not establish a 1000x end-to-end speedup.

A matched 600-second run at the production 320/640 batch geometry is executing at runtime revision 7d0065a9 under `configs/text_isowallclock_attention_20260914.json`. Its first optimizer transaction plus checkpoint publication takes 63.8 seconds versus the prior corrected run's 156.4 seconds. Final in-budget throughput and reconstruction/OCR outcomes will be recorded after completion.

The artifact manifest verifies 195 files from the completed original comparison and profiling revisions against the remote SHA-256 digests, with no missing or mismatched files. Live GPU telemetry and the new training run are collected separately on completion.
