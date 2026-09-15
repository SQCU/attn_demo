# Real training iteration costs

The active user objective is to explain the fragmented gradient work, simplify and deregress the implementation, and demonstrate substantial improvements to actual training iteration from related and unrelated root causes. Completion is not established yet.

The previous profiler implemented a separate gradient-only loop with model-dtype leaf gradients and no optimizer update. It could locate kernels, but its durations were not training bandwidth. `tools/profile_task_basis_training.py` now observes the normal configured trainer, including independent sampling, both 320-document microbatches, FP32 accumulation, optimizer updates, telemetry and checkpoint publication. The duplicate loop and its separate checkpoint/allocator machinery were deleted.

## Measured baseline

Runtime revision `27d9dcc7`, pinned DCA `a3032118`, DFT `c71be5c9`, Torch 2.13/CUDA 13.0, H200, CUTLASS DSL 4.6.0. Config `configs/text_iteration_baseline_20260914.json` imports the existing configuration and uses a 120-second training budget. Four 640-document updates completed at 76.076, 96.877, 114.266 and 134.403 training seconds. The last in-flight update finishes after the budget. Warm intervals were 20.802, 17.388 and 20.138 seconds, or 30.77, 36.81 and 31.78 documents/second. The first warm interval includes the middle checkpoint. CPU call profiling remains enabled in both comparison arms and adds overhead.

The complete profile records 34.94 seconds in native kernel builds, including 32.01 seconds when source working-set allocation lazily loads the segmented-reduction kernel. This cost occurs inside the first training update. It also records 9.85 seconds in fsync across the run's durable publications. Those are distinct from neural forward/backward costs. The source profile contains 1,792 nonzero calls and 513 repeat_interleave calls over four updates; their CPU times include waiting for pending GPU work and cannot be added to device timings from a different run.

## Corrections under evaluation

- Causal schedule construction propagated reachability across every request for log2(N) rounds. The same strictly advancing cover chain is now visited once on device, preserving the existing capacity cuts. This recovers direct chain traversal without the older host-per-cut synchronization. Historical evidence: `b263b91f:src/data/local_causal_cones.py:maximal_capacity_partition` (the earlier greedy cover construction).
- The shared model configuration did not expose the FlexAttention kernel backend. The constructor now passes the declared backend through the existing DCA API. Portable defaults explicitly select TRITON; the H200 comparison selects FLASH for both backbones and both estimator heads through shared configuration.
- Resolving the dependency graph exposed a contradictory DCA pin in DFT's transitive metadata. One graph-wide DCA override now retains the actually selected revision. FlashAttention 4.0.0b16 is compatible with DFT's pinned CUTLASS DSL 4.6.0; newer Flash releases require a different CUTLASS version. The regenerated lock records the coherent graph.
- First Flash execution at `19f25734` failed before any optimizer update because dynamic mask closures captured Python symbolic scalars. Revision `be3f7e67` moves mask limits to device operands and uses nonnegative gathers instead of indexing with implicit negative-index wrapping. The mathematical visibility relation is unchanged. The failed source revision, log, and initial checkpoint remain retained.

The [PyTorch Flash integration documentation](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/) describes support for the same custom masks and sparse block relation on Hopper. Its reported performance is not evidence for this repository; the actual comparison is still running.

## Actual streamlined Triton result

Runtime `a88847e1` completed four real optimizer updates with unchanged 320/640 document geometry. Warm intervals were **15.191, 15.031 and 14.982 seconds**, mean **15.068 seconds**, compared with baseline mean **19.442 seconds**: **22.5% less update time, 29.0% more throughput (32.918 → 42.474 documents/second)**. This is a short profiled observation, not a confidence interval or the requested sub-second result.

The first update took 82.630 seconds versus 76.076 baseline. Entire-run wall time was 146.534 seconds versus 148.136 baseline. Newly namespaced expert kernels compiled during startup; warm cadence improvement must not be represented as a comparable improvement in total cold-run time. First-update objective relative difference was 0.00001355. Later objectives are not numerical-equivalence measurements because the configured learning rate depends on elapsed wall time.

The durable checkpoint owner now snapshots tensors once to pinned CPU storage and records device completion events. One bounded writer waits for those events, serializes and fsyncs the immutable snapshot while training can continue. Subsequent publication and trainer exit drain the writer. The run completed all four publications. Baseline's synchronous fsync cost was 9.85 seconds. Profiled CPU call totals can include asynchronous compiler/profiler effects; actual optimizer telemetry and outer elapsed time own the throughput claim.

![Actual optimizer timing](../figures/training_evidence/iteration_comparison_20260914/iteration_seconds.png)

Machine-readable observations: `figures/training_evidence/iteration_comparison_20260914/comparison.json`. Baseline checkpoints and their SHA-256 receipt are committed locally; streamlined checkpoint collection is in progress.

## Additional defects exposed and corrected

1. Dynamo lifted an unused symbolic tensor length into the scalar mask closure. DCA revision `8f6fd040fe8573101234033787f1c765f9d02536` removes only unused captured operands at its existing compilation boundary, preserving dynamic tensor shapes and the mask expression. Flash compilation passed the earlier symbolic-capture rejection after this change.
2. DFT bundled its modified expert kernel package as `quack`, the same import and operator namespace installed by Flash's upstream dependency. Installing Flash overwrote `configured_tile_family` and prevented even the Triton model from starting. DFT revision `401707ffd9043257d8af50fc27628d7dcee1c948` moves its single bundled implementation to `dft_quack`, including operator registrations and callers. Upstream `quack-kernels` now has distinct ownership. No installation-order workaround or alternative expert implementation remains.
3. Flash's captured-buffer lowering rejects `gather`, and rejects scalar-only subtraction on its realized captured buffers. Shared masks now use supported indexing and compute terminal-minus-one once outside the scalar program. These were compiler integration failures before any Flash optimizer update, not successful speed measurements.
4. Field-head cover construction rebuilt geometry and coefficient intersections, edge identities and document offsets which neither head consumed. The named projection now returns only the three consumed positional tensors: key event positions, parent key positions and query event positions. Source-side sequence identities remain intact. The accepted-parent interval includes the document boundary and already proves same-document membership and causal event order, so the mask no longer reloads document IDs or event positions per pair. Explicit event positions still reach RoPE.
5. Field-head masks classified every tile as partial. Full visibility now follows from the intersection of the queries' monotone visible intervals: `key_start >= first_key[last_query]` and `key_end <= parent_key[first_query]`, excluding terminal padding. One shared sparse-neighbour partitioner serves self-attention and field-head masks. The classifier visits bounded sparse neighbour lists, never a dense token-pair table.

## Backend control and matched update observations

Flash completed a full optimizer update at runtime `e2656b3d`. Cold first-update time was 132.084 seconds and whole-run time 150.733 seconds; the profiler recorded 76.930 seconds in ten CuTe compiler calls. There was no within-budget optimizer update and therefore no budget checkpoint in this cold run. The completed in-flight update is retained in middle/final checkpoints.

The repeated Flash run (`bab9f7bf`) completed three updates at 98.808, 110.013 and 120.830 seconds. Its first update still incurred 63.740 seconds in ten compiler calls: the cache did **not** remove process-start compilation. The two warm intervals were 11.204 and 10.818 seconds.

The final Triton control (`d03e6c69`) executes the same simplified intervals/full-tile dataflow with only the declared backend changed. It completed six updates. Compare the same first two warm update ordinals in every arm:

| Actual configured trainer | Mean seconds / 640 documents | Documents / second |
| --- | ---: | ---: |
| Original Triton baseline | 19.095 | 33.517 |
| Schedule + checkpoint changes, Triton | 15.111 | 42.352 |
| Simplified field context and masks, Triton | 14.192 | 45.097 |
| Same final dataflow, Flash | 11.011 | 58.123 |

The matched observations show **42.3% less update time / 1.73× throughput** overall. The interval simplification improves the matched Triton window by 6.1%; Flash further reduces that window by 22.4%. These are short observed comparisons, not confidence intervals. Later Triton intervals rose to 17.009 and 18.516 seconds; all intervals remain in the JSON. Different wallclock learning-rate trajectories, sampled documents and expert routing can affect later cadence.

Startup is a separate result. Final Triton's first update took 49.763 seconds, while repeated Flash took 98.808 seconds. Within the 120-second training budgets, final Triton retained five updates and repeated Flash retained two, with each completing one further in-flight update. Flash's better warm cadence does not make it the short-run winner. Portable defaults continue to select Triton.

The obsolete objective-gradient probe called a removed private trainer signature and retained a separate gradient-only execution path. It has been deleted; its prior evidence and executed source commits remain preserved. The live profiling command observes the ordinary training policy.

Failed Flash attempts retain distinct logs and source commits. Initial snapshots have been verified locally; remaining trained checkpoint collection and reconstruction evaluation are ongoing. No sub-second update or recovered OCR learning is established by these timing observations.

## Reconstruction and the paired coefficient gain

Stagewise interventions reject complete input invariance, but expose a much weaker result than useful autoencoding. At the final interval-Triton budget checkpoint, ordinary coefficient error is 27.1% below the zero-input intervention and 31.3% below permuted latent rows. All 16 documents respond usefully to those interventions. Packing has zero squared error, and all 56,320 selected row identities match. Nevertheless, coarse coefficients improve 61.4% over a zero predictor while detail coefficients improve only 5.1%. Final rendered OCR has zero recovered words and character error 0.9437. The visible reconstruction is still a coloured lattice. These observations are retained in `iteration_conditioning_families_20260914` and `text_iteration_intervals_20260914`.

Source review found a provable inconsistency in the recent one-sided fan-in correction. With live patch width D, its encoder gain was sqrt(H/D), but the decoder did not apply the reciprocal. An overlapping learned affine pair cannot simultaneously have product I/8 for D=8 and I/4.6188 for D=24 at H=512. The shared projection owner now applies paired gains, controlled by the mandatory default exponent 0.5. The compact standalone composition cancels them on its linear part and scales only its intercept; its backward uses that same intercept gain. This fixes width consistency, not an assertion that arbitrary independently initialized matrices are inverses. The exact algebra lives in [the authoritative sequence specification](../docs/literal-metadata-coefficient-sequence-revision-plan.md).

Authoring revision `2860c909`, runtime `484be77a`: the corrected production autoembedding policy completed **99 actual 640-document optimizer updates in 60.052 seconds**, with recent intervals approximately 0.43–0.54 seconds. Initial OCR word support was zero and character error 0.81855. Final OCR word support is **1.0**, character recovery **1.0**, and character error **0.0**, across the retained eight OCR examples. Mismatched word support is zero. The actual rendered reconstruction below is readable. Checkpoints are retained locally and all three SHA-256 values match the runtime receipt.

![Production autoembedding after 60 seconds](../figures/training_evidence/text_paired_gain_autoembedding_20260914/haar_tinystories/final/artifacts/source_identity_859_uniform_pdf_budget_4096_replay_92756_reconstruction_source_authored_sampled_field_target_and_inverse_haar_reconstruction.png)

The same gain law in the full backbone completed seven updates by 125.528 seconds, with six within its 120-second budget. Its final OCR word support remains zero and character error is 0.94350. Budget-checkpoint detail error improves only 2.36% over zero; coefficient-zero and latent-permutation interventions worsen overall error by approximately 7.47% and 8.92%. Thus paired gains alone do **not** repair full-backbone learning. Sequential production affines and their compact composition agree to normalized MSE 9.66e-8, maximum BF16 difference 0.0078125. The successful standalone result localizes the remaining failure beyond the common affine/packing/synthesis path, without proving which backbone component is responsible.

The ten-minute configurations retain the same production model, ragged batch geometry, selected basis and evaluation identities. The full-backbone arm selects the measured faster Flash backend; the standalone arm uses its actual production affine modules. These are single-source development diagnostics, not four-source acceptance. They run through the normal training/evaluation command, with no CPU profiler. The full run has now completed; the separate ten-minute standalone arm remains in progress.

The full-backbone run completed 47 updates within 600 seconds and one in-flight update. OCR word support rose from 0 initially to 0.50 at the middle checkpoint (21 updates, 307.237 seconds), then 0.75 at the final checkpoint (48 updates, 607.806 seconds). Final character error is 0.13095. **These final OCR figures are at approximately 608 seconds, not the strictly within-budget checkpoint.** The latter has coefficient MSE 0.0390352, approximately 94.8% below coefficient-zero and latent-permuted interventions, and detail error 42.0% below a zero predictor. This establishes structural recovery with the corrected model after longer optimization; it does not isolate one fix as the cause. The [project regression record](../docs/autoencoding-ocr-regression-recovery-20260914.md) consolidates provenance, actual rendered evidence, limitations and recurrence diagnostics.

The short backbone's OCR character recovery is 0.10271 versus 0.14920 under mismatched target/output pairing. On this small retained sample it does not beat even that counterfactual, despite measurable coefficient dependence. The affine result is 1.0 versus 0.27679 under mismatched pairing, with word support 1.0 versus 0.0. This distinction prevents a nonconstant output or falling scalar objective from being accepted as structural recovery.

## Further historical controls

The August 8 retained bandwidth observation at `8989a8b2c11c796edbf846aa8b1313e3f8758142` reports 801.1 documents/second for eager encoder execution and 1445.4 for its CUDA-graph encoder execution, on a 5090 with 16 documents and 9,283 coefficient rows. Those are encoder-only timings; the receipt's `backward_validated` field does not make them full-optimizer timings. They remain evidence for recovering efficient execution, not a matched numerical ratio against today's 640-document complete training update.

Final LayerNorm and independent latent projection/embedding already appear in the pre-port transformer at `749ceb31`. The observed radial-response attenuation is therefore a candidate conditioning issue, not a newly proven consolidation regression. By contrast, the oldest tied-coordinate implementation at `90af8a32` explicitly used orthonormal analysis and its adjoint. Its fixed-channel architecture is not restored. The current shared affine policy's successful optimization demonstrates that its independent matrices can learn the needed reconstruction in this image diagnostic.

`tools/profile_task_basis_training.py --gpu-trace` now uses PyTorch's optimizer post-step observation hook to advance a bounded device trace: two intervals skipped, one warm-up, one recorded. It observes the same actual trainer and optimizer, without a substitute gradient loop. The trace will distinguish device kernel work from the CPU profile's synchronization sites; CPU blocking durations alone cannot establish their underlying device cost.
