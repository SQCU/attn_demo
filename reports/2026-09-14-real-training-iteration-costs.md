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
4. Field-head cover construction rebuilt geometry and coefficient intersections, edge identities and document offsets which neither head consumed. The named projection now returns only the five consumed positional tensors. The source-side censored sequence and its identities remain intact; only the unused intermediate work is removed. This correction is subsequent to the measured Triton arm and needs its own successful runtime observation.

Failed Flash attempts retain distinct logs and source commits. No Flash speedup or recovered OCR learning is established by this report yet. Full local collection and further runtime evaluation remain active work.
