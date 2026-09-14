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
