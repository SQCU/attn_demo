# Full-backbone replay and stale training interfaces

Full training used to execute each deep epsilon encoder and each decoder's
encoder dependency under `no_grad`, detach the output, then execute the same
encoder again to propagate its cotangent. This happened even with
`backbone_activation_recomputation: false`. The shared forward and trainer now
retain their ordinary autograd graphs and backpropagate once. The existing
configuration still controls layer-level activation recomputation.

Tracked continuations own their live-sized staging and routing storage until
backward finishes. Otherwise subsequent dependency spans would overwrite saved
operands. No-grad execution retains its reusable capacity-owned workspace.
Router counts still accumulate into the enclosing execution's existing owner.

Other corrections in the surviving source:

- Complete-autoencoder evaluation no longer computes and discards a separate
  epsilon field. The removed invocation also used a stale function signature.
- The decoder consumer receives `TaskBasisDecoderSpanOutput` directly. The
  replay-only product, cotangent return protocol and forwarded counters were
  deleted.
- Empty gradient-accumulator `begin_microbatch`, `accumulate` and `finish`
  methods and their calls were deleted. Registered hooks still own FP32
  gradient accumulation.
- The wallclock learning-rate updater receives the underlying AdamW optimizer,
  which owns `param_groups`. Passing the FP32 master wrapper previously raised
  `AttributeError` after a complete backward pass.
- Epsilon query tiles no longer construct document histograms, prefix offsets
  and repacked candidate products that the attention mask never consumed.
  The mask reads the parent/document slices directly; exact causal predicates
  are unchanged.
- Remote control commands use a separate SSH connection from bulk artifact
  copies. Producers remain independent of controller liveness.

## Executed evidence

The original TinyStories full-backbone configuration, source `517115a3`, failed
before model execution. Constructing the complete layout for a heterogeneous
320-document microbatch had already allocated 101.41 GiB in Torch when another
14.25 GiB stage array was requested. The unrelated GPU process remained
running. The failure checkpoint, log, CUDA capture and verified receipt are
retained under `runs/text_full_backbone_20260913` and its configured evidence
mapping. All five manifest entries match local sizes and SHA-256 hashes.

The existing smaller Dragon geometry, source `3d67fe45`, completed backward for
both physical covers of a 640-document optimizer batch. It then exposed the
stale optimizer interface above, before applying the update. Its 15-second
Python stack capture contains 1,513 samples with no sampling errors. Its CUDA
API summary records 3,035,018 `cudaLaunchKernel` calls and 56,508
`cudaStreamSynchronize` calls; the latter total 29.69 seconds. These totals
include startup/compilation and are not a steady-state throughput result.

The profile and stack capture motivated removal of the unused per-query-tile
histograms. The subsequent full-training diagnostics use source `694b0d75`,
the unchanged model and 320/640 batch geometry, with the existing smaller
Dragon source geometry. They are development diagnostics, not original-text
throughput measurements or four-source joint acceptance.

## Remaining work

Complete-target preparation still eagerly expands whole-microbatch layouts.
It needs bounded layout and decoder scheduling while preserving the complete
decoder target. Reducing selected conditioning does not remove this defect.
The estimator still tiles queries in Python and repeatedly invokes attention
on the same key/value stream. The replay removal does not establish parity
between full-backbone training and backbone-free autoembedding.

No tests or pytest were added or run. All executed source revisions were
committed and pushed before execution.
