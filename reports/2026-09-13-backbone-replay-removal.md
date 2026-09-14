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
- FP32 master weights use the contiguous layout of the gradient buckets.
  The 16 native MoE gate/up model weights are column-major; preserving those
  strides in master weights made fused AdamW reject the update. Conversion
  now creates the correctly laid-out master in one allocation, removing the
  extra clone. Native model weight layouts remain intact.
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
histograms. The next diagnostic, source `694b0d75`, completed backward and
then exposed the fused AdamW layout mismatch. Its four manifested artifacts
also match their local sizes and hashes. The corrected optimizer run uses
`7dc1170f`, the unchanged model and 320/640 batch geometry, with the existing smaller
Dragon source geometry. They are development diagnostics, not original-text
throughput measurements or four-source joint acceptance.

Both corrected runs complete the existing training/checkpoint/evaluation path:

| Layer recomputation | Source | First-update loss | First-update seconds | Initial / final mean coefficient MSE |
|---|---|---:|---:|---:|
| Disabled | `7dc1170f` | 166.4537354 | 218.1600 | 0.17601368 / 0.15900786 |
| Enabled | `45708206` | 166.4523926 | 198.2706 | 0.17621185 / 0.15908859 |

Each row is one 640-document optimizer update, followed by initial, middle and
final evaluation of six documents. Both final states have zero nonfinite
elements among 166,478,086 floating model-state elements. Both encoder and
decoder backbone weights change. All six evaluated documents improve in the
disabled run. Startup/compilation and checkpoint publication are included in
the timing, and cache histories differ; this table does not establish a
steady-state speed comparison between recomputation settings.

The two initial checkpoint model states are bit-identical. Their evaluations
are not: 21 of 24 initial representative PNGs match byte-for-byte and initial
mean coefficient MSE differs by about 0.0001982. Final model-state differences
excluding router-load receipts have maximum absolute difference 0.0001221.
The retained comparisons document successful learning and finite execution,
not bitwise equivalence or an isolated recomputation-error bound.

## Remaining work

Complete-target preparation still eagerly expands whole-microbatch layouts.
It needs bounded layout and decoder scheduling while preserving the complete
decoder target. Reducing selected conditioning does not remove this defect.
The estimator still tiles queries in Python and repeatedly invokes attention
on the same key/value stream. The replay removal does not establish parity
between full-backbone training and backbone-free autoembedding.

No tests or pytest were added or run. All executed source revisions were
committed and pushed before execution.

All 198 manifest entries across the five executions match their retained local
sizes and SHA-256 hashes, and all 198 are tracked in Git. The numerical ledger
is `2026-09-13-backbone-replay-evidence.json`; model-state comparisons and the
original stack/profile summaries are retained beside it. The production source
is published as `34e09988`; later commits retain local evidence and receipts.

After collection, all three temporary backbone runtime checkouts and the
task-specific remote profile/transfer files were removed. The independent
dataset service (PID 514451), its base environment and the unrelated VLLM
process (PID 1373615) remain. Both temporary local controller checkouts were
also removed after their evidence was incorporated into this repository.
