# Historical sparse-backend backward RCA

The model/trainer path discussed here has been deleted. This document retains
only the generally reusable reduction and scheduling diagnosis; it is not an
executable SiT experiment specification.

## Finding

The multi-second phase is not a six-second replay of a fast forward.  The
trainer has never measured checkpoint replay separately.  Its
`backward_and_gradient_reduction` span includes diagnostic reductions,
gradient-buffer initialization, all of autograd, copying every leaf gradient
into separate FP accumulation storage, and reduction completion.  Within
autograd, the original counted LayerNorm and bias parameter-gradient kernels
performed catastrophically contended reductions.  The projection and expert
implementations additionally serialize weight-gradient work into the
activation-gradient dependency chain.

The measured dominant defect was the parameter reductions.  DGRAD is required before the preceding layer can
run.  WGRAD is not.  The implementation nevertheless makes every preceding
layer wait behind the current layer's WGRAD.

## Operator-level root cause

A trace of the real batch-64 public trainer attributed 659.52 ms to 46
`_layer_norm_parameter_backward_kernel` calls and 337.84 ms to 53
`_bias_parameter_backward_kernel` calls.  Together they consumed 997.35 ms of
1,172 ms total measured CUDA time: 85.1% of the entire backward.

Both kernels divided the row axis into many programs, reduced a small row tile,
then atomically added every tile result into the same small parameter vector.
For a 50,000-row carrier and width 1024, thousands of CTAs repeatedly contended
over the same 1024 destinations.  This was not arithmetic required by
LayerNorm, bias, sparsity, or HumanSand.  It was simply an invalid reduction
algorithm.

DFT commit `55d184dd` replaces the contended atomics with FP32 tiled partial
reductions and a bounded final reduction.  Afterward, the two parameter kernels
together require 5.23 ms, a 190.6-times reduction.  The complete unprofiled
batch-64 backward fell to 0.17--0.22 seconds, versus 1.035 seconds before the
change.  Applied-update throughput rose to 110--126 images/s.

The public DFT numerical benchmark at 25,000 live rows in a 25,762-row carrier
and width 1024 reports exact BF16 agreement with the Torch reference for bias
input/bias gradients and LayerNorm weight/bias gradients.  LayerNorm input
gradient relative RMS error is `1.35e-5` with maximum absolute error `0.03125`.
All gradients are finite.  Median complete backward latency is 0.135 ms for a
counted bias and 0.297 ms for a counted LayerNorm.

The ordinary public trainer subsequently completed 53 finite batch-64 updates.
Settled forward/backward/optimizer spans were approximately 66--74 ms,
171--208 ms, and 34 ms.  A warmed batch-128 checkpointed run completed 12
finite updates with approximately 135--139 ms forward, 486--511 ms backward,
and 34 ms optimizer spans.  The batch-128 backward is therefore about 7.8
times faster than the 3.918-second reproduction and about twelve times faster
than the original 6.13-second observation.

This measurement corrects the earlier static-analysis emphasis: serialized
projection/expert WGRAD remains an architectural scheduling defect, but it was
not the cause of most of the observed 3.9--6.1 second span.  The contended
LayerNorm and bias reductions were the immediate regression.

## Measured contradiction

The public one-NFE trainer was rerun on an otherwise idle RTX 5090 using commit
`69d92b8`, one physical batch of 128 documents, one model call, a 50,118-row
workspace, and layer recomputation enabled.  The settled steps were:

| step | source | model forward | backward-labelled span | optimizer | images/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 390.9 ms | 137.4 ms | 3,916.0 ms | 33.8 ms | 28.5 |
| 4 | 395.7 ms | 139.7 ms | 3,918.1 ms | 34.0 ms | 28.3 |

An earlier trace of this same implementation produced the reported 6.13-second
span with a 222.95 ms forward.  The exact duration varies with routed geometry
and the implementation revision, but the contradiction does not: the current
repeat is 28.0 times the complete forward, while the earlier observation was
27.5 times the complete forward.

At batch 64 without checkpointing, the settled public trace was 74.97 ms for
forward and 1,035.37 ms for the backward-labelled span.  Removing replay thus
does not restore a normal backward ratio.  At batch 128, removing replay does
not fit in 31 GB: the process held 31.09 GiB and failed while requesting another
312 MiB.  Therefore two defects coexist:

1. generic autograd retains an excessive activation set;
2. checkpointing makes that set fit by replaying layers, but exposes an already
   pathological native backward.

A checkpointed layer can redo approximately the layer's forward work once.
Sixteen checkpointed backbone layers together constitute no more than another
encoder-plus-decoder backbone forward.  A 140--223 ms full model forward cannot
turn that replay into 3.9--6.1 seconds of legitimate computation.  Calling the
whole span “recompute” was factually wrong.

## What is weird in the implementation

### The timer hides the thing being diagnosed

The deleted sparse trainer constructed four full-context finiteness
reductions, zeros the separate accumulation banks, calls `loss.backward()`,
copies gradients into those banks, and completes reductions before ending one
span named `backward_and_gradient_reduction`.  There is no range for checkpoint
replay, attention backward, projection DGRAD, projection WGRAD, expert DGRAD,
or expert WGRAD.

On one GPU, `OverlappedGradientAccumulator` still allocates persistent FP
gradient storage for every parameter.  Its `accumulate()` traverses every
parameter bucket, adds every `parameter.grad` into a separate view, and then
sets every leaf gradient to `None`.  No rank reduction is happening in this
case.  This copy is not the multi-second root cause, but it is extra whole-model
traffic inside the misleading span.

### “Grouped” dense projections are groups of one

Each `ConfiguredProjection` invokes
`hsand_nvfp4_grouped_pretraining_backward` independently.  The returned grouped
WGRAD is immediately reduced to `select(0, 0)`, demonstrating that this call is
one dense projection masquerading as a grouped program.  QKV and output
projections are not grouped with one another, compatible projections in other
layers are not grouped, and encoder/decoder projections are not grouped.

The wrapper also performs an output-gradient dtype conversion and contiguity
materialization and clones its terminal offsets into every autograd context.
The narrow case additionally pads rows and output gradients, clears a physical
result, runs DGRAD, extracts logical DGRAD, runs WGRAD, and extracts logical
WGRAD.

### The native dense backward puts WGRAD on the critical path

The DCA `grouped_backward()` implementation does this, in this order, on the
same CUDA stream:

1. allocate and zero a new full input-gradient tensor;
2. allocate a new full weight-gradient tensor;
3. launch the DGRAD GEMM;
4. launch the WGRAD GEMM;
5. return both tensors to autograd.

Although DGRAD is produced first, autograd cannot enqueue the preceding layer's
backward until this custom operation returns, and same-stream ordering places
the current WGRAD before that preceding DGRAD.  This repeats for every QKV and
output projection in all eight encoder and eight decoder blocks, as well as
other configured projections.

“Native backward” here means that two kernels have C++ dispatch.  It does not
mean that the backward is organized like a training backend.

### The expert backward repeats the same scheduling error

The configured QuACK expert backward executes, serially inside one autograd
function:

1. gated-activation/down-projection DGRAD;
2. input-row DGRAD;
3. gate/up WGRAD;
4. down WGRAD.

The function returns the row DGRAD only after both expert weight gradients have
been launched behind it.  Consequently every transformer's routed FFN also
puts both parameter-gradient GEMMs on the layer-to-layer DGRAD critical path.
The row DGRAD additionally requests `torch.zeros_like(rows)` rather than a
caller-owned reusable result carrier.

### Whole-layer checkpointing papers over activation ownership

`PackedCausalTransformer.forward()` wraps each entire layer in generic
`torch.utils.checkpoint`.  That replays normalization, QKV, attention,
projection, routing, expert forward, and residual work.  It is not a native
backward and it does not define which few values each native kernel actually
needs.  It exists because the non-checkpointed graph retains more than 31 GB at
batch 128.

This is the wrong endpoint even when recomputation is useful.  A training
backend may selectively reproduce a cheap pointwise intermediate.  It should
not use a generic Python-level layer wrapper as the memory model for every
projection, attention unit, and expert program.

## Why this required the same review repeatedly

Work repeatedly optimized a local forward or gave an existing chain a native
function name without profiling every backward kernel.  Several
properties then sounded reassuring while proving the wrong thing:

- a fast projection forward did not imply a corresponding training program;
- a C++ custom op did not imply fused or correctly scheduled backward work;
- “grouped” referred to an operand dimension, not grouping across calls;
- a numerically valid WGRAD did not imply that WGRAD was scheduled correctly;
- a small parameter vector did not make thousands of contended atomic updates
  inexpensive;
- checkpointing made a batch fit, so its entire slow span was mislabeled as
  recomputation;
- optimizer, repacking, data, and forward improvements could not remove work
  serialized inside autograd.

The review target has therefore kept reappearing: the implementation was
changed around the backward instead of changing the backward's dependency
structure.

## Correct backward organization

The replacement is one explicit training schedule, not more wrapper code:

1. Each native forward publishes only the minimal tape required by its native
   backward, using caller-owned capacity storage.
2. Each backward publishes DGRAD as soon as it is ready so the preceding layer
   can start immediately.
3. Compatible WGRADs are grouped and launched independently of the DGRAD
   stream.  Their completion event is consumed by gradient reduction or the
   optimizer, which is the first real dependency on parameter gradients.
4. Dense QKV/output projections and expert gate-up/down projections use this
   same scheduling rule.  A nominal grouped operation must actually amortize
   multiple compatible matrices or be an ordinary single projection.
5. DGRAD, WGRAD, quantization scratch, and narrow-layout scratch come from
   reusable arenas.  No projection backward allocates or clears a fresh
   capacity-sized carrier merely to return it.
6. Gradient dtype conversion, padding/extraction, activation derivative, and
   accumulation are kernel epilogues/prologues where required, not a chain of
   separately materialized tensors.
7. Telemetry reports replay, attention backward, projection DGRAD/WGRAD,
   expert DGRAD/WGRAD, accumulation, and communication independently.  The
   name “recompute” is reserved for measured replay work.
8. Once native tape ownership is bounded, batch 128 must execute without the
   blanket layer-checkpoint wrapper.  Any retained selective recomputation has
   to beat retained storage in the end-to-end training trace.

The acceptance evidence is an applied optimizer update through the ordinary
public trainer, at one literal configured NFE, whose backward scales with the
actual gradient arithmetic rather than measuring tens of forward-equivalents.
Forward speed alone is not a certificate for this change; the certificate is
the warmed forward/backward/step pace.

## Compact HumanSand tape receipt

The grouped-expert forward now retains the exact FP4 activation operand needed
to replay gate/up into one shared disposable backward workspace. It no longer
retains one E4M3 gate/up carrier per layer or expands that saved carrier to BF16
before the activation derivative. At hidden width 512 and doubled FFN width
1408, the persistent gate tape falls from 1,408 bytes to approximately 288
bytes per routed row per layer, a 79.5% reduction for that tape.

A matched batch-128 allocator run measured the old model-call allocation delta
at 6.894 GB and the compact-tape delta at 6.078 GB, removing 816 MB at the
experienced high-water shape. Matched warmed throughput changed from 632.3 to
644.9 images/s and backward from 60.5 to 58.2 ms/update. At optimizer step 100,
reconstruction loss was 0.3570 versus 0.3456 and the complete optimization
objective was 2.7358 versus 2.7360, providing a functional-numerics check in
addition to the memory receipt.

The counted MoE combine now shares the expert program's exact down-projection
replay. Forward retains the compact FP4 down-input tape instead of a BF16
expert-output carrier. Backward reconstructs the same BF16 down output into the
single model-owned disposable workspace, applies the ordinary public counted
combine derivative, and continues through the ordinary expert derivative. It
does not quantize the router-weight gradient or retain one replay result per
layer.

At the measured routed carrier of 50,118 rows, removing the BF16 combine save
removes 51,320,832 bytes per layer and adds a 19,894,368-byte exact FP4 replay
tape, saving 31,426,464 bytes per layer or 502,823,424 bytes across sixteen
equal-capacity layers. The matched end-to-end receipt measured the model-call
allocation delta at 5.621 GB, down from 6.078 GB, while warmed throughput
remained in the same band at 633.4 images/s. Median per-update forward and
backward times were approximately 101.0 and 60.3 ms.

The remaining no-replay saved-carrier inventory is no longer an unidentified
HumanSand BF16 tape. At the same carrier geometry, each transformer layer
retains approximately 158.0 MB in framework Flex/RoPE attention operands, 77.4
MB in three counted normalized states and their statistics, 68.8 MB in the
four compact expert tapes, 14.4 MB in QKV/output projection tapes, and 0.8 MB
in router logits. Across sixteen layers these named carriers account for about
5.11 GB, with the two final counted norms adding about 51.7 MB.

The exact public remedy is already the ordinary whole-block forward under
non-reentrant checkpoint replay. It retains one 25,660,416-byte counted block
boundary per layer instead of every internal carrier, and recreates those
internal values by calling the same block during backward. HumanSand forward
rounding is deterministic RNE; its stochastic gradient quantization is invoked
only once during backward, so replay does not alter forward numerics. The
workspace accessor was repaired to return a stable zero-copy view of the
requested byte extent rather than the complete grow-only arena, which removed
the tensor-metadata mismatch that had prevented replay.

In the matched batch-128 allocator receipt, no-replay forward-live allocation
was 4.659 GiB and replay forward-live allocation was 0.676 GiB. Relative to the
original pre-repair 6.894 GiB HumanSand retention, replay is a 10.2x reduction.
Warmed throughput was 635.6 images/s without replay and 571.6 images/s with
replay; forward stayed at about 101 ms/update while backward moved from 59.6
to 82.1 ms/update. The complete replay transaction peaked 1.998 GiB above its
resident baseline because gradients, loss workspaces, and optimizer execution
occur after the forward activation receipt.

## Exact source locations reviewed

- Layer checkpoint selection and replay:
  `src/dnn/modules/spectral_image_tokenizer_transformer.py:243-300`
- Deleted sparse trainer's undifferentiated backward transaction
- Dense projection autograd wrapper:
  `de_fault_transformer/factorized_projection.py:445-510`
- DCA dense DGRAD/WGRAD serialization:
  `dc_attention/cuda/moe_hsand_nvfp4_torch_dispatch_sm120.cpp:452-585`
- QuACK expert backward serialization:
  `de_fault_transformer/sm120_quack_grouped_experts.py:315-410`
- Single-rank accumulation copy:
  `de_fault_transformer/train/overlapped_gradient_reduction.py:191-219`
- Corrected counted parameter reductions:
  `de_fault_transformer/counted_terminal.py:732-842,1285-1423`
