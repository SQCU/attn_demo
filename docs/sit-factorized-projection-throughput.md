# SIT factorized projection throughput

## Algebra and traffic

For scale-local coefficient maps `W_s : D_s -> H`, the configured projection
bank uses `W_s x = A_g(B_s x)`. `B_s : D_s -> R` is the scale-specific strip;
`A_g : R -> H` is shared by either the approximation group or the detail group.
The decoder uses the dual order. Detail rows are concatenated before the shared
projection so each shared matrix is read once per model call.

The measured configuration has `H=1024`, `R=512`, and coefficient patch widths
`(768, 2304, 4608, 9216, 9216, 4608)`. Its encoder and decoder coefficient
projections therefore change from 62,914,560 independent weights to 33,554,432
factorized weights, a 46.67% reduction at that boundary. In BF16 this changes
the projection-weight payload from 125.83 MB to 67.11 MB before cache effects.

The rank-384 ablation makes every scale-specific strip at most half as wide as
both of its adjoining spaces: `384/768 = 50%` at the smallest coefficient
patch and `384/1024 = 37.5%` at the residual stream. It contains 25,165,824
projection weights (50.33 MB in BF16), which is 60% below the unfactorized
boundary and 25% below rank 512.

The upstream DFT implementation distinguishes four claims:

- `quack_bf16` is the dense 16-bit reference and uses a heuristic kernel rather
  than runtime exhaustive tuning for every small ragged projection shape.
- scalar 2:4 is a dense regularization ablation. It does not claim that zero
  weights were skipped by the executed GEMM.
- deterministic Four-Over-Six invokes the selfopt SM120 NVFP4 operator for both
  activation and weight operands.
- cached deterministic Four-Over-Six retains one packed weight shadow through
  every microbatch in an optimizer interval. The FP32 optimizer master remains
  authoritative; refreshing after the optimizer update replaces repeated
  high-bit weight quantization with one refresh per update.
- pair-granular 4:8 invokes the actual cuSPARSELt NVFP4 operator. It retains two
  adjacent FP4 pairs out of each four pairs and is not mislabeled scalar 2:4.

The selfopt low-bit plans use a fixed internal row capacity and return the live
ragged prefix. The external coefficient document remains ragged; there is no
shape bucket or same-shape document batch.

## Measured reference

The old reference used the materialized coefficient-document loss. The new
cell combines the exact packed-patch loss, `704` Morton positions, the shared
rank-512 projections, and two local SM120 ranks. The new measurement was made
while another IJI workload began sharing the GPUs, so it is a contention-lower-
bound rather than an uncontended ceiling.

| wallclock statistic | old reference | shared-basis fast-loss |
|---|---:|---:|
| median images/s | about 5.3 | about 22.2 |
| images seen near 5.7 min | 1,888 | 7,664 |
| median objective near 5.7 min | 0.4332 | 0.2795 |
| approximation relative error | 0.0914 | 0.0164 |
| detail-1 relative error | 1.0768 | 0.9993 |
| detail-2 relative error | 1.0601 | 0.9987 |
| detail-3 relative error | 1.0723 | 1.0008 |

Thus the current cell processes 4.06x as many images by the matched wallclock,
has a 35.5% lower median objective, and is strictly lower in every displayed
scale-relative error. It is not yet a strong fine-detail codec: the finest
band remains essentially at the null predictor. The result is a throughput and
optimization non-regression, not a claim that the fine-detail goal is solved.

The old `210`-update one-cycle horizon became inappropriate after the speedup:
the new run reached it after roughly 2.7 minutes and then trained at the floor.
The next reference uses an `800`-update horizon over the same ten-minute
wallclock.

The corresponding comparison is rendered in
`figures/training_evidence/sit_projection_factorization_comparison/`.

## Sparse/low-bit admission

The sparse and low-bit configurations are written but are not admitted by the
BF16 result. Each must report end-to-end training throughput and reconstruction
metrics. This matters especially for these tall/skinny ragged projections:
kernel underfill and fixed-capacity zero rows can outweigh lower weight traffic.
The Quadbit SM120 results likewise show that sparse FP4 speedup is shape-
dependent rather than automatically 2x, so the executed operator comparison is
the decision boundary: <https://github.com/vitali87/quadbit>.

## Mixed-field SM120 result and implementation inversion

The matched four-device dragon/text experiment rejects the current sparse
wrapper, not structured sparsity itself. The rank-512 BF16 run processed
95,248 documents in 600 seconds (158.70 documents/s), while paired-4:8 NVFP4
processed 87,104 (145.08 documents/s). The BF16 run also recovered much more
held-out spatial covariance by 540 seconds. Both variants failed to recover
glyph topology, so neither result licenses a text-detail claim.

Static dataflow inspection explains why the supposedly cheaper projection is
slower. For one four-document mixed call, the genuinely live rows by scale are
`(6, 6, 10, 18, 70, 556)`. The selfopt preflight capacities are
`4 * (8, 8, 16, 32, 128, 512)`, or `(32, 32, 64, 128, 512, 2048)`.
The BF16 operators receive the 666 live rows. Every selfopt linear first
allocates and zero-pads them to 2,816 rows. This is 4.23x more rows, and 4.58x
more strip-GEMM row work after weighting each scale by its coefficient-patch
width. A ragged external interface does not save work when its first native
operator densifies to a worst-case capacity.

The current low-bit boundary then adds all of the following work around the
sparse MMA:

- allocate a new padded activation for every scale and call;
- cast both BF16 operands to FP32 and make them contiguous;
- transpose and materialize the complete weight;
- scan both operands for finite values on every invocation;
- transpose and scan the complete weight again to prove paired-4:8 support;
- repack the activation and unchanged weight for every accumulated
  microbatch;
- dequantize both complete operands after FPROP even though the registered
  pretraining backward saves the original tensors and does not consume those
  dequantizations;
- run dense NVFP4 DGRAD and WGRAD, so structured sparsity accelerates only the
  forward third of the linear training algebra;
- project every strip back to paired-4:8 with a full-weight `topk` after each
  optimizer update; and
- launch separate small operations for six encoder strips, grouped bases,
  grouped decoder bases, and six decoder strips, with Python concatenation,
  splitting, indexing, and scatter traffic between them.

The configured basis is also `selfopt_nvfp4_four_over_six`, not the cached
weight variant. Thus even the shared dense basis is repacked on every forward.
The benchmark's nominal trainable storage remains 67.11 MB for both variants;
the sparse path has not made optimizer or parameter streaming sparse.

### Required replacement dataflow

The correction is a persistent, ragged grouped projection program:

1. Pass live row counts as device descriptors to a grouped sparse GEMM. A
   compile-time capacity may reserve storage, but no zero row may enter MMA.
2. Keep one packed paired-4:8 weight shadow per optimizer generation. Refresh
   it once after the FP32 master update, not once per microbatch.
3. Fuse BF16/FP16-to-NVFP4 activation packing with the grouped launch; never
   create an FP32 activation matrix merely to quantize it immediately.
4. Move finite and legal-support diagnostics to the optimizer refresh/eval
   boundary. They are measurements, not hot-path tensor algebra.
5. Add an output-only pretraining FPROP operator. Do not materialize
   dequantized operands that its autograd formula does not read.
6. Use the paired sparse weight for DGRAD as well as FPROP. WGRAD can remain a
   high-precision or low-bit dense reduction until a support-learning gradient
   estimator earns a sparser equivalent.
7. Group the six heterogeneous strip GEMMs into one descriptor-driven launch
   and retain concatenated detail rows through the shared basis. Avoid
   cat/split/index-select round trips between every algebraic factor.
8. Benchmark the sparse MMA separately from packing, refresh, and routing, then
   require end-to-end projection and full-training speedups. The admission gate
   is wall-clock reconstruction improvement, not a sparse kernel name.

With the present 4.58x padded strip work, a 50% sparse multiply cannot win.
Removing padding and repeated weight work comes before changing sparsity ratios
or adding more regularization.
