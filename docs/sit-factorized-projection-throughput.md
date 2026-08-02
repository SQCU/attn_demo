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
