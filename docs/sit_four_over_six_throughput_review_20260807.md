# SIT Four-Over-Six throughput review (2026-08-07)

## Matched workload

- Device: one NVIDIA GeForce RTX 5090.
- Encoder: 8 layers, hidden width 1024, 8 experts, top-2 routing, expert width 704.
- Prepared encoder sequence: 8,043 rows; 16,086 routed expert rows per layer.
- Both arms retain the same scalar 2-of-4 coefficient embedding and unembedding banks.
- The only arm difference is BF16 versus Four-Over-Six NVFP4 backbone projections and expert FFNs.

The configurations are
`configs/sit_sparse_multilod_fp4_throughput_profile.json` and
`configs/sit_sparse_multilod_bf16_throughput_profile.json`.

## Whole-encoder forward

| execution | BF16 | Four-Over-Six | FP4 slowdown |
|---|---:|---:|---:|
| warmed eager | 9.123 ms | 197.952 ms | 21.70x |
| CUDA graph replay | 8.915 ms | 199.236 ms | 22.35x |

CUDA graph replay does not recover the FP4 regression. This is kernel time,
not a Python-launch bubble.

## CUDA attribution

| operation over eight layers | BF16 | Four-Over-Six | comparison |
|---|---:|---:|---:|
| routed expert gate/up + down | 2.759 ms | 177.856 ms | FP4 is 64.46x slower |
| QKV + attention-output GEMMs only | 2.585 ms | 0.796 ms | FP4 GEMMs are 3.25x faster |
| FP4 activation quantization + postscale/crop | n/a | 9.727 ms | exceeds the FP4 GEMMs by 12.2x |

The projection tensor-core kernel itself is healthy: it sustains approximately
678 dense-equivalent TFLOP/s for this shape. Its surrounding projection path
falls to approximately 51 dense-equivalent TFLOP/s, versus 209 for BF16,
because packing and output processing dominate.

The expert path sustains only approximately 3.13 dense-equivalent TFLOP/s,
versus approximately 202 for the BF16 QuACK path on the same routed rows.

## Uninstrumented training throughput

Medians use matched steps 5 through 8 after compilation, with five model
microbatches and approximately 8k encoder frontier rows per optimizer update.

| measurement | BF16 | Four-Over-Six | FP4 regression |
|---|---:|---:|---:|
| images/s | 105.99 | 14.30 | 7.41x slower |
| encoder/update | 108.72 ms | 892.40 ms | 8.21x slower |
| decoder/update | 60.15 ms | 999.20 ms | 16.61x slower |
| backward/update | 255.72 ms | 2,132.69 ms | 8.34x slower |

## Root causes

1. The Hsand Four-Over-Six expert ABI launches
   `moe_w4_grouped_gemm_kernel_sm100<true>`. That kernel decodes every weight
   nibble and accumulates with scalar `fmaf`; it does not issue FP4 tensor-core
   MMA. The nominal SM120 artifact is built from this SM100 compatibility
   source.
2. Gate/up and down therefore spend 111.355 ms and 66.501 ms respectively,
   while the corresponding fused BF16 QuACK kernels spend 1.803 ms and
   0.956 ms.
3. Projection activation packing enters through an opaque pybind function.
   Dynamo graph-breaks there, recompiles the cached projection forward for
   weight-shape variants, and eventually reaches its recompile limit.
4. Projection packing canonicalizes the BF16 activation through FP32 and the
   path separately pads, validates, dequantizes a saved activation, crops, and
   postscales. These operations cost much more than the working FP4 GEMM.

## Required performance work

1. Replace the scalar Hsand expert body with an SM120 tensor-core grouped GEMM
   consuming the canonical 4/6 payload. Fuse the gate/up activation epilogue.
2. Make activation packing a registered Torch custom operation accepting BF16
   directly, then fuse or remove the padding, validation, crop, and postscale
   passes that are redundant in admitted static plans.
3. Profile and repair the differentiable projection/expert backward after the
   forward kernels are corrected; the current training backward is also more
   than eight times slower than BF16.

The present Four-Over-Six backend is a numerical integration proof, not a
throughput-capable training backend. It should not be used for a performance
comparison until items 1 and 2 are complete.
