# Sparse multi-LOD batch-512 local DiLoCo receipt

Commit `af8670bd8` was run on both ws-2 accelerators with two independent
loopback-connected DiLoCo islands.  Each accelerator consumed 512 documents per
optimizer update as four 128-document sparse model calls.  The curriculum began
at six completed coefficient scales, which directly exercises the depth that
OOMed before outer-state offload.

Source telemetry remains on ws-2 in:

- `runs/sit_continuous_sparse_multilod_frontier_diloco_scale6_batch512_local2_gpu0/training.jsonl`
- `runs/sit_continuous_sparse_multilod_frontier_diloco_scale6_batch512_local2_gpu1/training.jsonl`

| measure at step 4 | GPU 0 | GPU 1 | aggregate |
|---|---:|---:|---:|
| documents / model call | 128 | 128 | — |
| model calls / optimizer update | 4 | 4 | 8 |
| documents / optimizer update | 512 | 512 | 1,024 |
| images / second | 31.565 | 29.277 | 60.842 |
| sparse content rows / update | 550,724 | 539,289 | 1,090,013 |
| sparse content rows / second | 33,953 | 30,837 | 64,790 |
| total loss | 1.48823 | 1.48381 | — |
| coefficient loss | 1.02260 | 1.02283 | — |
| frontier accuracy | 0.67760 | 0.68150 | — |
| counterfactual route accuracy | 0.67751 | 0.68146 | — |
| decoded / ground-truth sparse rows | 1.0 | 1.0 | — |
| decoded / ground-truth scale JS | 0.0 | 0.0 | — |
| peak active device bytes | 29,539,728,384 | 29,414,796,288 | — |
| allocator retries / OOMs | 0 / 0 | 0 / 0 | 0 / 0 |
| outer exchange seconds | 0.453 | 3.939 | — |

The step-2 interval is a cold-start measurement: resident staging waited 14.29
and 13.86 seconds.  By step 4 those waits were 2.37 and 2.17 milliseconds.
Step-4 throughput includes the first synchronous outer update, which aggregates
2,048 local and 2,048 peer documents.

This short stress run validates capacity and execution flow, not converged
learned sparsity.  The initial low-perplexity mixing policy selected the exact
tree for these early samples, hence the exact decoded/ground-truth row ratio and
zero scale-distribution JS divergence.
