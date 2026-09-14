# Training attention regression investigation

The user requested source/history review and removal of dense materialization, masking, attention, and repeated-streaming regressions. The pre-change production profile is retained under `figures/training_evidence/training_profile_20260914` (runtime revision c54d9c2b; initial corrected checkpoint). Sixteen fixed evaluation documents are a profiling workload, not a change to the 320/640 training batch.

Warm preparation took 0.288329 seconds and joint forward/backward 4.336633 seconds. The profile contains 838 epsilon estimator attention calls, 966 total attention calls, and 1,932 RoPE applications. The estimator loops in 128-query chunks and passes the full K/V carrier to each chunk. Each attention invocation repeats the full K rotation and its backward work.

History: 4d5543a8 removed a dense token-by-key-block incidence construction but retained this query loop. Its contiguous interval band is the useful recovered construction. The new lowering batches all candidate blocks and obtains the backward transpose from monotone interval endpoints with searchsorted. It retains the exact element predicate: same document, physical key interval ending at the accepted parent, and induced key position no later than the parent. No query-by-key incidence table is constructed. BlockMask requires rectangular sparse neighbour lists; their two maximum degrees cross to the host once per candidate cover to allocate only these lists. This is an explicit remaining compact synchronization, not a claim of a completely synchronization-free call.

Historical 9402b989's 1695.52 documents/s record uses identity_v0 with zero encoder and decoder layers. The historical full SiT configuration at b524ee5c has the same 8+8 layers, width 512 and 4096-token attention window as the contemporary model. The H200 runtime is shared with an unrelated VLLM process; GPU process telemetry is retained with the wallclock comparison.

Numerical and timing measurements of the replacement are pending. No speedup is inferred from call-count reduction alone.
