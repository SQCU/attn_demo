# Why joint autoencoding trains 1 step per 10-minute window

Three consecutive windows (codex's 2026-08-28 series: 0 steps at 320/640
by OOM; r2: 1 step in 1238 s; r3 with r2's warm cache: 1 step in 684 s)
establish the shape of the problem. py-spy stacks during r3, sampled 10 s
apart:

1. `triton .. make_llir / make_ptx` under `counted_layer_norm` /
   `counted_add_layer_norm` forward — the de_fault_transformer counted
   kernels are SHAPE-SPECIALIZED, and the ragged causal spans present
   fresh row-count shapes indefinitely, so compilation never converges to
   the cache (~22k cache entries after r2, still compiling in r3).
2. `_search_present_local_causal_reachability`
   (src/data/task_basis_document_execution.py:148/169) — a Python-level
   per-document reachability search inside `packed_causal_recompute_span`,
   CPU-bound between compiles.

The autoembedding trainer avoids both (header modules only, no backbone),
which is why r6/r9 stepped normally (~20 s/step).

Directions, not yet implemented (needs a decision on the span contract):
pad causal spans to a small declared set of capacity buckets so the
kernel shape space is finite (the `physical_row_capacity` operand already
exists for the encoder packet; the recompute/eval span path bypasses it),
and lower the reachability search out of per-document Python.

The r3 retained evaluation (running) still produces the first
evaluation_series under the pyramid contract — reconstruction MSE and
histogram-KL relations — from the 1-step checkpoint set.
