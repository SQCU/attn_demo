# neuron death under adam / muon / aurora, measured

three 400-step T5 runs on one H200, 2026-07-25, identical apart from the optimizer.
configs are `adam.json` / `muon.json` / `aurora.json` beside this file; stdout is the
matching `.out`; `analyze*.py` are the scripts that produced the tables.

this file exists because the run artifacts lived only on `nkcut2`, which is a disposable
test node -- code belongs in repos, data on the share, and a number that exists only in a
subagent's report is a number that is about to stop existing.

## the claim being tested

aurora (arXiv:2606.27715, tilde research) says muon permanently kills a fraction of MLP
neurons. muon replaces the momentum buffer `M` with `polar(M) = U V^T`. for a TALL matrix
(`[m,n]`, m>n -- an MLP up/gate projection) the polar factor is orthonormal in its COLUMNS
and says nothing about its ROWS; row norms are square roots of `M`'s leverage scores and
can be arbitrarily non-uniform. row *i* is neuron *i*: small row -> small update -> small
gradient row -> permanently dead neuron. aurora adds the row-oblique constraint
`||U_i||^2 = n/m` and solves the intersection with stiefel by alternating a diagonal
preconditioner with re-polarization, ENDING on a polar call so the update stays on stiefel
exactly as muon's is.

## per-row drift `||W_400 - W_0||`, max/min across 4096 rows (tall MLP matrices)

| layer | adam | muon | aurora |
|---|---|---|---|
| encoder.1 | 51.4 | 22.3 | **1.5** |
| encoder.3 | 178.3 | 27.7 | **1.8** |
| decoder.3 | 8.1 | 39.7 | **1.6** |

starved population (rows drifting < 20% of the layer median):

| | adam | muon | aurora |
|---|---|---|---|
| worst layer | 3.3% | 0.07% | **0.0000** |

val loss @400: adam 0.8120, muon 0.6771, **aurora 0.6509**.

**the three arms are NOT lr-controlled.** `aurora_lr` is the reference's 0.05; a
muon-family update has unit RMS by construction and is not on the same scale as the adam
matrix group's 0.02. do not read the val-loss ordering as a tuned result. the ROW-SPREAD
contrast is the measurement; the loss column is context.

note adam is WORSE than muon on row spread (51-178 vs 22-40) and has ~47x more starved
rows. the paper frames this as muon-vs-aurora; the baseline this repo actually shipped is
the worst of the three.

## the instrument finding, which matters more than the above

**`mtp_instrumentation` cannot see this, in principle.** it aggregates ELEMENTWISE --
per-group L2s and log2 histograms -- and every one of those statistics is invariant to
permuting elements. a dead-ROW population is structure in the row index, so it is invisible
by construction, not by tuning.

measured, muon vs aurora on the same eager path:

- ground-truth row spread differs **15-25x**
- the only telemetry column that moves at all, `exp_avg_abs_p99/p50`, differs **2.0-2.5x**,
  and only after ~step 125

so the phenomenon shows up as a faint, confounded elementwise widening rather than a
measurement. `tests/test_aurora.py::test_the_group_instrumenter_cannot_see_row_death_and_that_is_worth_knowing`
pins the gap rather than papering over it.

**the fix, not built:** a per-tensor `norm(dim=-1)` row reduction. cheap, and it fuses into
the pass `ACC_COLUMNS` already makes. this is the same gap as the outstanding request for a
"literal low-rank, visually compressed representation of each parameter group" -- row
structure is exactly what elementwise statistics destroy, and one row reduction serves both.
