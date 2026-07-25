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

**the fix, now built:** a per-tensor `norm(dim=-1)` row reduction (`instrument_rows`,
`mtp_instrumentation._row_reduce`), taken inside the fused optimizer's own kernel and also
on the eager path -- which is the one that matters here, since an Aurora or Muon ensemble
never builds a `FusedInstrumentedAdam` and so was never going to be measured by a
fused-only family. this is the same gap as the outstanding request for a "literal low-rank,
visually compressed representation of each parameter group" -- row structure is exactly what
elementwise statistics destroy, and one row reduction serves both.

## does the instrument reproduce the table above?

`verify_row_instrument.py` beside this file runs the instrument's row reduction over the
same two checkpoints per arm and prints it against the naive `(W_400 - W_0).norm(dim=-1)`.
run on the H200, 2026-07-25:

* **max/min row drift: exact agreement.** largest relative disagreement across all 42
  (layer x arm) cells is `2.25e-07`, i.e. fp32 rounding. every number in the table above --
  encoder.1 51.4 / 22.3 / **1.5**, encoder.3 178.3 / 27.7 / **1.8**, decoder.3 8.1 / 39.7 /
  **1.6** -- comes out of `row_acc[:, :, ROW_MAX] / row_acc[:, :, ROW_MIN]` unchanged.
* **starved fraction: within the bin resolution, and the ordering is intact.** the
  histogram-recovered "below 0.2x the layer median" reads 0.0340 where the exact value is
  0.0330 (adam, encoder.1), 0.0011 vs 0.0007 (muon, decoder.3) and 0.0000 vs 0.0000
  (aurora, everywhere). the histogram replaces a sort, so it is coarse by exactly one bin
  width (2**0.375 = 1.30x) and no more; the 47x adam-vs-muon contrast and the aurora zero
  survive it.
* `what_the_embedder_doin.weight` has exactly-zero rows in all three arms -- 84% of the
  vocabulary is never seen in 400 steps -- so its ratio is genuinely unbounded and the
  rollup reports the documented `ROW_SPREAD_UNBOUNDED` sentinel rather than a number.
* the *other* starved column, the exact count below `0.2 x the RMS row norm`, is a
  DIFFERENT statistic and the checkpoints show how different: 0.4919 vs 0.0017 on adam's
  encoder.3, because that population is so right-skewed that its rms sits far above its
  median. it is emitted because it needs no interpolation; it is not the median column and
  must not be read as one.

what this does NOT establish: that the row family is right about a LIVE run's optimizer
moments (the checkpoint test only exercises drift). that half is pinned on synthetic and
tiny-model runs in `tests/test_instrumentation.py` and, for the Muon-vs-Aurora contrast
through the eager instrument, in
`tests/test_aurora.py::test_an_aurora_run_takes_the_eager_path_and_the_row_family_works_there`
(update row spread on tall matrices: muon 16875x, aurora 1.05x, same gradients).
