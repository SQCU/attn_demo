# Bricks-per-scale counter-example campaign (2026-08-21)

## Scoping verdict on the full B-law
Full per-scale bricks (B per scale) is a geometry-ABI change: the
[D,5] geometry record carries ONE cells_per_brick per document, read by
repo triton kernels (route selection, supervision primitives, target
join, field losses) and by 33 src/data files; brick tensors and
workspaces are rectangular in one brick width. Vendored cute kernels
are NOT blockers (they consume repo-computed capacities). NO-GO for a
single session; the cut list is above. Discovered en route: the dragon
pool artifact stores analytic mesh tables, not bricks — serialization
is applied at RUNTIME, so brick-size changes need NO archive rebuild.

## What was run instead: uniform cells_per_brick counter-example
cpb64 variant (config-only) trained 360 s / 966 steps clean; compared
against the sweep-winning cpb16 base via pinned-budget evals
(evaluation-owned rate operand; one process per point).

Quality vs pinned k (b_only, live profile, 8 draws, mean±std, deepest
complete scale):

| k | cpb16 corr | cpb16 rows | cpb64 corr | cpb64 rows |
|---|---|---|---|---|
| 16 | 0.4573±0.0001 | 16.0±0.0 | 0.4123±0.0055 | 9.9±0.4 |
| 32 | 0.4475±0.0014 | 24.0±0.0 | 0.4115±0.0087 | 16.3±1.3 |
| 64 | 0.4286±0.0030 | 40.0±0.0 | 0.4144±0.0086 | 28.3±4.9 |
| 96 | 0.4210±0.0019 | 55.0±1.1 | 0.4141±0.0090 | 29.3±6.3 |
| 128 | 0.4215±0.0040 | 67.0±2.8 | 0.4141±0.0090 | 29.3±6.3 |

Findings (figures viewed):
1. cpb16 quality DECREASES monotonically with rate: 0.457 at k=16 down
   to 0.421 at the supply plateau. Marginal rows beyond ~16 per
   document actively damage reconstruction. The sweep's ≈0.425
   "success-mode ceiling" is the added-row damage plateau; the field's
   first rows are well-chosen and its fine-scale/late-rank decisions
   are miscalibrated — now quantified by a rate-quality curve.
2. Uniform coarser bricks lose everywhere measured: cpb64 is flat at
   0.411–0.414, never above cpb16 at matched k OR matched cell rate,
   saturates at ~29 rows, and its field program is degenerate — the
   threshold-family render is saturated white at every epsilon in
   0.03–3.0 RMS (viewed; cpb16's render shows the correct monotone
   darkening with a persisting structure blob). Caveat: tau* is the
   max of cell norms over cells_per_child, which grows with brick
   size — ladder calibration shifts with any brick-size change.
   The per-scale B-law claim remains UNTESTED; this row only rules out
   uniform coarsening at this training scale.

## Draw-defect localization (instrument-only, as directed)
The ~0-corr mode is NOT draw-keyed and NOT rate-keyed:
- b_only standalone (fresh process, live profile, draws 0..7, same
  checkpoint): 8/8 clean, corr 0.414–0.431.
- public standalone: draw 0 clean (0.4309), draws 1–7 EXACTLY 0.0000
  at healthy row ratios (0.66–0.84).
Same checkpoint, same rng discipline. The failure is in-process state
corruption across evaluator invocations, triggered by repeated
public-mode decodes under the shared runtime; b_only-only sequences
are immune. This explains the sweep's scattered "bimodal" draws (mode
order GT->a->b->public shares one runtime) and refutes the earlier
rate-distortion reading. Prime suspect: decode-workspace reuse and the
captured publication CUDA graph (prepare_decode_workspace /
capture_counted_epsilon_ztc_program) replaying stale state on
second-and-later invocations. Not fixed, per directive.

## Also observed
- Config-vs-build divergence: the cpb64 checkpoint self-reports
  rvq_stage_count 12 while its tensors are 8-stage — the builder
  derives a smaller stage count under cpb64 geometry. Worth an audit.
- The standalone eval default profile evaluates held-out samples
  (corr ~0.06–0.13 for this overfit model); the live profile is the
  probe's regime. Caught by rate mismatch before any conclusion.

## Evidence
figures/evidence_mirror/bricks_counterexample/{quality_vs_k.png,
threshold_family_cpb16_doc0.png, threshold_family_cpb64_doc0.png};
ws-2: figures/qvk/, figures/training_evidence/
sit_sparse_multilod_rvq_overfit_{2min,cpb64}/final_qvk_* and
final_rowdumplive_* and final_pubcheck_* per-draw eval.json files
(routing.decoded_row_addresses_by_document present in rowdump runs).
