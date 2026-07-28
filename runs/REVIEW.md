# Results review: the _ii/_iii codec, runs dv8 .. dv13 + grid12

Criteria under review (2026-07-28): strictly more recovery, strictly faster loss
descent, strictly faster eval improvement per wallclock -- more wallclock must buy
more marginal reconstruction of image features, in any sense.

## Run ledger

| run  | config                                             | steps (8 min) | ms/step | train endpoint            | eval (256 fresh views)                                  |
|------|----------------------------------------------------|---------------|---------|---------------------------|---------------------------------------------------------|
| dv8  | adamw, budget+stage dropout, cross-read decoder    | 925 (5 min)   | 327     | cb blow-up episodes       | eval5: black constants, 5.0 dB, 1 type/stage, probe 0   |
| dv9  | + RMS anchor, qk-norm                              | 1276          | 383     | zero-floor 0.296, collapse| eval6: 5.0 dB, 1 type/stage, probe 0                    |
| dv11 | dec_iii unembed, minimum transport (dropouts gone) | 301           | 1604    | mean floor 0.062          | eval7: flat 0.0622, 11.83 dB, ~0 bits                   |
| dv12 | + commitment beta=0.25                             | 525           | 898     | mean floor                | eval8: flat 0.0620, 11.83 dB, 1 type/stage              |
| grid | 12 cells x 4 min x 1 GPU (optim x warmup x lr)     | ~1500/cell    | ~160    | see below                 | probe on 32 fresh views                                 |
| dv13 | aurora 0.02 w100, de-taxed harness, 4-GPU DiLoCo   | 2900          | 160     | 0.051 < floor, 13-16 types| eval9: 0.0518 < 0.0622, 12.58 dB, 0.7 bits, c11 +0.14   |

Floors, measured: zero-predictor 0.297; mean-predictor (the true no-information
line) 0.0622-0.0632; raster discretisation 29.4 dB.

## Grid12 verdict (the optimizer was the wall)

Every AdamW cell (lr 3e-5..1e-3, warmup 0/100/300): quenched -- qspread
0.0005-0.015, 2-3 id patterns, pinned at the mean floor, t1 == t32. Every Aurora
lr-0.02 cell: transmitting -- qspread 0.35-0.39, 51-57 id patterns, fresh-view mse
0.028 (55% below floor). Aurora 0.05 w0: the only per-prefix refinement curve so
far (t1 0.0574 -> t32 0.0508). Warmup did not rescue AdamW and hurt Aurora at
lr 0.05. The collapse was an optimization artifact: the mean plateau is a strict
saddle, and cold AdamW's first ~50 uncoordinated steps strand the encoder on it.

## Criteria status

1. RECOVERY: eval9 is the first eval-measured transmission (below-floor prefix
   mse, nonzero quantized probe, 0.06-0.25 bits/stage). Strictly more than every
   predecessor; absolutely small (~0.7 bits/image against 1152 available).
2. LOSS DESCENT: aurora crosses the mean floor in <700 steps where adamw never
   does; harness de-tax moved wallclock 1.6 s -> 160 ms/step (10x). Both strict.
3. EVAL PER WALLCLOCK: open -- the matched-wallclock experiment (this file's
   sibling run set) measures it. Prime suspect: 4-min 1-GPU cell (0.028) beats
   8-min 4-GPU DiLoCo (0.052) while rank deltas are near-orthogonal (cos ~0.06):
   outer averaging may be destroying signal at this scale.

## Levers on the table

- DiLoCo topology (this experiment: S1/S2 singles vs D2 same-box vs D4 = dv13).
- Perf to 25x: standard-RoPE fused kernel declines bf16 Q/K (43k eager fallbacks
  per run, log spam); Aurora eager polar 27 ms (compile blocked by 62-shape
  retracing); backward untuned. Step floor from phase profile: 146 ms eager.
- Token differentiation: prefix curve flat in every run but aurora-0.05-w0 --
  tokens carry a shared summary, not a sequence. The specified learned
  routing/sparsity mechanisms (indexer, SWA alternation) are still absent from
  the trunks since the _ii rewrite dropped them.
- Codebook utilization ~1-3% of 512 entries per stage.
