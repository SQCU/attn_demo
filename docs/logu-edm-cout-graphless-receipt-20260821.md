# Endorsed-task EDM run receipt, 2026-08-21

The first valid training run on the restored endorsed task: log-uniform
64-1024 model-side budget law, unbudgeted dragon+text documents, full
three-weight rejection family as sampled ranges, EDM c_out
denormalization, BF16-free HumanSand recipe on ws-2's idle RTX 5090,
graphless execution (per the memory forensics), 600 seconds.
Config: `configs/sit_sparse_multilod_logu_edm_cout_10min.json` at
`d6eacb2e`.  Telemetry mirrored to
`figures/training_evidence/logu_edm_ws2/`.

## Training (600 s)

| quantity | value |
| --- | ---: |
| rows per image (honest documents) | 123.9 |
| images/second | 715.3 |
| applied optimizer updates | 2,709 |
| skipped updates | 27, all within ticks 0-3 (warmup growth transients; zero for the remaining 167 ticks) |
| reconstruction objective | 0.0347 |
| epsilon/ZTC field objective | 2.186 |
| A target NLL | 0.667 |
| B target NLL | 1.489 |

Versus the stub-era arms at iso-wallclock: reconstruction objective
halved (0.063 to 0.035), field objective down 3x (6.67 to 2.19), B NLL
down from 3.4-3.7 to 1.49.  Feeding the estimator honest documents was
worth more than every hyperparameter in the stub era combined.

## Strict evaluation (deepest complete scales)

| profile/route | mse | spatial corr | histogram W1 | color-support KL |
| --- | ---: | ---: | ---: | ---: |
| dragon GT-route | 0.0043 | **0.9860** | 0.0415 | 5.39 |
| text GT-route | 0.0120 | **0.9246** | 0.0511 | 4.52 |
| text public | 0.5765 | 0.0277 | 0.5146 | 27.24 |
| dragon public | crashed (below) | | | |

A ten-minute model on the honest task now EXCEEDS the endorsed dense
spatial correlation on dragon (0.986 vs 0.948) and restores text
autoencoding (0.925 vs endorsed 0.979) in the GT-route regime.  The
glyph-bearing value pathway is back.  Public-route transport remains
collapsed, cleanly attributable per the archaeology to the young RVQ
route program; that is now the sole quality frontier.

## Open items

- dragon/public evaluation still dies with the stochastic
  publication-replay illegal access on some draws (text/public
  completed); the budget-denial fix removed the deterministic case, a
  residual draw-dependent case remains in the public decode path.
- OCR passthrough is configured in the eval (tesseract, recovery
  thresholds) but result keys are absent on ws-2; verify tesseract is
  installed on the fresh node and re-extract.
- The 27 warmup skips keep this shy of a pristine accounting receipt;
  a rerun after the graph-generation defect is repaired should show
  zero.
