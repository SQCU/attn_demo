# Haar, ordering, and gather work removed

The surviving implementation improves the same text workload from 851.20 to 957.36 documents/second over updates 6–24 (12.47%), and from 907.60 to 1,013.03 over updates 35–48 (11.62%). It completed 193 updates and 123,520 documents in 120.033 seconds. These are end-to-end training measurements, not ratios of kernel percentages.

## Changes that survived measurement

- Haar integration retains one piece schedule per coefficient rather than replicating it across every row/channel intersection. Sparse column-prefix searches reuse their previous lower bound; support endpoints use the already retained empty/full prefix directly.
- Counted Haar tiles now contain eight native rows and eight tasks instead of 32 native rows and four tasks. This reduces masked work and register demand for fine coefficients without changing selected support or the shared interval functional. FP64 moments and accumulation remain.
- Haar closure first reduces repeated scalar `complete_row_positions` with the minimum activation rank. Address decoding, root resolution, Morton ranking, and causal sorting then operate on unique rows. It no longer sorts and gathers the wide causal relation for every repeated ancestor. The final document/stage/root/Morton order is unchanged.
- Remaining identity-array `repeat_interleave` gathers in the Haar layout owner were removed.
- Native sparse reduction retains the parallel radix implementation. Its primary key is a declared document ordinal, so that pass sorts only the bits needed for the document count and its inactive sentinel. Native row and column coordinates remain full signed int64. The sole caller supplies this ordinal bound explicitly. There is no coordinate-width inference or reduced-coordinate fallback.
- Uniform race publication now reads compact document counts and random keys directly in the permutation kernel, and writes final document IDs, ranks, and complete-row positions. The old expanded population/key arrays and separate permutation wrapper were deleted. Exact allocation still requires one compact prefix-count observation; this is not a claim of zero host boundaries.
- Gradient clipping uses the configured scalar directly instead of constructing and transferring a CUDA scalar on every optimizer update. Its norm and finiteness law remain.

The net production change removes more lines than it adds. `pyproject.toml` and `uv.lock` both pin dc-attention `a3032118739ddf0445d1ac5e7e1904df05b2539a`, published on `attn-native-segments-20260913`. That dependency's final change is 12 insertions and seven deletions relative to the prior pin. All code was committed and pushed before execution.

## Executions and the rejected kernel

| Run | Source revision | Mean docs/s, updates 6–24 | Mean docs/s, updates 35–48 |
|---|---|---:|---:|
| Prior `text_binary_ranges_20260913` | `f9cd3f28` | 851.20 | 907.60 |
| `text_hotspots_20260913` | `a264d22b` | 826.04 | 899.01 |
| `text_segmented_hotspots_20260913` | `0bc45e17` | 474.66 | 496.82 |
| `text_bounded_radix_20260913` | `adecf799` | 943.02 | 998.58 |
| `text_fused_race_20260913` | `b89a96a7` | 957.36 | 1,013.03 |

The first schedule/search changes alone did not improve throughput. The second execution tried CUB segmented radix sorting over already authored document intervals. That preserved values but reduced parallelism for the large segments: its two segmented-sort kernel families consumed 39.87 seconds across the capture and overwhelmed the other improvements. It was removed from the surviving dependency. Its executed source, checkpoints, evaluation, and profile remain committed as evidence; it is not an alternate runtime branch.

Final normalized capture costs fell from approximately 136.7 to 96.3 ms/update for Haar row tiles (29.6%), 63.7 to 45.6 ms/update across radix-onesweep kernel families (28.5%), and 40.0 to 25.2 ms/update for the large int64 vectorized gather (37.1%). These capture totals include three fixed checkpoint evaluations and unequal training update counts, so they are approximate attribution, not isolated training-only timings. The accompanying final CSVs and numerical relation retain exact totals, instance counts, and normalization denominators.

A 20-second Python stack capture during the bounded-radix run produced 2,171 samples with zero sampling errors. It exposed the uniform-prefix expansion boundary and the per-update scalar construction in gradient clipping, motivating the last change. Inclusive stack weights overlap and are not additive phase wall times.

## Correctness and evidence

All four new runs use the unchanged original source distribution, uniform policy, model, 320-document heterogeneous physical microbatches, 640-document optimizer batch, and 120-second training configuration. They execute the existing training/evaluation/publication path on nkcut2's H200. An unrelated GPU workload remained running. There were no tests, test files, or pytest invocations.

The final initial checkpoint has 32 byte-identical PNGs against the prior binary-transport run. Its largest document coefficient-MSE difference is 8.537615059367454e-14. Complete initial metric-column comparisons, same-update loss differences, artifact hashes, throughput intervals and CUDA summaries are retained in `2026-09-13-hotspot-removal-evidence.json`. Comparing final losses alone would confound the different numbers of optimizer updates.

Checkpoints, telemetry and CUDA captures are retained under `runs/<run-name>`, evaluation relations and figures under `figures/training_evidence/<run-name>`, and execution manifests/receipts under the corresponding remote-experiment and presentation directories. This is a measured improvement to the named hotspots, not evidence of the requested overall 1,000× baseline or four-source joint acceptance.

All 468 manifest entries across the four new executions match their locally retained byte sizes and SHA-256 hashes. The 117 entries from the baseline were also rechecked and match. The final CUDA profile still spends 40.7% of kernel time in Haar row tiles, 16.5% in the largest radix-onesweep family, and 10.6% in the large gather; these are reduced costs, not eliminated operations.

After collection and integrity verification, `/home/bigboi/attn_demo-runtime-hotspots-20260913` and task-specific temporary profile exports were removed. The independent binary dataset service remains running as PID 514451. Its checkout, base environment, legacy dataset servers, and unrelated GPU workload were not removed.
