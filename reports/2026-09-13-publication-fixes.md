# Redundant coefficient preparation removed

## Implementation

The findings in [the four/six-week comparison](2026-09-13-four-six-week-bloat-comparison.md) were addressed in the shared production owners. Source baseline: `c80f60d1`. Main text execution: `2b3c6c36`. Learned-PDF candidate: `2c2e144d`; comparison source: `e7ad9b1e` on `publication-baseline-20260913`.

- Haar closure uses fused coordinate projections, retains coalesced coordinates, and publishes the complete row product only after budget selection. Ancestor kernels load seed coordinates directly rather than expanding descendant address arrays.
- Budget accounting accumulates masked costs directly, aggregates mandatory costs per document segment within a tile, and computes accepted prefixes per document. Haar publication forms one retained-position relation for every field.
- Packet publication writes existing document ownership and routing operands together into the final packet. One-group population products pass through intact.
- Selected text and raster Haar values write into the final packet destination. The redundant float32 staging product and full selection-slice owner were deleted. The required float64 text accumulator remains.
- Dense-PDF selection derives owner, identity and random operands in registers. It retains one full arrival-key array, compact per-document radix histograms, and the bounded selected prefix, instead of multiple complete-population identity/random/order products. Exact ordering still requires eight streaming radix passes; this is not a claim of a single read of every dense mass.
- Physical-span intersections stream the smaller sorted unique position relation and no longer copy the full source relation with a sentinel for each span.

## Original text workload

The completed run retained its three checkpoints, CUDA capture, telemetry, coefficient metrics, rendered figures and successful retention receipt under `runs/text_support_publication_20260913` and `figures/training_evidence/text_support_publication_20260913`.

| Matching interval | Resident docs/s | Prior operand reuse docs/s | Publication docs/s |
| --- | ---: | ---: | ---: |
| Steps 6–24 | 351.82 | 360.10 | 387.51 |
| Steps 35–48 | 405.88 | 424.85 | 468.91 |

This is 7.6–10.4% above the preceding operand-reuse revision, or 10.1–15.5% above the resident revision. It does not establish another 10× end-to-end improvement. These are shared-H200 observations, not isolated replicated timings. Compilation affects the initial update: 39.08 seconds in this run. Total training was 55 updates, 35,200 documents, 120.52 seconds.

Initial coefficient MSE was 0.8227571922058209 versus resident 0.8227571922058325. All 32 artifact-name-matched initial target PNGs were byte-identical. Full numerical comparisons are in [the retained JSON](2026-09-13-publication-comparison.json).

The capture attributes 43.5% of kernel time to text row tiles, 17.8% to native radix sorting and 12.7% to generic int64 gather. The new coordinate projection is 0.4%, ancestor projection 0.1%, and activation reduction 0.1%. Generic gather time is not assigned to a Python caller without evidence. Kernel and API tables are retained beside this report.

## Learned-PDF execution corrections

Uniform and current-epsilon PDF descriptors are empty immutable products. Ordinary tuple equality made these distinct cases equal, silently deduplicating learned evaluations into uniform ones. Selection equality, runtime lookup and evaluator deduplication now preserve the PDF case type. No earlier run affected by that defect is evidence that the learned path executed.

Actually executing that path exposed a scalar/vector mismatch in the existing epsilon integration kernel. Its accumulators are now scalar float64 values, matching the per-edge scalar output. The historical comparison includes these same correctness repairs, while retaining its previous dense reducer and preparation implementation.

Failed and interrupted diagnostics are retained with their real exit status. They include the duplicate selection publication failure, missing learned presentation declaration, missing CUTLASS dependency, interrupted whole-relation work and epsilon compilation failure. They are not successful learned-PDF validation.

The final comparison uses heterogeneous 1,024–4,096-coefficient Dragon documents, learned budget 256, and an 8,192-row physical workspace in both revisions. Model, source law and 320/640 batching are retained. Its timing cannot be presented as improvement on the original larger source population.

The R7 learned evaluations completed at all three checkpoints before figure assembly failed on the inherited uniform trajectory selection. Initial-checkpoint comparison gives a maximum per-document coefficient-MSE difference of 6.106226635438361e-16, identical histogram-KL columns, and all 24 rendered artifacts byte-identical. See [the learned comparison](2026-09-13-learned-publication-comparison.json). This numerical evidence is valid despite the separately retained publication failure.

The R7 capture contains three arrival-kernel launches, 24 histogram launches, 24 radix-digit launches and three prefix-publication launches: the new dense reducer really executed for initial, middle and final evaluation. Their combined device time is 167,392 ns. This excludes bounded sorting, launches, allocation, PDF construction and the rest of preparation, so it is not a dense-selector or end-to-end speedup measurement. The learned capture is dominated by flex-attention (85.8% of device kernel time). Python stack samples also exposed repeated native CSR mask lowering; this task has not removed that dependency work.

Runtime packages are retained in [the package inventory](2026-09-13-publication-runtime-packages.txt). The additional CUTLASS dependencies were installed in this task's isolated environment; the preexisting shared environment and unrelated GPU workload were left alone.

## Complete publication

R8 completed successfully in both revisions: candidate `a70d7de5`, baseline `75f0371f`. Both `evaluation_series.json` manifests are complete and both retention receipts report `evidence_complete`, producer return code 0. The final configuration explicitly selects the learned policy for the training trajectory. Initial-checkpoint agreement remains within 8.89e-16 per document, with identical histogram KL and all 24 artifact PNGs byte-identical; [complete-run comparison](2026-09-13-learned-publication-complete-comparison.json).

All three checkpoints, telemetry, actual CUDA captures, evaluation JSON, artifacts and trajectory figures are committed under `runs/dragon_publication_r8_20260913`, `runs/dragon_publication_baseline_r8_20260913` and the corresponding `figures/training_evidence` mappings. Earlier failed or interrupted outputs are preserved separately. The baseline branch retains the historical source plus the shared correctness repairs; it is not merged back into the production source.

Artifact-integrity collection checked all 117 text artifacts and 93 artifacts from each completed learned run against their retained SHA-256 manifests; there were no mismatches. All three temporary remote runtime checkouts and the local comparison worktree were removed after collection. Source and evidence remain in the main history and the retained baseline branch, both pushed to the runtime bare repository.

## Scope

No unit tests or pytest were added or run. Validation uses the existing training and checkpoint evaluation/presentation path. No four-source joint acceptance or complete 10× performance target has been established by these diagnostics.
