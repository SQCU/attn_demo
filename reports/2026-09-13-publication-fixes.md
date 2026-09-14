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

## Scope

No unit tests or pytest were added or run. Validation uses the existing training and checkpoint evaluation/presentation path. No four-source joint acceptance or complete 10× performance target has been established by these diagnostics.
