# Consolidated coefficient-kernel recovery

The requested 1000x end-to-end baseline has **not** been recovered or demonstrated.
The final combined revision completes the existing 320/640-document ragged
production-autoembedding diagnostic at 379.861 documents/s over its full
120-second window, versus 66.263 documents/s initially: **5.73x**. Its last ten
intervals average 437.663 documents/s. These are profiled, shared-H200 timings,
not uncontended production rates.

## Replacements retained in the single implementation

| Regression | Replacement |
|---|---|
| Repeated native-cell integration for every selected coefficient | Retained sparse FP64 column moments and the shared exact Haar interval law |
| Fixed eight-way work/partial allocation even for empty support | Counted nonempty native-row tiles with persistent execution |
| Worst-glyph byte estimates forcing singleton source acquisition | One authored ragged source group, counted coverage, and allocator-derived native capacity |
| Every live row contending on one global native tail atomic | Boundary-only key/count publication and contiguous segmented reduction |
| Entire warp and redundant key writes for each scalar run | Parallel tile scan with terminal segment accumulation |
| Text opening discarded the configured decoded cache | The existing shared bounded immutable `DecodedTensorCache` |
| Indexed Python scalar initialization in the shared prefix constructor | Device fill of its one-element boundary |

Real batching also exposed two correctness defects: the native reducer's actual
primary key was bound incorrectly for text, and line-initial glyph positions
subtracted a global prefix from zero. Both are corrected in their existing
owners. Old faulty source images are therefore not a correctness authority for
those glyphs.

The upstream native change is committed at
`a8d33a4acf26cbdb085b804698ea7a33be7d4e13`, pinned in both dependency files, and
available as [draft dc-attention PR #3](https://github.com/Dash-Crystal/dc-attention/pull/3).
Its native-only comparison reproduced initial coefficient MSE within 2.3e-15
and coefficient histogram KL exactly. Median native publication fell from
4.565 ms to 53.984 us, about **84.5x**; this is one kernel, not the whole pipeline.
Float32 native reduction order changes; this workload exercises the int64
optical-density reduction.

## End-to-end evidence

The final run is `text_support_resident_20260913`, executed from `ecfe4251`.
Against the corrected-source allocator reference, its initial coefficient MSE
differs by 1.11e-14 and its initial coefficient histogram KL is identical. All
eight retained representative source-target PNGs are byte-identical. The model,
optimizer, preconditioning, policy, source population, and 320/640 ragged batch
sizes were retained. No tests or pytest were added or invoked. These
single-source diagnostics are not four-source acceptance.

- [Measured comparison](2026-09-13-text-kernel-recovery-comparison.json)
- [Named inventory and historical provenance](2026-09-13-text-support-regression.md)
- [Final kernel profile](2026-09-13-text-resident-kernels.csv)
- [Final CUDA API profile](2026-09-13-text-resident-cuda-api.csv)
- [Installed native dependency provenance](2026-09-13-segmented-native-installed-source.json)
- [Final independent receipt](../figures/training_evidence/text_support_resident_20260913/remote_execution/retention_receipt.json)
- [Final training figures](../figures/training_evidence/text_support_resident_20260913/training_overview.png)

Initial/middle/final checkpoints, figures, producer logs, manifests, and raw
Nsight captures are retained locally, including the failed compiler invocation
and the invalid multi-document-key-order run. A successful process exit is not
used to label that invalid run correct.

## Remaining work and timing limitation

The final GPU profile still assigns 45.1% to native-row intersection queries,
13.0% to native radix sorting, 10.7% to a vectorized gather, and 6.5% to dyadic
Morton rank construction. Retaining column moments has not eliminated all
repeated row-support work; this is not a claim that the full historical
retained-child-moment performance has been recovered.

An unrelated VLLM engine occupied about 88% of observed SM utilization during
measurement and 99% after this task's workload exited; its occupancy is retained
in [the device observation](2026-09-13-final-device-occupancy.txt). It was not
stopped. The reachable workstation GPUs were nearly full; two other workstations
were unreachable. An idle runtime was requested for a clean absolute comparison.
Contention does not prove that removing it would reach the requested 1000x.
