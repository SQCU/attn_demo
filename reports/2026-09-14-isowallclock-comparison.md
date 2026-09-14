# Ten-minute text-image training comparison

This is a single-source development diagnostic, not four-source acceptance. Both arms used the shared full 8+8-layer SiT, K=8 production embedding, 320-document heterogeneous physical microbatches and 640-document optimizer batches. Initial model tensors are exactly identical (244 tensors; retained initialization receipt). Baseline training source is 15309e3a; corrected training source is f5fc6061. The correction isolates the two estimator gradients and restores bounded support-energy weighting; these runs predate the attention performance refactor.

Only the last GPU-completed optimizer update within 600 seconds is evaluated: step 3 / 1,920 documents in both arms. Baseline completed at 530.2494 seconds and corrected at 453.1005 seconds. Step 4 exceeded the budget in both arms and is excluded. Checkpoint publication time and contention from an unrelated VLLM process are included in wallclock; these are not dedicated-GPU bandwidth figures. All initial/middle/budget/final checkpoints and evaluation artifacts are retained locally.

| Metric | Initial (both) | Baseline at budget | Corrected at budget |
|---|---:|---:|---:|
| Emitted coefficient MSE, 16 documents | 0.856860 | 0.579948 | 0.466364 |
| OCR normalized string edit distance, fixed 8-document cohort | 0.957386 | 0.968344 | 0.873810 |
| OCR character error rate | 1.181818 | 1.636364 | 1.000000 |
| Paired-minus-mismatched signed edge cosine | -0.004743 | 0.018661 | 0.011187 |

The corrected coefficient MSE is 19.6% below the baseline at budget, but the rendered results do **not** demonstrate readable text recovery. They remain dominated by a common colored lattice. The small positive edge-alignment gains are weak evidence of input dependence, not a structural-reconstruction success. OCR returns `oe` for target `joe` in one corrected image, but this isolated fragment does not establish recovery across the cohort. Neither arm reconstructs an exact OCR string. No OCR runtime failures occurred.

The paired reconstructions and complete per-document statistics are in `figures/training_evidence/text_isowallclock_comparison_20260914/`. Targets retain their native shapes; the mismatched comparison uses only different identities with matching native geometry. No resize, cohort reselection, or over-budget update is used. There is no statistical replication.

## Attention-refactored arm

The same 600-second contract at runtime 7d0065a9 completes 10 in-budget updates / 6,400 images, compared with 3 / 1,920 in each earlier arm. The last retained update finishes at 558.5832 seconds. All 244 initialization tensors match exactly; only the run name differs in the serialized training contract.

Coefficient MSE is 0.336527, OCR normalized edit distance 0.883333, and paired-minus-mismatched signed edge cosine 0.065275. The additional optimization produces more input-specific edge alignment but still no readable reconstructed text or exact OCR string. This arm precedes the subsequent checkpoint-publication optimization. The complete three-arm comparison is `figures/training_evidence/text_isowallclock_attention_comparison_20260914/`.
