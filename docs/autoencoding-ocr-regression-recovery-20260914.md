# OCR autoencoding recovery: regressions, interventions and evidence

**Dataset scope correction:** the scores below use clipped single-word/prefix
images, not the required complete-story, negative-space templates or full
dataset mixture. This was a source-configuration regression, not completion
of the intended task. See [the construction and mixture root-cause record](dataset-construction-and-mixture-regression-20260914.md).

> "lets identify the last few interventions we needed and what the regression source were as project documentation"
>
> — User, 2026-09-14

The last proven algebra defect was **one-sided, width-dependent projection
gain**. The final observed transition out of zero OCR, however, was obtained
by training the corrected full model for enough actual optimizer updates:
the short run still recovered no words; the longer run recovered text. These
are different claims. There is no single-factor experiment showing that the
gain correction alone caused the OCR recovery.

## What changed last

| Problem and source evidence | Intervention and owner | What the evidence establishes |
| --- | --- | --- |
| The shared port treated one coefficient location as a projection input and padded its value lanes to H. `4101d89e` introduced this padding in `task_basis_operations.py`; the parent of `a5c7b506` still contains it. Its metadata construction also lacked the subsequently added exact ordering/selection records. These are source locations, not a claim to the earliest occurrence of every defect. | `a5c7b506` restored eight-location patches and exact Morton/patch ordering plus run-coded selected ordinals. `f4a5e321` packed multiple intervals per descriptor. Shared ownership is `src/data/header.py`, `coefficient_patches.py`, `basis_geometry.py` and the production task-basis operations. | In the recovered run, packing squared error is zero and all 56,320 selected row ordinals/document identities match after metadata decoding. Restoring correspondence does not by itself prove learning. |
| Compact projection sliced H-by-D weights from an H-by-H bank but retained initialization variance based on H. For RGB patches D=24 and H=512, input-driven output variance was only D/H of ordinary live-fan-in initialization. | `0ed6f4a7` applied the declared live-width input gain. | Same-checkpoint interventions improved coefficient error and input response, but still produced zero OCR words. This was a conditioning improvement, not evidence of rank repair or text recovery. |
| **That correction itself introduced a further inconsistency:** input gain depended on D, while unembedding had no reciprocal gain. Different live widths demanded incompatible identities from overlapping portions of the same affine product. | `2860c909` paired the gains in the shared embedding/unembedding path. The compact standalone composition cancels the linear gains and scales its intercept and corresponding backward contribution. The default gain exponent is explicitly 0.5. | This repairs the variable-width affine law. A fixed RGB width could absorb a constant gain into learned weights, so the multi-width impossibility is not proof that this defect alone caused zero OCR in the RGB experiment. |
| Estimator objectives could drive their upstream states; the first restored target-energy surrogate also produced excessive gradients on empty-target patches. Historical support weighting had been deleted during the earlier port; the exact deletion/recovery history is recorded separately. | `e3ef205d` isolates both estimator inputs, retains the requested STE and normalizes estimator objectives. `e4ed619a` restores patch support-energy weighting; `797ef3da` replaces its initially unbounded derivative with the historical prediction-bounded variant. See the [normalization authority/history](coefficient-normalization-authority-history.md). | These are objective/gradient corrections present in the successful run. They were not independently ablated against OCR in the final comparison. Large displayed relative loss can remain on empty patches even when its STE derivative is bounded; displayed loss is not gradient magnitude. |
| Unconditional encoder replay, fixed-capacity projection work, repeated correspondence construction, all-partial attention tiles and synchronous publication consumed training time. A separate gradient-only profiler was also being mistaken for training bandwidth. | `af6e8201` removed unconditional replay; `df312bf3` uses configured GEMMs over live carriers. Shared sparse tile classification, interval simplification, bounded asynchronous publication and the actual-trainer profiler followed. Exact revisions and dependency repairs are in the [iteration report](../reports/2026-09-14-real-training-iteration-costs.md). | Matched first two warm optimizer intervals fell from 19.095 to 11.011 seconds per 640 documents. This is 1.73× throughput, not 1000×, and not the under-one-second target. Flash also had substantial cold compilation cost. |

The replay correction also gives live autograd activations their own per-span
storage; a reusable execution workspace must not overwrite tensors retained
for backward. This ownership issue and unconditional recomputation are distinct
from the intentionally detached estimator teacher path.

The successful run did **not** remove final LayerNorm, replace the latent maps,
introduce an alternative codec, or add a backbone autoembedding loss. Final
LayerNorm and independent latent maps already existed at `749ceb31`; their
conditioning effects remain hypotheses, not proven causes of this recovery.

## The last algebra correction

The full algebra has one owner: the [literal sequence specification](literal-metadata-coefficient-sequence-revision-plan.md).
For a normalized patch with declared width D=K*C, the encoder uses gain
g=sqrt(H/D), and unembedding uses 1/g. The population sigma foreign key and
patch-slot mapping must match in both directions. Parameter capacity H does
not define source channel count or the number of coefficient locations.

Before reciprocal unembedding, the standalone linear map was g(D) times the
shared matrix product. At H=512, D=8 requires its overlapping leading block to
equal I/8, while D=24 requires that same block to equal I/sqrt(512/24). Both
cannot hold. Paired gains leave the same identity target at either width.
Independent learned matrices are still not automatically inverses; a full
transformer is also not the standalone affine composition.

`docs/context-dependence-measurement.md` previously perpetuated the one-sided
law by stating that unembedding needed no gain. That stale claim and its
superseded derivative formula have been removed in favour of the shared
specification. This documentation error was part of the regression risk.

## What actually recovered

These are single-source development observations with eight rendered OCR
examples and 16 coefficient-evaluation documents. They are not a held-out
generalization claim, a replicated causal ablation, or four-source acceptance.
The model is H=512, eight encoder and eight decoder layers, context limit
4096, with independent ragged 320-document microbatches and 640 documents per
optimizer update.

| Run / checkpoint | Completed updates | Recorded training seconds | OCR word support | Character error after OCR |
| --- | ---: | ---: | ---: | ---: |
| Paired-gain standalone, initial | 0 | 0 | 0 | 0.81855 |
| Paired-gain standalone, final | 99 | 60.052 | 1.00 | 0 |
| Paired-gain full backbone, short final | 7 | 125.528 | 0 | 0.94350 |
| Paired-gain full backbone, long initial | 0 | 0 | 0 | 0.96825 |
| Paired-gain full backbone, long middle | 21 | 307.237 | 0.50 | 0.46964 |
| Paired-gain full backbone, long final | 48 | 607.806 | 0.75 | 0.13095 |

The long full run completed 47 updates within its 600-second budget, at
597.903 seconds, then finished one in-flight update. **The 75% OCR number is
the final checkpoint at approximately 608 seconds**, not a claim about the
strictly within-budget checkpoint. Its character recovery is 0.89103 versus
0.26607 under mismatched output/target pairing. The short failed run scored
0.10271 versus 0.14920 under that mismatch control: nonconstant output had
not yet become useful text reconstruction.

The within-budget checkpoint has coefficient MSE 0.0390352, versus 0.749996
with coefficient input zeroed and 0.752894 after latent-row permutation.
Correct context therefore reduces error by approximately 94.8% against either
intervention. Coarse error is 97.4% below a zero predictor; detail error is
42.0% below zero. Before the longer optimization, detail improvement was only
2.36% in the paired-gain short run. This separates recovered fine structure
from merely learning the dominant coarse field.

![Actual full-backbone reconstruction, final long-run checkpoint](../figures/training_evidence/text_paired_gain_backbone_10min_20260914/haar_tinystories/final/artifacts/source_identity_859_uniform_pdf_budget_4096_replay_92756_reconstruction_source_authored_sampled_field_target_and_inverse_haar_reconstruction.png)

The letters are readable, but residual lattice/contrast error remains. The
standalone affine reconstruction is cleaner. Recovery is measurable rather
than complete.

## How to recognize recurrence through the existing evaluations

These are observations to retain, not new unit tests, runtime rejection
conditions, or another implementation of the coefficient contract.

1. **Check the composed function and its derivative.** A scaling, packing or
   fusion change includes embedding, unembedding, bias and backward. Consult
   the one authoritative algebra; do not justify one direction in isolation.
   In this run, sequential versus composed production affines have normalized
   MSE 1.08e-7 and maximum BF16 difference 0.0078125.
2. **Measure correspondence before blaming learning.** Retain packing error,
   exact decoded ordering/selection correspondence and declared population
   sigma keys. Morton order is not merely an unexplained tensor permutation.
3. **Measure useful dependence, not just variation.** Use identical repetition,
   coefficient-zero, sign/scale changes and latent permutation through
   `tools/measure_task_basis_conditioning.py`. Report coarse and detail errors
   separately; a shared lattice or coarse colour field earns no OCR credit.
4. **Count actual optimizer updates under the actual clock.** Use
   `tools/run_sit_task_basis_training.py` and retained telemetry. Record cold
   compilation, within-budget versus final in-flight checkpoints, and whether
   profiling was enabled. Seven updates and 48 updates are not equivalent
   evidence of a model's ability to learn. The longer run also changed backend
   and removed profiling, so this is not an isolated gain-law ablation.
5. **Inspect the rendered result and its mismatch control.** Publish paired
   target/reconstruction images and OCR edit distance on the same eligible
   documents. A loss decrease, nonzero gradient or activation response alone
   is insufficient. Preserve the source revision and actual artifacts.

## Evidence locations and remaining limits

- [Full-backbone initial/middle/final series](../figures/training_evidence/text_paired_gain_backbone_10min_20260914/evaluation_series.json), authored by `configs/text_paired_gain_backbone_10min_20260914.json`; runtime source `a7c83b3c`.
- [Within-budget stagewise dependence](../figures/training_evidence/paired_gain_backbone_10min_conditioning_20260914/summary.json), with exact checkpoint/configuration references in its sibling `context-sensitivity.json`.
- [Standalone 60-second series](../figures/training_evidence/text_paired_gain_autoembedding_20260914/evaluation_series.json), runtime `484be77a`; its three local checkpoints are SHA-256 verified.
- [Performance and source-history report](../reports/2026-09-14-real-training-iteration-costs.md) and [context-dependence method](context-dependence-measurement.md).

The rendered/metric evidence above is retained locally. Collection of the
large full-backbone checkpoints remains in progress at the time of writing.
Strictly within-budget OCR, the separate ten-minute standalone arm, and the
new bounded GPU trace are not results claimed here. Full-backbone updates
remain far above one second. Do not convert this recovery record into a claim
that all performance regressions or all sources have been repaired.
