# OCR structure through full-backbone autoencoding

Retrospective correction (2026-09-14): the readable-prefix/word setup below
regressed the intended complete-story templating and source mixture. Its use
of "corrected" refers to the small probe's glyph setup, not correctness of the
requested data task. See [the dataset regression record](../docs/dataset-construction-and-mixture-regression-20260914.md).

Requested measurement (user, 2026-09-13):

> “10 minute wallclock normalized run measuring something tangible like a measure of image structure (e.g. ocr through autoencoding; images where there is text in the selected basis which is ocr-parsable, and how much string rewriting distance the output ocr results are compared to the input)”

## Protocol

Corrected source revision `fb4406317bc5389f64edb4afe5eaab51d196dd1f`, configuration
`configs/text_ocr_backbone_10min_r2_20260913.json`, H200 on `nkcut2`.
This uses the complete shared SiT encoder and decoder, with 320 independently
sampled documents per ragged physical microbatch and 640 per optimizer update.
It is a single-source development diagnostic, not four-source acceptance.

The existing TinyStories source authors readable prefixes using its existing
`clip_prefix`, `discrete_uniform`, and `query_grid` layout laws. The source
fragment specifies atlas-declared 28-pixel glyphs, varied aspect ratios, no
geometric depth increments, and an 80-pixel long side (40/48-pixel short side). It reuses the immutable corpus and
native coefficient source. Training identities are sampled by the existing
population law; the evaluation identities and selection replay are fixed.
Uniform selection retains up to 4096 coefficient rows per document. Evaluation
retains complete-target coefficient metrics alongside synthesized image pages.

The 600-second budget begins after initial checkpoint publication and CUDA
synchronization. It includes compilation, data acquisition and training, and
finishes the current optimizer update before stopping. Report actual retained
checkpoint seconds and the overrun; do not divide completed work by a nominal
600 seconds if the run took longer. Post-training checkpoint evaluation and
workstation transfer are separate from this clock.

OCR uses the configured Tesseract executable, retaining its version, binary
hash, invocation, return codes, timeouts, and paired normalized strings. Text
normalization collapses whitespace and lowercases, consistently with the
existing terminal OCR owner. `character_edit_distance` is unit-cost Levenshtein
(insertions, deletions, substitutions). `character_error` is the mean of
`distance / max(input_length, output_length, 1)` over nonempty input OCR.
It is null when no input OCR is nonempty. The older `character_recovery` field
remains SequenceMatcher similarity and is not the complement of this new error.
Report OCR-readable coverage and failures separately; blank input/output pairs
do not demonstrate preserved structure. This is **error after synthesis and
OCR**, not a replacement for coefficient-space error or an OCR accuracy claim
against a human transcript.

For the strict 600-second score, use the latest completed checkpoint at or before
the deadline. Report the post-deadline optimizer update separately. Checkpoint
state seconds precede checkpoint publication; telemetry seconds include that
publication, so these two timestamps need not coincide.

## Retained first attempt

Source `e6ea0a66cef23b3dd6e3e61df10e94e38d149a1a` and configuration
`configs/text_ocr_backbone_10min_20260913.json` requested 14/16-pixel glyphs that
were absent from the immutable atlas. The native size lookup silently selected
the final atlas entry, 36 px. The atlas declares only 28, 32 and 36 px, retained
in `reports/2026-09-13-ocr-glyph-manifest.json`. Four of eight input pages yielded
only short OCR fragments (`onc`, `onc`, `mir`, `th`), totaling 11 characters.
This is a failed readability setup, retained rather than presented as adequate
text-structure evidence. The corrected source fragment explicitly uses 28 px
and enough width for short words; the immutable corpus is unchanged.

The first run completed 1,920 documents in 691.4083 seconds (three updates).
Its pre-deadline middle checkpoint was at 466.0250 seconds, with 1,280 documents.
Complete-target coefficient MSE across 16 fixed identities was 0.6650850 at
initialization, 0.4352750 at the middle checkpoint, and 0.4020104 at the final
checkpoint. Normalized OCR edit distance remained 1.0 on the four readable
fragments. Micro-averaged character error rate was 1.0 initially and at the
middle checkpoint, then worsened to 2.6364 from spurious output text after the
deadline. No exact string was recovered. This coefficient improvement does not
demonstrate preservation of text structure.

All 116 producer-manifested artifacts passed local byte-count and SHA-256
verification. Initial/middle/final checkpoints, workload log, telemetry, plots,
paired PNGs, source evaluation relations and the local retention receipt are
committed under `runs/text_ocr_backbone_10min_20260913`, its corresponding
`runs/remote_experiments/` directory, and
`figures/training_evidence/text_ocr_backbone_10min_20260913`.

## Corrected readable-word run

All eight fixed input pages produced successful, nonempty OCR; all target and
reconstruction OCR invocations returned zero without timeout. Input strings were
`kate`, `once`, `once,`, `once`, `tim`, `miriarr`, `the`, and `joe`: 33 normalized
characters. These are OCR references, not manually corrected transcripts; the
source clips a prefix, and OCR is imperfect on the partly clipped `Miriam` page.
The native pages are 80×40 or 80×48, within the 4,096-row budget. This is a small
word-structure diagnostic, not a sentence-level OCR benchmark.

| Retained model state | State seconds | Updates / images | Coefficient MSE (16 images) | OCR normalized edit distance | Character error rate | Exact OCR matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 0 | 0 / 0 | 0.5656968893 | 1.0 | 1.0 | 0 / 8 |
| Within 600-second budget | 533.0671 | 2 / 1,280 | 0.4062677090 | 1.0 | 1.0 | 0 / 8 |
| Final, outside budget | 809.3977 | 3 / 1,920 | 0.3727067994 | 1.0 | 1.0 | 0 / 8 |

Every reconstruction OCR string is empty at every checkpoint. Consequently the
edit distance is exactly the input character count: all 33 characters must be
deleted, and there is **no measured text recovery**. Coefficient MSE improved
28.18% within budget and 34.12% after the extra update. Neither improvement
preserved this basic image structure. The reconstructed pages show colored grid
patterns rather than words; the OCR emptiness is not an OCR process failure.

The telemetry records update completion at 273.4650, 540.5063 and 809.3958
seconds. The last two update rates are 2.3966 and 2.3802 images/s; total throughput
is 1,920 / 809.3977 = 2.3721 images/s. The 600-second window credits only the
1,280 images whose optimizer updates completed by the deadline (2.1333 credited
images per budget second). The trainer overshot its nominal budget by 209.40
seconds to finish the third update. This is not an exactly 600-second stopped
workload; the strict-budget score deliberately excludes that extra update.

The structural error reduction per training second is zero in this run. The
small, short-text cohort and two in-budget optimizer updates limit broader
conclusions: this measures failure of the present ten-minute training recipe,
not an impossibility of learning the representation with more or different
training. It provides a concrete outcome metric alongside coefficient loss.

- [OCR trajectory and deadline accounting](../figures/training_evidence/text_ocr_backbone_10min_r2_20260913/ocr_summary/ocr_wallclock.json)
- [Wallclock figure](../figures/training_evidence/text_ocr_backbone_10min_r2_20260913/ocr_summary/ocr_wallclock.png)
- [Input and in-budget reconstruction pages](../figures/training_evidence/text_ocr_backbone_10min_r2_20260913/ocr_summary/ocr_pages.png)
- [In-budget source evaluation](../figures/training_evidence/text_ocr_backbone_10min_r2_20260913/haar_tinystories/middle/eval.json)

All 116 artifacts from each run, including all checkpoint bytes, have been
verified in the retained main worktree. The temporary OCR runtime checkouts
were removed after collection; the dataset service and unrelated VLLM process
remain. See [artifact verification](2026-09-14-ocr-artifact-verification.json)
and [runtime cleanup](2026-09-14-ocr-runtime-cleanup.json).
