# OCR structure through full-backbone autoencoding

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

Corrected-run results will be appended after collection.
