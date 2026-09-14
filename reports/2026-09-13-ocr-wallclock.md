# OCR structure through full-backbone autoencoding

Requested measurement (user, 2026-09-13):

> “10 minute wallclock normalized run measuring something tangible like a measure of image structure (e.g. ocr through autoencoding; images where there is text in the selected basis which is ocr-parsable, and how much string rewriting distance the output ocr results are compared to the input)”

## Protocol

Source revision `e6ea0a66cef23b3dd6e3e61df10e94e38d149a1a`, configuration
`configs/text_ocr_backbone_10min_20260913.json`, H200 on `nkcut2`.
This uses the complete shared SiT encoder and decoder, with 320 independently
sampled documents per ragged physical microbatch and 640 per optimizer update.
It is a single-source development diagnostic, not four-source acceptance.

The existing TinyStories source authors readable prefixes using its existing
`clip_prefix`, `discrete_uniform`, and `query_grid` layout laws. The source
fragment specifies 14/16-pixel glyphs, varied aspect ratios, no geometric depth
increments, and a 64-pixel base long side. It reuses the immutable corpus and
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

Results and retained artifact references will be appended after collection.
