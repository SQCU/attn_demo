# Historical embedding and contemporary dataflow review

Reviewed contemporary revision `35bcfa42` against the August 1–3 model era
and the source immediately before `765e3750` (`749ceb3180dc499dff19d448db2c3fec5ae3a5e4`).
This is source/history evidence, not a new reconstruction evaluation.

## Confirmed gross algorithmic difference: the unit of tokenization

The old implementation embedded a Morton-ordered **brick of coefficients**.
The contemporary implementation embeds **one coefficient vector**. This was
not merely deduplication of equivalent embedding implementations.

At `765e3750^`, `src/data/spectral_patches.py::_chunk_planes` (line 533)
orders a plane's cells, groups `cells_per_patch` cells, and reshapes each group
to `channels * cells_per_patch` scalar lanes. Its framing records patch
geometry and valid counts; reconstruction reverses that packing. The old
encoder's projection input dimension is the resulting patch dimension.

Today, `src/dnn/modules/task_basis_operations.py::_embed_task_basis_row_values`
pads `values.shape[1]` lanes to H and projects that individual row. For the
RGB OCR source, this is three meaningful lanes padded to H=512. Unembedding
projects H to H and selects the live coefficient lanes. Haar orientation is
an explicit row address, rather than a further group of coefficients inside
the old brick.

The historical fine-1024 configuration imports the base
`sit_continuous_haar_morton_256.json`, which declares `cells_per_patch` as
`[64, 64, 256, 1024]`, and overrides `tokens_per_scale` to
`[64, 128, 256, 1024]`: 1,472 configured body tokens. Its imported Dragon
source uses shapes `[256,1024]`, `[512,512]`, `[1024,256]`, each 262,144 pixels.
The contemporary OCR run has 3,200–3,840 body rows for 80×40/48 images.
The historical report `docs/continuous_sit_scale_balancing_20260801.md`,
retained at `765e3750^`, reports successful structured reconstructions,
including spatial correlation 0.92784 for its fine-1024 control.

Those different sources and training configurations are not a controlled
throughput comparison. They nevertheless establish a drastic change in
coefficient packing per attention token. The old base training configuration
also used a physical microbatch of four and an adaptive effective batch of
16–64; it did not use today's 320/640 document contract. Ten minutes therefore
does not imply comparable optimizer progress.

This row granularity is now explicit in the current authority:
`docs/literal-metadata-coefficient-sequence.sml::embedCoefficient` applies
`padH` to `coefficientValues`, and the revision plan says runtime channels
are the value lanes of one basis row. Restoring old brick semantics would
change this contract. No source-specific patch encoder was restored during
this review.

## A second structural difference: normalization sees much less signal

The current coefficient embedding biases are explicitly zeroed by
`initialize_coefficient_projection_biases_`. This was introduced in
`856cb2f3`, with historical standalone-autoembedding evidence, rather than
being an unnoticed default of `ConfiguredProjection`.

For positive collinear coefficient vectors, a zero-bias embedding gives
`E(a*x) = a*E(x)`. LayerNorm approximately removes this scale when its variance
dominates epsilon. Current attention therefore initially receives much less
amplitude information from such individual rows than it would receive from
a brick containing multiple independently varying coefficients. This is
particularly relevant to monochrome text. The residual stream still retains
the unnormalized state, and attention adds context, so this is **not a proof
of complete information loss or the cause of the identical reconstructions**.

Learned absolute position vectors existed in the August 1 encoder and decoder.
`d9051d8f` removed them on August 3 and passed positions to the backbone instead.
Current packed execution passes document-local logical positions to RoPE.
Thus absence of learned position vectors predates the August 24 port; it
cannot accurately be described as that port silently deleting positions.

## Metadata and inverse correspondence audited

The current full encoder and decoder do receive the three literal prefixes:

- `encode_task_basis_metadata` builds geometry, intrinsic-sparsity and
  realized-graph token streams; `_concatenate_document_token_sequences`
  concatenates them per document with vocabulary namespace offsets.
- `prepare_task_basis_document_encoding` prepares the combined literal/body
  layout. `materialize_task_basis_encoder_span` places metadata embeddings
  and coefficient embeddings at their corresponding physical positions.
- `materialize_task_basis_decoder_span` embeds the same metadata token IDs
  and scatters selected encoder latents into the corresponding decoder body
  positions. Unselected body positions begin with zero latents.
- The epsilon estimator's geometry-only prefix is deliberate label censoring;
  that path must not be mistaken for the full autoencoder context.

Graph-field RVQ is lossy, unlike the exact integer geometry framing. The
decoder additionally retains the source-authored complete-row route. That
distinction matters when discussing what can be reconstructed from tokens
alone, but the current full-budget OCR run does not establish that lossy
graph headers caused its collapse.

The inspected selected-row gather, encoder-dependency sorting, decoder scatter,
projection-family selection and population-sigma foreign keys use matching
relations. `c_in` divides by the population sigma and `c_out` multiplies by
the corresponding sigma. No confirmed lane permutation, missing full-model
prefix, or mismatched analysis/synthesis inverse emerged from this inspection.
Learned embedding and unembedding matrices are independent; they are not
algebraic inverses at initialization, which alone is not a defect.

## Outcome and limits

The claim that the old and contemporary systems use the same embedding
strategy is false: brick tokenization was replaced by per-coefficient
tokenization, changing attention work and the signal presented to normalization.
This is a concrete structural difference deserving investigation before
another loss-only correction or training run.

The current identical-looking OCR reconstructions remain unresolved. The
previous bounded-log-support correction did not recover any OCR strings in
the ten-minute budget. This review does not claim that changing token packing
or bias initialization has fixed that failure. No training or repository code
was executed, and no model implementation was changed for this review.
