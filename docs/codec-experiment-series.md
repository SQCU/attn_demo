# Coefficient codec boundary

The surviving codec assemblies operate on coefficient documents, never image
rasters. Historical RGB codecs, RGB-backed data builders, and all executable
trainers were removed. Their results are not evidence for future design
decisions.

## Authoritative data flow

```text
imported continuous source
  -> scanline samples
  -> immediate horizontal CDF 9/7 lifting
  -> vertical and recursive lifting in coefficient buffers
  -> packed Mallat coefficient plane
  -> coarse-to-fine Morton rank
  -> independently shaped coefficient document
  -> ragged packed brick stream + document offsets + public layouts
  -> encoder
  -> categorical token IDs
  -> decoder
  -> coefficient bricks'
```

`src.data.open_source()` resolves the configured `module:function`, passes an
opaque source-owned configuration mapping, and returns a callable from sample
identity to `CoefficientDocument`. `src.data.prepare_batch()` calls that
producer for independently selected sample identities and packs the results
into `CoefficientBatch`. This is the only data-preparation interface admitted
by the codec configurations.

`CoefficientBatch.bricks` has shape `[total Morton bricks, brick feature]`.
`document_offsets` identifies each unrelated document span and `layouts`
carries one public layout per span. There is no rectangular document axis,
padding to a common length, or shape bucket. Local Morton rank is the position
within a span. The source's continuous definition is sampled one scanline at a
time and each scanline becomes lifting coefficients before it is retained.

`src.data.export` is the one terminal display boundary. It streams inverse
lifting scanlines into CPU NumPy arrays or directly encoded PNG bytes. No
function in `src.data` returns a raster-shaped torch tensor.

## Surviving codec assemblies

- Codex I: exact causal innovation analysis and serial algebraic synthesis.
- Codex I scan: logarithmic-depth affine causal scan lifting.
- Codex III: reversible coefficient transform, bounded intercode, and one
  scalar categorical ID per factorized vocabulary row.
- Codec IV / Intercode V / Decoder IV: causal learned sparse updates inside an
  exactly reversible coefficient transform, followed by variable-support
  factorized VQ.

Their configurations declare `data.source` explicitly. Morton ordering is an
inductive bias only at the encoder coefficient input and decoder coefficient
output. Code positions and token IDs do not receive a separately handwritten
coarse-to-fine interpretation.

## Removed surfaces

- raw RGB Codex-II variants;
- rectangular raster token autoencoders;
- JPEG-XL/SRVQ page pipelines and packed-pixel corpora;
- RGB-first probes and checkpoint evaluators;
- every executable training loop and training coordinator.

Deletion is intentional. A future trainer must consume `CoefficientBatch`
objects from the imported source interface. It may not restore an alternate
loader, silently convert an RGB tensor, or define a second serialization
contract.

Distributional colour and SDF/SVG metrics remain valid terminal evaluation
tools. They operate only after explicit coefficient export and do not feed
image-space tensors back into a codec or data source.
