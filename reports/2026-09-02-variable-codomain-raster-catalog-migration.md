# Variable-codomain immutable raster catalog migration

Publisher revision `1735f867` replaces the RGB-only raster catalog contract
with the single `attn_demo_immutable_raster_catalog_v2` algebra. Every member
now declares its positive `runtime_scalar_count`, exact Pillow image format and
mode under `interleaved_uint8_divide_255_v1`, and the three source-authored
scalar-lane positions used by the RGB presentation functional. There is no v1
parser, compatibility alias, width-inferred decoder, or Haar/model-side RGB
branch.

The canonical catalogs were republished from their unchanged source PNGs by
the committed publisher into durable external replicas:

- `/Users/mdot/dataset-runtime/attn_demo_animatrix_raster_catalog_v2`
  contains 1,152 image members. Dataset digest
  `659cafd413c8572117b0f8800651da1bca3f6cd46da54751dc1049e4ef68bebf`;
  catalog SHA-256
  `99d9069dff47947394823019538a4cc75b89656ff7aba90997644506f1b25ec0`.
- `/Users/mdot/dataset-runtime/attn_demo_utena_raster_catalog_v2`
  contains 1,248 image members. Dataset digest
  `b5d5627759a2197560020c7ed90ac5d6cb82e5d81f7a59e25cb0051bdb25c6f6`;
  catalog SHA-256
  `c74a96d387f4f65623f444056871e2ffb17a309746dc6005b9644c28c8574eeb`.

Both publications used hard links to the existing immutable member bytes.
Their member order, names, byte counts, SHA-256 identities, native shapes,
`uint8 / 255` sampled values, identity RGB lane functional `[0, 1, 2]`, Haar
addresses, and measured RGB population preconditioning therefore remain
unchanged. Only the catalog bytes, dataset identity/digest, and repository
descriptor fragments change. The R90/R91 v1 records remain historical evidence
for the byte-identical RGB populations; they are not current configuration
authority.

Below source integration, `PackedSampledFields`, Haar analysis/synthesis,
coefficient packets, model embedding/unembedding, and losses use the physical
high-water tensor width together with per-document live scalar counts. RGB
histograms, opponent chroma, and PNG presentation receive only fields produced
by the explicit source-authored lane-to-RGB functional. Generic sampled-field
MSE and spatial metrics continue to consume every live source lane.
