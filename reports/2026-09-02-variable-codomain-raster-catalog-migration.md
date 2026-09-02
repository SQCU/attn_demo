# Variable-codomain packed raster catalog migration

The v2 singleton-blob publication described by the earlier version of this
record is superseded and is not current configuration authority. Implementation
revision `e6ad88d5` and configuration revision `85647310` establish the sole
`attn_demo_immutable_raster_catalog_v3` algebra. No v1/v2 parser, source case,
descriptor fragment, compatibility alias, or fallback remains active.

Each dataset now has exactly two immutable blobs: one compact catalog and one
packed payload. The catalog stores one distinct encoding record, one distinct
source-authored RGB presentation record, and member rows whose integer foreign
keys reference those tables. Member byte offsets must equal the exclusive
prefix of positive member lengths, the ranges must exactly cover the payload,
and both every member range and the whole payload carry SHA-256 identities.
Dataset-service materialization requests only selected ranges from the shared
payload.

The committed publisher produced these durable external replicas from the
unchanged canonical PNG populations:

- `/Users/mdot/dataset-runtime/attn_demo_animatrix_raster_catalog_v3` contains
  1,152 members in a 1,274,502,188-byte payload. Dataset digest
  `0af415e32599bd20b267b0777f594b7438336d2672781000d624ed15e8eff796`;
  catalog SHA-256
  `caa66d21afa984bb50a881d67f8b60e133f42d337ad601ac0b321c74370592f9`;
  payload SHA-256
  `b6537672d8ac874e7398fa5e022ca031b1cb16ef24e7653c9027307088d8a32f`.
- `/Users/mdot/dataset-runtime/attn_demo_utena_raster_catalog_v3` contains
  1,248 members in a 7,266,147,314-byte payload. Dataset digest
  `fa246234d9e18329a8760489c28a50ac3b64424e9c722f347837f47b9be07724`;
  catalog SHA-256
  `bc2fb27c3796e9d891ddcbe0977e85910ee0c56a4e701fa52f8c155805fbcfa5`;
  payload SHA-256
  `5b0456dba817dda854909449fea517c63879de566f09f5ce476e810b106f0149`.

Complete mechanical verification traversed all 2,400 v3 member ranges. Every
ordinal, byte length, member SHA-256, height, and width equals the corresponding
v2 member, every offset equals the running exclusive prefix, every per-range
hash matches its payload bytes, and both whole-payload hashes match their
descriptors. Public dataset-service range reads and the v3 loader were also
exercised at the first, middle, and last ordinal of each population. All six
decoded float32 tensors exactly equal the prior `uint8 * (1 / 255)` numeric law;
all six retain the explicit RGB lane functional `[0, 1, 2]`.

After verification, the local Animatrix and Utena v2 replica directories were
removed from `/Users/mdot/dataset-runtime` and moved to the local Trash under
their exact `*-superseded-20260902` names. The unchanged raw PNG populations
and both verified v3 payloads remain durable, so no member content was made
unrecoverable. On `ws-2`, the Animatrix v3 catalog and payload were copied and
their complete hashes verified; the public loader then read the first and last
member through the replacement service. That service runs from clean revision
`e6f8ae53` at `/home/user/attn-demo-raster-v3-e6f8ae53`. The superseded v1
replica and old server checkout were moved to
`/home/user/.local/share/Trash/files` under exact `*-superseded-20260902`
names. No v1/v2 raster replica remains active in either runtime location.

Every encoding record declares positive `runtime_scalar_count`, Pillow format
and mode, and the exact interleaved unsigned-byte amplitude law. Below source
integration, `PackedSampledFields`, Haar analysis/synthesis, coefficient
packets, model embedding/unembedding, and losses remain source-neutral and use
per-document live scalar counts. RGB histograms, opponent chroma, and display
receive only fields produced by the explicit source-authored lane-to-RGB
functional; generic sampled-field MSE and spatial metrics consume every live
source lane.

Publisher supersession — the original canonical v3 artifacts above remain
immutable verified evidence and are not republished or renamed. The former
cel-media-only publication program has been deleted. New raster populations
enter through the single explicit arbitrary-native-raster manifest and
`tools/export_immutable_raster_catalog.py` documented in
`docs/dataset-service-and-replica-authority.md`; this changes publication input
authority, not the existing v3 catalog/payload contract or any canonical blob.
