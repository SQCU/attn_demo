# Further execution bloat against four- and six-week history

Current source: `4f697e29`, with execution evidence retained through `0250ee96`.
Historical snapshots use explicit local end-of-day cutoffs:

- Four weeks: `aa263e621f2c443781f426dcde45ab1427ce9e99`, August 16, 23:55 PDT.
- Six weeks: `fbe1728a4ada350531666249c7cc6a8311b0ce64`, August 2, 15:24 PDT.

The strongest direct comparison is the four-week sparse coefficient path.
The six-week tree predates those sparse text modules and still has the older
packed raster Haar construction; absence there alone does not establish a
regression. Renames, source-tree size, generalized geometry, exact policy laws,
and new source coverage are not themselves evidence of wasted work.

## 1. Three full row reconstructions during one Haar closure

Current `src/data/haar_coefficient_source.py`:

- `_haar_closure` at line 1049 calls `unrank_haar_rows` for seeds.
- `_coalesce_haar_paths` at line 951 calls it again for seeds plus ancestors.
- `_haar_closure` calls it a third time for coalesced rows.

`unrank_haar_rows` at line 843 reconstructs plane/block global ends, performs
searches and multiple field gathers, allocates four-column addresses, computes
root positions, gathers valid counts, and builds document offsets with
bincount/prefix sums. The seed consumer needs addresses and stages; the
coalescing consumer needs ordering keys. Neither consumes the complete product.
The seed global-position expression is also recomputed as storage positions
inside the same invocation.

The closure additionally materializes descendant addresses once for every
ancestor via `seed_rows.addresses.index_select(0, ancestor_owners)`. This repeats
four address lanes before immediately reducing them to ancestor positions.

Provenance: unranking owner introduced by `3ef8702c` on September 3; the current
closure/coalescing owner by `55419a2f` that day. The August 16 construction in
`src/data/sparse_haar_functional.py` instead emits sparse point/region
contributions and publishes counted keyed rows. It does not contain this
three-pass full-product unranking chain.

Recover the fused scalar/key projection and retain its result through closure;
publish the full row product once after selection. Exact current ordering and
ancestor semantics must survive. This is active in the uniform text run.

## 2. One retained mask is compacted separately for every field

`select_compact_haar_task_basis_layout` at line 1140 applies `[retained]`
separately to document IDs, addresses, root positions, stages, complete
positions, valid counts, and storage positions: seven boolean gathers from the
same mask. The shared budget reduction in `src/data/basis_rejection.py:1314`
adds six boolean gathers for floor, activation, and accepted-slot relations.
These repeatedly inspect masks and form variable-sized intermediates.

The budget owner dates to `1dc24581` (September 2); the Haar field compactions
to `55419a2f` (September 3). At the four-week snapshot, sparse publication used
device logical counts and preallocated output operands in
`_finalize_sparse_ztc_rows_kernel` and the token-publication kernels.

Produce one retained-position/count relation and publish all surviving fields
together. Fuse the scalar budget accumulation against its masks instead of
materializing masked owner/cost arrays. The 13 source-level gathers are not a
claim of exactly 13 host synchronizations: the retained API summary does not
attribute individual waits to Python callers. This path is active in the
uniform text run.

## 3. Packet publication rebuilds already-known ownership

`src/data/model_tensor_packets.py:334`, `allocate_basis_autoembedding_packet`,
creates row-size and base tensors, concatenates offsets, expands document bases,
then derives row document IDs again with `packed_owner_ids(document_offsets)`.
The input row products already contain document IDs. It also concatenates
stages, valid counts, and population foreign keys into separate temporaries.
This machinery runs even when there is one source group.

Introduced by `1f111184` (September 2). The August 16 counterpart,
`src/data/sparse_multilod.py::prepare_sparse_coefficient_tokens`, takes a
caller-owned workspace. `_prepare_sparse_coefficient_token_rows_kernel` reads
each row's document/scale/ordinal once and writes the final routing and scale
operands together. Recover that allocation/publication lifetime with the
current population law and ragged packet schema, not its obsolete scale-only
normalization or metadata format.

## 4. The final value destination is allocated, then bypassed

`codec/task_basis_source_operations.py:561` receives the final packet
destination, but asks each source interval to return newly materialized values
and copies those values into the destination. For text,
`src/data/text_requested_haar.py::materialize_requested_text_haar_values`
allocates a float64 accumulator and a float32 selected-values tensor, copies
the former into the latter, and the caller copies the latter again.

The accumulator supports exact current accumulation; the extra float32 staging
buffer and copy are not necessary when the final destination already exists.
Carry its view/stride through the single acquisition owner and cast the
accumulator directly into the final packet. The interval path also constructs
a full-group offsets product in
`src/data/basis_rows.py:232` before the Haar request discards that field.
That slice owner dates to `69590caa` (September 2).

The four-week workspace publication above demonstrates direct output ownership.
This remains active waste after the just-completed operand-reuse changes.

## 5. Dense PDF inspection has acquired extra full-population relations

`src/data/basis_rejection.py:1119`, `_dense_race_prefix`, materializes complete
document owners, global/local positions, repeated source identities, uniforms,
and arrival keys alongside the complete PDF. It creates `weights.gt(0)` twice.
Introduced by `50199501` (September 3).

Reading every mass of an arbitrary dense PDF is necessary; storing all those
derived complete-population relations separately is not. A streaming bounded
race can derive owner/identity/random operands in registers and retain only
the required prefix. This is a current-tree opportunity for dense PDF callers,
not an explanation for the uniform text profile: its dispatch uses the compact
uniform race and bypasses this function. Historical policy laws differed;
the old code is evidence for counted execution, not a replacement policy.

## Scope of the findings

Items 1–4 identify concrete redundant operations on the live text preparation
path. They explain why faster individual source kernels have not eliminated
the surrounding preparation cost, but their separate end-to-end gains have
not yet been measured. The generic vectorized gather in the CUDA profile still
has no established caller attribution; none of these findings assigns its
entire duration by inference.

The prior operand-reuse implementation and all three checkpoints are committed.
Its temporary runtime was removed after local evidence collection. See
[execution evidence](2026-09-13-text-reuse-evidence.md) for the measured 42.4x
Morton-kernel gain and the much smaller end-to-end change.
