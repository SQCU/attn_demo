# Remaining execution pathologies after publication fixes

Reviewed production revision `cee74d03`, the August 16 snapshot `aa263e62`, August 2 snapshot `fbe1728a`, and relevant intermediate commits. This is a source/history review using existing execution evidence; no new workload or tests were run. The strongest findings concern learned-PDF inference, not the backbone-free uniform text training path.

## 1. Sparse mask construction performs a blocking native conversion on every span

`src/dnn/modules/sparse_packed_attention.py:149–207` constructs already ordered, duplicate-free band rows, with no full-block side population, then unconditionally calls `lower_block_mask_to_csr`. That call precedes attention backend selection.

At the pinned dc-attention revision `a8d33a4a`, `src/dc_attention/sm90_dispatch.py:337–381` copies counts to Python with `.tolist()`, converts indices to int64, loops over query tiles, invokes `torch.unique(sorted=True)` on each row, concatenates the results, and copies Python offsets back to the GPU. The general union/deduplication is redundant for this producer. The count read is an explicit GPU-to-host observation; shape-only checks elsewhere in the function are not themselves GPU synchronizations.

Its object-local cache does not rescue the current caller: `continue_packed_causal_transformer` creates a new BlockMask for every continuation. In August, `SparseMultiLODEncoder._allocate_execution_layout` retained the masks and band operands in the execution layout. The dependency's general lowerer predates the consolidation (`58ac3159`, July 12); repeatedly rebuilding its owner is the relevant lifetime regression, not the existence of that old function.

Existing learned-run stack samples landed inside this per-row `torch.unique`. The R7 capture shows flex-attention, so preparing native CSR eagerly cannot be justified merely by assuming native attention will consume it. Cache/reuse must follow actual geometry changes; arbitrary spans cannot share stale masks.

Recovery: publish ordered CSR with the existing device band producer, retain its storage/geometry ownership, and avoid preparing backend-specific operands before their consumer is selected. Preserve the general dependency lowerer's semantics for other producers rather than replacing it with a band-specific assumption.

## 2. Logical termination does not bound attention work to the live carrier

`src/dnn/modules/packed_causal_transformer.py:490–515` clears the entire workspace, fills all position/document arrays, builds a mask over the full capacity and passes full-capacity states into the backbone. The default capacity is 65,536 rows. `within_terminal` removes padded rows semantically, but the band producer never receives that terminal: pad rows still form a synthetic document with local-band candidates. Q/K/V tensor shapes also expose the full capacity to attention.

Counted linear/FFN operations receive a device terminal, so this is not evidence that every dense FLOP executes on padding. The concrete waste is full-capacity initialization, mask preparation and attention launch extent; attention's actual pad cost needs attributed timing. The learned R7 profile assigns 85.8% of device kernel time to flex-attention, but does not separate useful work, padding and repeated cones.

The exact current staging was introduced by `50199501` (September 3). Its immediate predecessor already used capacity padding, and August also used counted carriers. Therefore padding itself is not a new regression. The defect to investigate is whether the surviving consumer skips slack as effectively as the older counted/native construction, especially with the new repeated-span lifetime.

Recovery: use a block-rounded live view or a counted attention worklist whose launch extent excludes inactive query tiles, while retaining allocator capacity independently. Shrinking document semantics or source populations is not a fix.

## 3. A query tile size caps whole backbone continuations

`src/dnn/modules/task_basis_operations.py:963–977` passes `epsilon_ztc_estimator.query_block_size` as `maximum_requests_per_span`. `src/data/local_causal_cones.py:160–164` clamps the otherwise capacity-derived stop to that request count. The default query block is 128; local attention context is 4,096 and the estimator backbone has eight layers.

`execute_epsilon_ztc_field` then runs a complete deep continuation for every candidate span. Nearby candidate tiles have overlapping exact dependency cones, so this cap can repeatedly embed and run the same context even when a larger union would fit the physical workspace. Each replay also triggers findings 1 and 2. The actual repetition factor depends on document lengths, candidate placement and cone overlap; there is no measured 128× or 1,000× claim here.

This coupling appears in `50199501`. The historical counted execution owners are evidence for separating physical carriers and logical counts, not authority to restore their obsolete field/RVQ algorithms.

Recovery: prepare maximal capacity-fitting shared backbone covers and evaluate bounded query tiles against the corresponding encoded outputs. Keep exact causal dependencies and the query head's tile bounds. Do not simply remove the cap without accommodating that consumer, and do not cache detached training states across parameter updates.

## 4. The schedule materializes every replayed input row before execution

`src/data/local_causal_cones.py:210–280` expands request input/output intervals into owner IDs and local positions, creates all physical positions, expands span IDs, creates composite input/output keys, performs `searchsorted`, and finally copies seven dispatch columns to CPU. Storage scales with the sum of all replayed span inputs/outputs, not just unique document rows or one bounded cover. Thus a bounded model call does not imply a bounded preparation working set.

The current compiler was introduced by `0c75b097` (September 3). The August counted publication owners, for example `counted_epsilon_ztc_route_selected.py`, retain logical counts and publish into allocated outputs; they do not establish a requirement to expand a whole replay schedule. They also use obsolete successor-mask semantics and must not be restored literally.

Recovery: retain compact interval/span boundaries, derive row positions into a reusable per-cover workspace, and avoid building full-population composite join keys where interval arithmetic gives the same mapping. If Python dispatch remains, a compact schedule transfer is distinguishable from per-row transfers; removing one `.tolist()` alone will not eliminate the expanded schedule.

## 5. Learned-PDF preparation still owns a complete value packet

`codec/task_basis_source_operations.py:1065–1140` creates explicit edge domains and input layouts, allocates a packet for all input rows, then copies every complete-value cover into it. `_epsilon_ztc_pdfs` consumes that whole packet. `maximum_rows_per_cover` bounds acquisition chunks and model calls, not total resident coefficient storage. This owner dates to `3ef8702c` (September 3).

This is separate from the selected-value staging removed in the previous task. Uniform text selection bypasses it. Complete analysis and a complete row-aligned PDF are required by the current law; reading the estimator's necessary values is not itself an error. Retaining all coefficient values simultaneously, and staging each cover before copying into that allocation, are the avoidable lifetime questions.

The transcript-backed history in `docs/chirplet-rate-autoembedding-authority-history.md:146–158` records bounded gather/materialize/fold execution of a 20,754,432-row audio document in 317 calls. That historical source also repeated headers, so recover bounded acquisition without restoring repeated document preparation.

Recovery: source-acquire the current exact dependency cover into the estimator workspace, retain compact topology/field outputs and only the reusable value state required by subsequent consumers. Coordinate this with cover coalescing to avoid replacing a memory excess with repeated source reads. Never replace the configured learned PDF with uniform selection.

## Additional host boundaries, with narrower evidence

- `src/data/text_native_coverage_triton.py:389` copies glyph/candidate offsets to CPU during planning. It is an explicit barrier in text preparation, but it was introduced to count once and reuse across acquisition (`bef76c21`), and the current interval projection reuses those counts. It is not a per-cover recount. A fully counted device allocator could remove the boundary; this review has not attributed its share of the text profile.
- `src/data/finite_product_chirplet.py:1404–1458` globally uniques active generator pairs, sorts template ownership, then copies compact template dispatch to CPU. This deserves profiling on motion/pulse-echo/chirplet workloads, but coalescing repeated generator work has a legitimate purpose. Neither the uniform text nor Dragon evidence measures this path, and no direct historical regression is established here.

## Priority and measurement

Fix mask/CSR lifetime and the query-tile/backbone-cover coupling together first; then make live attention extent and cover-local preparation effective. Track unique logical rows versus replayed backbone rows, live versus launched query tiles, mask builds/CSR conversions per document, complete versus peak resident value bytes, and CPU count transfers per physical cover. These distinguish removed work from merely faster implementations of the same waste.

These are additional source-level findings, not a claim that the previous 8–10% text improvement met the remaining target. The old routed-attention family, fixed-channel paths, successor masks and changed policy laws are not valid shortcuts back to the current specification.
