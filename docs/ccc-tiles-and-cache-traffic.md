# CCC as maps on resident tiles

The target operation consumes the changes and enclosure relation revealed in one release. It emits canonical CCC bytes and optionally their dictionary spelling. The inverse recovers the observations. The storage hierarchy, work distribution and completion order are parameters of an implementation. None can change the extent, the retained sites, an ID or a disclosure boundary.

## The assignment

```ocaml
type release = { frontier : closure_dag
               ; inherited : bindings
               ; present : sparse_updates
               ; clocks : exact_clocks }
type packet = { role : metadata | support | values
              ; scope : closure
              ; ordinal : rank
              ; payload : bytes }

encode env release =
  let admitted = close_prerequisites release.frontier in
  let updates = changed_only env release.present in
  let bands = map_owned lift_delta updates in
  let terms = map_owned (project release.clocks) (group_by_support bands) in
  let runs = reduce_ordered union_edges (map_owned residual_run terms) in
  let roles = scan_scatter (order admitted) (describe env runs) in
  let wire = concatenate roles in
  let ids = spell_each_disclosure vocabulary roles in
  (commit env admitted runs, wire, ids)

decode env ids =
  let roles = parse_incrementally env (expand vocabulary ids) in
  let terms = bind_in_order roles.metadata roles.support roles.values in
  let changes = map_owned inverse_project terms in
  (commit_replayed env roles, inverse_lift changes)
```

* For ordinary byte sources, the supplied parser has already identified the enclosing scopes. Raw byte runs can be values without a spectral transformation. The transform above is the field specialization. Original transport bytes and a field with a clock are different source observations.
* A site absent under the inherited environment contributes no value symbol. An explicit nonzero can have a **zero digit**. For signed nonzero integers `-1` has that spelling. Never identify support by testing the digit bytes.
* Support precedes the values it licenses. A value never determines a previous support bit. A carry is a later child. A cut admits the prerequisite closure and preserves the spelling of sealed roles. A selection of disjoint closures needs the support of the retained view recomputed. A byte slice alone need not implement that selection.
* Process the released portion of the product in increasing joint depth `max(space_depth, time_depth)`. Within each joint depth the field profile uses appearance, then motion, then declared temporal support, channel and spatial rank. Within a release the number of observations and the number of nonzero terms vary independently. For online data, freeze committed releases and repeat on the newly available frontier. The offline fit may span a longer time support. Equality is conditional on the same declared releases.
* The dictionary sees **every** physical role, including sparsity metadata. No attention mechanism, learned codebook or address side channel participates in this mapping. The full input has an exact inverse in its declared domain. On arbitrary actions the general reader retains literal material when a local claim loses its authority. The field inverse operates on the valid field observation.

## What a tile means

A logical tile is a restriction of a function to an index set with an input map, an output map, an active domain and an explicit combine law. The physical implementation gives a tile a destination and a lifetime. An array of 64 sites is already too wide to assume every accumulator fits in registers.

```ocaml
type block_spec = { shape : int_vector
                  ; block_index : program_id -> int_vector }
type tile a = { spec : block_spec
              ; address : page_table -> index -> address
              ; valid : index -> bool
              ; read : address -> a }

(* Blocked Pallas convention, elementwise operations on index vectors *)
view p spec i = spec.block_index p * spec.shape + i

launch grid kernel =
  parallel_for p in grid:
    x = input_views p
    y = exclusive_output_view p
    kernel x y

(* Linalg-style maps for one contraction *)
maps (support, pivot, lane, tick) =
  ( X[support,tick,lane], W[pivot,tick], Y[support,pivot,lane] )
iterators = [parallel, parallel, parallel, reduction]
Y[s,p,l] = reduce_exact_add (map (fun t -> X[s,t,l] * W[p,t]) (active p))
```

[JAX Pallas BlockSpec](https://docs.jax.dev/en/latest/pallas/grid_blockspec.html) supplies the blocked view and program grid. The example above uses its ordinary blocked convention. A sparse worklist maps program numbers to occupied supports before applying the local indexing map. [MLIR Linalg](https://mlir.llvm.org/docs/Dialects/Linalg/) specifies iteration and operand maps. [MLIR Vector](https://mlir.llvm.org/docs/Dialects/Vector/) expresses masked transfers and vector contractions. [MLIR bufferization](https://mlir.llvm.org/docs/Bufferization/) explains the destination and last-reader constraint on reuse. [Triton’s grouped launch example](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) illustrates ordering independent work to reuse resident inputs.

The lowering here is native C++. Those systems supply scheduling vocabulary. They do not by themselves guarantee register allocation. The identities below demand inspection of physical loads and spills. A software page is 4,096 bytes, 32 lines. On the measured machines a VM page is 16,384 bytes. One software page identifier is meaningful only inside its table.

```ocaml
address pool ref byte =
  let a = ref.offset + byte in
  pool.base[ref.page + (a >> 12)] + (a land 4095)

line a = a >> 7
byte_in_line a = a land 127
load_tile mask ref = vector.transfer_read ref mask
store_tile mask ref v = vector.transfer_write v ref mask

map_owned f jobs =
  sizes = map shape_or_count jobs
  dest = exclusive_scan (+) sizes
  parallel_for j in jobs:
    f (borrow inputs[j]) (own pages[dest[j] .. dest[j]+sizes[j]])
  retire_after_last_reader inputs
```

If sizes depend on data, a producer can append to its own pages and export the actual count for the scan. A second evaluation of a pure producer is another option. Charge either staging traffic or recomputation. Speculative over-allocation of address space does not authorize writing zeroes across the upper bound.

## Where the SRAM sits

All twelve [node observations](../cmux-assets/main/closure-atlas/ccc/tile-traffic/nodes.tsv) agree. Per-level `sysctl` counts describe members of that performance level. The reciprocal `sharesl2` values, two logical cluster IDs, and six members of each cluster establish the shared groups. The two 20 MiB entries name the same capacity. [Apple documents the queries](https://developer.apple.com/documentation/kernel/1387446-sysctlbyname/determining_system_capabilities) and [the chip configuration](https://support.apple.com/en-gb/128108).

| Core kind | Cores per node | L1D per core | L1I per core | L1D lines | Shared L2 |
|---|---:|---:|---:|---:|---|
| Super | 2 | 128 KiB | 192 KiB | 1,024 | 20 MiB across both Super and all four Performance |
| Performance | 4 | 64 KiB | 128 KiB | 512 | Same 20 MiB, 163,840 lines in that cluster |
| Efficiency | 6 | 96 KiB | 160 KiB | 768 | 8 MiB across six, 65,536 lines in that cluster |

Each chip reports 1,088 KiB of private L1 data caches, 1,856 KiB of L1 instruction caches and 28 MiB of shared L2. Across twelve nodes there are 144 CPU cores and 24 distinct L2 sharing groups. A worker cannot borrow another node's L2 through a page table. These are the reported CPU cache levels. They do not inventory every SRAM array on a chip. L1 and L2 are both SRAM. Reads below mean bytes moving toward registers. Writes travel toward memory. [AArch64 NEON exposes 32 128-bit vector registers](https://developer.arm.com/community/arm-community-blogs/b/operating-systems-blog/posts/arm-neon-programming-quick-reference), 512 architectural bytes per executing context before temporaries and the calling convention.
