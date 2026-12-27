# CCC as maps on resident tiles

This page records the earlier schedule and its measurements. See [the current tile program](ccc-end-to-end-tile-program.md) for the implementation of the [verbatim assignment](ccc-tile-assignment-verbatim.md).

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


## One tile algebra for the CPU and GPU

The same indices and address maps define both. A first coordinate `s` names 64 contiguous ranks in a single band and channel. `p` is a pivot clock, `l` is a rank in the word, `k` is a contributing tick. A panel groups four ready pivots and sixteen contributing ticks. Neither the extent of a release nor its coefficient support is bounded by 16. Forward rows read the original changes. A reverse pivot reads the already reconstructed inputs at strictly finer depths. A reverse launch can group only ready pivots. Strictly increasing rank orders output, independent of scheduling.

```ocaml
tile      = [S=1, P=4, L=64, K=16]
parallel  = [S, P, L]
reduction = [K]
grid      = occupied (support_word, ready_pivot_group)
X(s,p,l,k) = samples[s,k,l]
W(s,p,l,k) = weights[p,k]
M(s,p,l,k) = test_bit(live[s,k],l) && uses[p,k]
Y(s,p,l,k) = output[s,p,l]

map_tile (s, p0) in grid:
  A[P,L] = distributed_register_tile(0)
  for k0 in active_tiles(K):
    x[K,L], w[P,K], m = read_view(s,p0,k0)
    pipeline:
      prefetch_next_view()
      parallel_for p,l:
        A[p,l] += reduce_add(k, if m[p,l,k] then w[p,k]*x[k,l] else 0)
  V[P,L] = own[P,L] + direction * arithmetic_shift_right(A + 2^31,32)
  B[P] = pack_bits(l, V != 0)
  emit_in_rank_order(B, compress(l, V, B))
```

`M` is a predicate. A missing word incurs no load of its values. In a present word a vector load may include inactive lanes. They must be masked or defined locally. The virtual contraction never licenses a dense mask tensor or one token per clock. The own term is outside the contraction, and rounding is once per complete pivot after summing all K panels. The two directions use +1 and −1 respectively.

### Register schedule

```ocaml
cpu_schedule:
  strip L by 16
  tile P by available_independent_pivots
  for each live (s,p,l0):
    z[8] = splat_f64x2(0)
    t = first_contributing_address(s,p,l0)
    while present(t):
      next_addr, next_mask = load_integer_descriptor(t.next)
      q = exact_f64(load_i64(t.weight))
      x = load_4_vectors_i32(t.data + l0)
      parallel_for i in 0..7:
        z[i] = fma(widen_i32_to_f64(pair(x,i)), q, z[i])
      t = select_live(next_addr,next_mask)
    v = own16 + direction * round_shift_right(exact_i64(z),32)
    emit_local(l0, nonzero(v), compact(v))

gpu_schedule:
  bind grid -> threadgroups
  bind P -> 4 cooperating SIMD groups
  bind L -> lane, lane+32
  bind A[p,{lane,lane+32}] -> private register accumulators
  bind stage -> two shared pages
  distribute the reads of the next page across 128 threads
  wait_ready(current_generation)
  contract the same masked tile above
  release_after_last_reader(current_generation)
  ballot two sets of 32 bits, assign offsets by popcount
```

One pivot strip holds eight 128-bit sums, four input registers and conversion temporaries. Two pivot strips hold 16 sum registers. The logical `A` consumes 2,048 bytes in total at 64 bits per sum. It is distributed across registers in space or strip-mined in time. The GPU binding assumes [threadExecutionWidth](https://developer.apple.com/documentation/metal/mtlcomputepipelinestate/threadexecutionwidth) returns 32 and a threadgroup of 128 is legal. This is a schedule for the same algebra. It makes no claim that a CPU cache is Metal threadgroup memory, or that CUDA warp-group instructions exist on the M6.

Within each iteration the mask, address and next load have no dependence on the active accumulator. Schedule those chains together. [Apple describes multiple ALU pipelines and latency hiding](https://developer.apple.com/videos/play/tech-talks/111375/). Whether two specific operations issue in the same cycle depends on the implementation, available issue resources, operand availability and contention. Integer SIMD and floating-point SIMD may compete for execution resources. Static instructions establish independence. They cannot measure co-issue.

### Where mixed arithmetic is exact

For a Q32 row, compute `B = sum_t |weight[t]| max_l |sample[t,l]|` using wide integers. For `B <= 2^53`, every contributing product and every partial sum is an exactly representable integer in binary64. A tap with nonzero integer input in this bound has an exactly representable weight. The sum converts to signed i64 exactly and the integer rounding bias fits. Wider rows have the same reduction law in wide integers. The measured long field has maximum absolute row sum 136,880,051,519 in Q32 units. Even a maximum sample magnitude of 2,040 would give 279,235,305,098,760, below 2^48.

A machine with FP32 arithmetic can split each unsigned weight magnitude into base-256 digits. Accumulate each of the digit planes for 16 ticks, incorporating the weight sign. For the stated sample bound each partial absolute sum is at most `16 × 255 × 2040 = 8,323,200 < 2^24`. Convert these exact plane sums to signed integers, recombine them with shifts in a sufficiently wide accumulator, sum **across** panels and round once. For larger samples use smaller digits or a wider integer path. Charge the additional operations and live registers. This gives one exact lowering even when binary64 is unavailable. It is a scheduling option, without a measured GPU speed claim.

The related [OCP MX specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/#page=10) has an E2M1 alphabet whose magnitudes doubled are {0,1,2,3,4,6,8,12}. A block dot of unscaled elements can use int8 inputs, a wider integer dot and a factor of 1/4. Restore the two scales for each block before combining blocks. This exact representation identity does not make a bit scan, pointer gather, arbitrary float, or carry chain a cheap floating operation. The dictionary DP uses counts and signed integer weights. It has no floating-point reduction.

## Linked instructions and L2 scheduling

The [linked ARM64 listing](../cmux-assets/main/closure-atlas/ccc/tile-traffic/linked-6358074c/forward.arm64) is the actual M6 `hsmotion` executable built at `6358074c`. [Build identity](../cmux-assets/main/closure-atlas/ccc/tile-traffic/linked-6358074c/image.txt) includes the compiler and digest solely to identify the executable. The native code is AArch64 in a Mach-O text section. [NVIDIA SASS](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html) supplies an analogy for displaying encoded instructions. The relevant fields here are address, four little-endian bytes, mnemonic, operands, dependencies and memory target. No GPU scheduler bits appear in the image.

| PC in that image | Machine bytes | Decoded operation | Effect |
|---|---|---|---|
| 100028700 | 88 3e 00 91 | `add x8,x20,#15` | Ceiling division, first half |
| 100028704 | 17 fd 44 d3 | `lsr x23,x8,#4` | 16,716 supports become 1,045 batches |
| 100028710 | 18 31 97 9a | `csel x24,x8,x23,lo` | Smaller of lane count and batch count |
| 10002e810 | e0 03 15 aa | `mov x0,x21` | Callback count |
| 10002e814 | ab 8c 02 94 | `bl dispatch_apply_f` | Submit the ranges |
| 10002f6f4 | 09 01 29 f8 | `ldadd x9,x9,[x8]` | Initial atomic work claim |
| 10002f71c | 29 01 35 f8 | `ldadd x21,x9,[x9]` | Repeated atomic claim |
| 10002f78c | 6f fc ff 97 | `bl Projection::apply` | Project one support |
| 10002ec84 | 2b 01 00 94 | `bl Projection::reduce<false,double>` | Bounded forward row |
| 10002f254 | 7b 1b 03 9b | `madd x27,x27,x3,x6` | Tap address |
| 10002f264 | df 03 16 ea | `tst x30,x22` | Intersect active lanes |
| 10002f27c | 92 6b 7e fc | `ldr d18,[x28,x30]` | Two signed samples in 8 bytes |
| 10002f280 | 52 a6 20 0f | `sshll.2d v18,v18,#0` | Sign extend |
| 10002f284 | 52 da 61 4e | `scvtf.2d v18,v18` | Exact conversion |
| 10002f288 | 42 12 d4 4f | `fmla.2d v2,v18,v20[0]` | Two of sixteen products |
| 10002f318 | e2 4b 00 ad | `stp q2,q18,[sp]` | First 32 bytes of staged sums |
| 10002f350 | 82 79 73 fc | `ldr d2,[x12,x19,lsl #3]` | Reload a selected sum |

There are eight vector FMAs per contributing 16-lane tap. The accumulator stays in vector registers across the loop back edge. In this revision the compiler stages the 128-byte array on entry and exit because the subsequent consumer dynamically indexes it. The four initial `stp`, four `ldp` and four final `stp` account for 384 stack operand bytes for a nonempty strip with taps, plus eight bytes per selected lane. Reuse of the stack lines means these operand bytes cannot be equated to DRAM bytes.

```sh
sh tools/closure_atlas/tile_lowering.sh /path/to/6358074c/hsmotion listing 10002f26c 10002f310
```

Use the optional PCs only with the matching linked executable. Without PCs the script lists the current forward routines. It enables LSE decoding explicitly. Otherwise the two atomic instructions can appear as data words. The [42-instruction slice](../cmux-assets/main/closure-atlas/ccc/tile-traffic/linked-6358074c/window.arm64) is a straight-line region between branches. Reassembling its [mnemonics](../cmux-assets/main/closure-atlas/ccc/tile-traffic/linked-6358074c/window.s) with the Clang integrated assembler, then disassembling the relocatable object, produced [42 matching words](../cmux-assets/main/closure-atlas/ccc/tile-traffic/linked-6358074c/words.tsv). This covers the unmodified slice only.

### Pseudocode for a tile-aware disassembler and reassembler

Use a real instruction decoder and object writer, for example [LLVM's disassembler](https://llvm.org/docs/CommandGuide/llvm-objdump.html) and [MC](https://llvm.org/docs/CommandGuide/llvm-mc.html). Treat PC-relative addresses, memory dependencies, the ABI and the compiler's ownership map as inputs. The machine code alone does not identify a future sparse tap or the lifetime of a page.

```ocaml
type access = Read | Write | Read_modify_write | Hint
type ref = (page_owner, generation, offset, width, access)
type insn = (pc, raw_word, opcode, operands, uses, defs, effects, relocations)

disassemble image symbol =
  let region = mach_o_text_range(image, symbol) in
  let code = map (fun (pc,word) ->
      let op = decode_A64(pc, word, features=[neon,lse]) in
      (pc, word, op.kind, op.operands,
       reads_including_flags_and_old_dest(op), writes_including_flags(op),
       effects_including_base_writeback(op), fixups_at(image,pc))) region in
  split_at_targets_and_fallthrough code

annotate view block =
  for insn in block:
    addr = resolve_if_known(view.index_map, insn)
    lines = intersecting_lines(addr, insn.width, 128)
    emit(insn.pc, insn.raw_word, insn.opcode, insn.operands,
         insn.uses, insn.defs, view.owner, lines, last_reader(lines))

reassemble view cfg leadLines =
  for block in cfg:
    dag = precedence(block, RAW, WAR, WAW, NZCV, aliases, atomics,
                     exceptions, page_lifetimes, calls, unknown_effects)
    for (addr,first,last) in known_line_lifetimes(view,block):
      if addr.proven_live && distinct_new_line(addr):
        at = earlier_ready_point(first,leadLines)
        if in_live_interval(at,addr) && within_L2_budget(view,at):
          insert_hint(dag,at,PRFM(PLDL2KEEP,addr))
    while nonempty(dag):
      r = ready(dag)
      choose r by critical_path, live_register_limit, next_addresses,
                  independent_loads, vector_multiply_add, integer_pack
      issue_symbolic_instruction_and_release_inputs()
    emit_labels_and_fixups(block)
  assemble_relocatable_object()
  link_normally_with_unwind_information()
  disassemble_linked_result()
  report(register_lifetimes, stack_accesses, estimated_lines, observed_cycles)
```

Independent addresses may be computed early. Preserve ordering of possible aliases, flag consumers and floating accumulator updates. An A64 `fmla` reads its previous destination. The rescheduler cannot treat `v2` as a fresh output. For the observed linked list, prefetching the next data row depends on loading the descriptor that identifies it. Converting that list into a contiguous panel of descriptors has more leverage than a hint for an unresolved address. Use an already proved resident block and valid next offset. The sign and direction of the stride matter at a sparse boundary.

A possible lead estimate is `ceil(miss_latency_cycles × consumed_lines_per_cycle)`, capped by the number of known future live lines and the remaining footprint. Measure latency and consumption separately. [Arm PRFM](https://www.scs.stanford.edu/~zyedidia/arm64/prfm_imm.html) encodes target level and keep/stream hints. The processor controls their effect. Neither the reassembler nor GCD can reserve cache ways, pin a line, or guarantee simultaneous issue. The script above actually performs the disassembly and unmodified reassembly. The scheduling pass here is pseudocode.
