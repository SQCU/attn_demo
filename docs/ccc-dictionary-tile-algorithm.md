# CCC bytes to dictionary indices

## Which function

[ccctok](../src/data/ccctok.h) maps a source and its declared enclosures to bytes. A support word selects occupied sites, so the value section has an already determined set of addresses. [clodtok](../src/data/clodtok.h) partitions the resulting bytes into dictionary entries. The following analysis concerns the second operation. In particular a dictionary entry cannot retroactively add a site to the first operation.

The argument below starts **after** any declared reversible text marking. Let $B$ be the logical concatenation of the prepared byte views. A byte address in $B$ is a logical index. The backing addresses need not be adjacent. Let $C$ contain the endpoints of all permitted dictionary intervals, including the two outer endpoints. Two adjacent buffers can be parts of one interval. A header ending and a support starting in one buffer still give two intervals. Every positive-width role, including support, participates.

~~~ocaml
type span = { address : ptr uint8; length : usize }
type book = {
  bytes   : readonly span;
  offsets : readonly array uint32;    (* V + 1 pool offsets *)
  score   : readonly array int64;     (* V integer weights *)
  numeric : readonly array bool;
  method  : Literal | PathPieceL | MinGram | Marked | MarkedCaps
}

spell : readonly array span -> readonly array usize -> book
     -> workspace -> mutable_slice uint16 -> usize
~~~

If $N=|B|$, the destination can hold $N$ indices because entries 0 through 255 are the one-byte strings. The result is a count $K$ and the first $K$ elements of that destination. A segmented consumer can instead take disjoint $(\text{first index},\text{span of uint16})$ pairs. Grouping those pairs by rank gives the same sequence. Optional scope output is the CCC state available **before** the first byte of the corresponding entry. Scope keys have no part in choosing a segmentation.

For the reverse operation, range $[D.\mathrm{offsets}[v],D.\mathrm{offsets}[v+1])$ locates each entry's bytes. An exclusive sum of the range lengths places the strings at their final byte offsets. In ordinary byte intervals that yields $B$ directly. Marked text subsequently requires the inverse marking rule. The CCC reader establishes which rule applies from prefix evidence. Arbitrary corrupt indices are outside the canonical image of this function. The total reader accounts for them separately and preserves their literal little-endian expansion.

## The canonical function

For a legal interval $[a,b)$ take a vertex at every boundary $i\in[a,b]$. A dictionary string $D[v]$ which equals $B[i:j]$ gives an edge $(i,j,v)$ if $j\le b$. There is always an edge of length one. This graph is a definition. The implementation needs no edge list.

$$
F(b)=(0,0),\qquad
F(i)=\min_{(i,j,v)}^{\rm lex}
\left((1,-s_v)+F(j)\right).
$$

Here $s_v$ is the integer weight installed from CCV1. The primary objective is minimum entry count. Among those coverings, maximize total weight. Candidate lengths are examined shortest first. On an exact tie the longer entry replaces the incumbent except when the marked method gives that candidate its numeric tie exception. PathPiece-L uses the reversed interval and reversed dictionary with zero secondary score, then reverses the indices, giving longest-last precedence. Literal mode admits just the byte edges. Physical tiling, grouping, scheduling and output shape are absent from this definition.

Define the gain of an edge relative to its exact literal expansion by

$$
g(i,j,v)=\left(j-i-1,\ s_v-\sum_{r=i}^{j-1}s_{B[r]}\right).
$$

For PathPiece-L the second component is zero. On any covering of fixed endpoints the gains telescope to $(b-a-K,\sum s_v-\sum s_{B[r]})$. Maximizing the sum gives precisely the recurrence above. Every literal has gain $(0,0)$. Consequently a stretch with no selected compound is represented by the unchanged suffix state and the borrowed input. An offset inside a compound can still be an alternative entrance for an earlier tile. Discarding such alternatives before the entrance is known can change the optimum.

For example, if the only additional entry is $D[256]=[128,1]$, the input $[4,128,1,9]$ inside one interval yields $[4,256,9]$. A physical page break after 128 leaves that answer unchanged. A declared cut there yields $[4,128,1,9]$. No identifier for a missing coefficient appears in either answer.

## Earlier implementations

At `50728a7b`, the ordered field product had already replaced per-channel traversal of the same producer words with compact channel spans. The dictionary still used four bytes of temporary storage per **candidate start** in a local reduction. The two uint16 fields were the index and byte length of the best first edge at that start. For every literal byte $x$ this was $(x,1)$. Following the lengths from the actual entrance skipped covered starts. For a length-$n$ interval without ambiguous seams, the local reductions populated $4n$ bytes cumulatively. Concurrent scratch was bounded by tile size times concurrency. This quantity measures logical stores. A cache can satisfy them without a DRAM transfer.

The cost state was a circular array with one byte of auxiliary indexing per ring slot. A physical seam could require several possible entrance or exit positions. The implementation retained local paths for ambiguous entrances, gathered crossed page fragments into temporary input and first produced segmented uint16 arrays. A contiguous result required another traversal and copy. A page arena with a pre-existing virtual mapping still reserves subranges. It does not by itself establish a no-allocation or no-copy interface.

A subsequent unexecuted draft kept only compound entries in the recurrence but reserved one 16-byte structure per candidate byte on arm64. That was still $16n$ bytes of addressable scratch for a length-$n$ local solve. Lowering the number of populated entries and lowering the required capacity are separate changes.

## Historical two-scan formulation at 21b5d4b1

Let $L$ be maximum entry length. A tile beginning at $a$ can be entered at $a+u$ if the preceding entry crosses $a$ by $u$ bytes. Likewise it can leave at $b+v$. Choose physical widths large enough that a word cannot jump an entire internal tile. A final short tile may be completely covered by an earlier entry. Only starts in $[a,b)$ belong to this tile. A tile reads through the necessary overlap, bounded by the declared role. The first and last ports of a role are both zero.

Define $T[u,v]$ as the best sum of edge gains for that entrance and exit. Use an unreachable sentinel for impossible pairs. A common scalar may be dropped from all costs with the same endpoints. For adjacent tiles the product is

$$
(T_A T_B)[u,w]=\max_v^{\rm lex}(T_A[u,v]+T_B[v,w]).
$$

Splitting a path at its actual crossing proves the identity. The score selector alone need not distinguish equal paths. After computing right-context costs, the local recurrence with its specified tie rule selects the exact first edges. The resulting map $R[u]=(v,k)$ gives the exit and number of entries starting here. Composition of two such maps follows the exit and adds counts. Those products are associative. Neither the semiring nor the prefix operation requires a global byte-by-byte walk.

~~~ocaml
spell spans cuts dictionary workspace destination =
  for_each_interval_in_parallel cuts (fun interval ->
    let t = tile_views spans interval in
    let costs = parallel_map (transfer dictionary) t in
    let suffix = exclusive_scan_right max_plus costs in
    let routes = parallel_map2 (entry_counts dictionary) t suffix in
    let offsets = exclusive_scan_left compose_exit_and_count routes in
    publish_interval_size (apply_all routes 0)
    for_each_ready_tile (fun i ->
      let entry, local = offsets[i] 0 in
      let base = interval_base interval + local in
      emit_cover t[i] dictionary suffix[i] entry destination base))
~~~

The machine supplies the dictionary, reusable execution storage and output capacity before the call. The logical arrays in the pseudocode denote views into that storage. Input access follows borrowed slices across physical boundaries. A literal run widens directly from the original octets into the final uint16 range. A compound contributes one uint16. A contiguous destination requires its exact offset first. One can retain the local winning compounds until that offset is available or recompute them using the bounded worker scratch. Recomputing trades another local reduction for removing the document-length path table. An output which remains segmented can publish the final ranges without requiring their physical addresses to follow logical order.

No allocation in this formulation means no allocation request from the operating system or heap during the call with sufficient prebound storage. No copy means no duplicate source buffer or intermediate index array between the borrowed input and the final destination. A materialized uint16 array occupies $2K$ bytes regardless of its entropy. The term does not imply zero stores, zero workspace, zero page faults, or that every byte input admits irrevocable online optimal segmentation before its interval is complete.

## Cost of the historical two-scan formulation

Use $P$ concurrent workers, nominal tile width $B_t$, $T$ actual nonempty tiles across the declared intervals, $q\le L$ largest seam port count, $R$ borrowed input fragments, $H$ trial boundary positions per edge and $d\le256$ maximum child list length. Let $M$ denote starts with a matching initial pair and $A$ starts where a compound wins the local recurrence. $A$ can exceed the number of compounds in the final path. Count each logical byte only once in $N$, excluding halos. Very short intervals add to $T$.

| Quantity | Bound and meaning |
|---|---|
| Immutable dictionary | $O(\sum_v \lvert D[v]\rvert+V+65536G)$ bytes with $G$ cache groups and one pair table per group. A 16-bit pair table takes 131,072 bytes per group. |
| Single local reduction | $O(N+MdL)$ aggregated over disjoint tiles for one pass, with $O(L)$ live suffix states per worker. Following an ordered list of winning starts for matches in increasing length costs at most $O(L)$ additional visits per matching start. |
| Boundary search | $O(THdL^2)$ with the direct bounded search over the previous $L-1$ starts at each candidate cut. |
| Transfers and offsets | At most $q$ reductions for transfer columns and one local resolution per tile. Matrix products cost $O(Tq^3)$ work, exit-count products $O(Tq)$. One-port seams remove the matrix search. |
| Path and output | $O(A+K)$ for traversing compound starts and emitting literal gaps and compounds, plus traversal of borrowed spans. $K$ indices occupy exactly $2K$ bytes. |
| Execution storage | $O(Tq^2+Tq+R)$ for summary tables and addresses, plus $O(P(B_t+L))$ worst-case scratch when paths are recomputed. Retaining local paths instead adds up to $O(A)$ live records, or $O(N)$ with dense path storage. |
| Floating-point operations | Zero in matching, integer scoring, scans and index emission. No training or neural-network operations enter this function. |
| Inverse dictionary expansion | $O(K+N)$ work, $O(T)$ tile totals and $N$ output bytes for the prepared string. CCC interpretation and text unmarking have separate costs. |

With fixed dictionary and fixed physical parameters these work bounds are linear in the represented input plus output. The algebraic depth of each balanced scan is $O(\log T)$ products. Actual implementation span must also include bounded local work, scheduling, building directories, retiring tables, walking any linked spans and any serial work at the caller. Parallel time is bounded below by both work divided by $P$ and the longest dependency chain. No cache bandwidth or wall time follows from big O alone.

For the complete field program also count source syntax, painted runs and affected sites, changed spatial quads, occupied temporal coefficient incidences, emitted support words, encoded digits and carries. These quantities can all differ. If $I$ is the count of four-channel changes incident on pivots and $F$ and $J$ are executed scalar products in the CPU binary64 and Metal signed integer projections, the contraction counts are $2F$ floating operations and $2J$ integer arithmetic operations, with $F+J=4I$ when no wide CPU path is used. This excludes filter setup, spatial lifting, ranking, lookup, data movement and device overhead. The number of nonzero products can be smaller. Bandwidth at the controller requires an actual device counter. Dividing $2K$ by elapsed time measures the rate of useful output.

## Current product

[The replacement pseudocode, deletion inventory and proof](ccc-sequence-tile-replacement.md) supersede the two scans above. The input and coverage objective stay the same. [clodtok_tiles.h](../src/data/clodtok_tiles.h) carries integer costs, split points and counts in one tree. The second traversal uses borrowed bytes, worker-local start masks and a destination supplied at the root. [tile.h](../src/data/tile.h) also supplies the adjacent reduction and descent to the CCC placement writer.

On the [shared router](../src/data/tile_router.h) the work item contains a list of ready intervals. The [AIR lowering](../src/data/air/dictionary.h) locates an interval by an end-mask rank, subtracts its origin and reads the interval's own byte length, parts, offsets and dictionary. The byte-position map and the leaf-position map have independent origins. The inverse uses the same representation for positions in the index stream and groups of 32 length sums. A new interval can change the physical offsets of other intervals in the submission. All local positions and allowed matches stay fixed.

The [cover projection](../src/data/air/cover.h) finds edges by trie lookup at all byte starts. It closes isolated components using ballots. A component whose ports have been proved unique supplies those ports and a count. A component that still has several possible boundary states supplies the exact transfer relation. The [tropical product](../src/data/air/product.h) evaluates compatible intermediate states. The descent selects a start mask and places dictionary indices by population rank. The output consumes two bytes per index. The bit planes and the open transfer relations belong to temporary page views.

Every dictionary operation has an optional tensor contraction. Match ranks the occupied words for the cover. Select projects counts of chosen starts before placing the selected indices. Measure sums the lengths of the corresponding byte strings in two radix-32 digits. Expand uses 16-way counts of widths within each group to recover the destination positions. The smaller placement inside a group adds its inherited base exactly once. The rank surface may carry different operations in disjoint columns of the same submission. SIMD and direct AIR execution use the same interval, masks and offsets. [Paired placement counts](ccc-m5-stream-roofline.md) report actual payloads for each route.

See [the field program](ccc-end-to-end-tile-program.md) and [the requested tile algebra](ccc-tile-assignment-verbatim.md).
