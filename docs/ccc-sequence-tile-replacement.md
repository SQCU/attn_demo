# Dictionary partitioning by adjacent tile products

## What was deleted

The comparison point is `21b5d4b1`. The first deletion removes 818 lines of source including comments and blank lines. These are gross removals, before the replacement. The five affected headers previously contained 3,067 lines.

| File under src/data | Deleted lines | Responsibility transferred |
|---|---:|---|
| clodtok.h | 461 | Piece, Cover, Ring, Reader, Gain, Matrix, Route, two scans, fragment scatter, interval scheduling |
| cca/field_spelling.h | 171 | Entire private dictionary input, cursor indexing, leg scheduling, completion, seam and role representation |
| tile.h | 56 | Linked byte runs, cursor advance and temporary concatenation |
| cca/field_disclosure.h | 102 | Leg counting, listener registration, carry prefix construction, scatter, output offset walks |
| cca/field_order.h | 28 | Second mask sink, linked excess pages and dictionary-specific run concatenation |

The old dependency graph, in pseudocode, was

~~~ocaml
old_interval x =
  parts = find_seams x
  parallel_for p in parts:
    for possible_exit in p:
      ring = seed_from_exit possible_exit
      for start in descending_compound_starts p:
        ring[start] = best_over_lengths (gain + ring[start + length])
      supply_costs p ring
  suffix = scan_right compose_costs parts
  parallel_for p in parts:
    run_ring_again p suffix[p]
    save_compounds_in_linked_groups p
    supply_count_and_exit_per_entrance p
  prefix = scan_left compose_routes parts
  parallel_for p in parts:
    follow_saved_groups_in_order p prefix[p]
    expand_intervening_literals_into_local_array p
  if contiguous_consumer then scatter_arrays_again ()

old_field fragments =
  for each merge of two fragments:
    link_their_byte_lists ()
    search_for_unconditional_interior_cuts ()
    append_completed_and_pending_legs ()
  walk_pages_to_build_cursors ()
  walk_legs_to_count_then_register_listeners ()
  walk_legs_to_sum_finished_counts ()
  walk_legs_to_assign_offsets ()
  invoke_consumer_for_each_leg ()
~~~

The two scans already allowed work across physical tiles. Each local ring depended on the order of candidate starts. A page list also imposed an ordered traversal even where the byte ranges were independent. The original implementation could skip the second reduction when both boundary states were forced.

## The actual input graph

The CCC writer supplies disjoint, ordered, positive-width intervals with roles, scopes and logical lengths. An interval can span physical pages. The header establishes the placement grammar. Placement commits the addresses for the following values. An external CCC stream requires the reader to recover those declarations. A dictionary entry may cross a physical seam inside an interval. It cannot cross the declared end of an interval.

In one such interval, vertex i denotes the boundary before byte i. The edge (i,j,v) exists exactly when dictionary entry v equals bytes [i,j). All length-one edges exist. Selecting adjacent edges covering the entire interval is the shortest-path problem. The equation F(i) = min over edges of (edge cost + F(j)) specifies the answer. The following construction needs no length-N chain of evaluations of F.

~~~ocaml
(* B is a fixed tile width. L is the maximum dictionary entry length.
   X is one already disclosed byte interval. Every byte has a literal ID.
   A state r means bytes [i, i+r) belong to a token starting before i. *)

match_at X i =
  parallel_filter_map len in 1 .. min(L, size(X) - i):
    lookup_exact D (borrow X i len)
    |> map (fun id -> Edge(i, i+len, id))

leaf X i =
  parallel_for r in 1 .. L-1:
    offer (r, r-1) (cost=(0,0), count=0, starts=0, rank=0)
  parallel_for Edge(i,j,id) in match_at X i:
    offer (0, j-i-1) (cost=(1,-score[id]), count=1,
                       starts=bit(i mod B), rank=tie_rank(id))
  return reachable_entries

join A B =
  parallel_for (a,b) in incoming(A) × outgoing(B):
    candidates = parallel_filter_map m in shared_states(A,B):
      if exists A[a,m] and exists B[m,b]:
        yield (cost  = A[a,m].cost + B[m,b].cost,
               count = A[a,m].count + B[m,b].count,
               order = (A[a,m].rank, B[m,b].rank),
               split = m)
    C[a,b] = tree_min candidates by (cost, order)
  parallel_for a in incoming(C):
    C[a,*].rank = ordinal_ranks_of(C[a,*].order)
  return C

summarize X tile =
  leaves = parallel_map (leaf X) (indices tile)
  return balanced_reduce_adjacent join leaves

encode X Y =
  tiles = partition_by_start_offset X B
  parallel_for t in tiles:
    summary[t] = summarize X t
    discard_local_tree t

  tree = balanced_tree join summary
  descend tree.root 0 0 0
  return tree.root[0,0].count

descend node a b base =
  if node is internal:
    m = node[a,b].split
    k = node.left[a,m].count
    parallel:
      descend node.left  a m base
      descend node.right m b (base+k)
  else:
    t = node.tile
    local = rebuild_local_tree X t
    starts = selected_start_bits local a b
    parallel_for i in set_bits starts:
      j = next_set_bit_after starts i
          or_else (width(t) + b)
      k = base + popcount(starts & bits_below(i))
      Y[k] = lookup_exact D (borrow X (start(t)+i) (j-i))
~~~

A tile counts only starts that it owns. If an earlier word covers the entire tile, it emits zero indices. A final partial tile is legal. A one-byte change can move the chosen alignment arbitrarily far through overlapping matches. Physical cuts therefore convey every reachable overhang, even with a small maximum word length.

## Closed form for the tile operation

Let \(X[0:n]\) be one released interval with both ends declared by the enclosing grammar. Let \(D\) be a finite set of distinct nonempty byte strings, including every byte literal, with maximum length \(L\). Use the book's integer score \(s_v\) and its total tie order. A longest-last book uses reversed views of the bytes and entries, then reverses the output coordinates. All statements below use the direction of that view.

At a cut \(i\), state \(r\in[0,L)\) says that the first \(r\) bytes after the cut belong to an entry that has already started. Its score and output position were charged at that start. Define \(A_i\) on \(L\) incoming and \(L\) outgoing states. The only finite offers are

\[
\begin{aligned}
A_i[r,r-1] &= (0,0,\epsilon) && (r>0),\\
A_i[0,|v|-1] &= (1,-s_v,[v]) && (v\in D,\quad i+|v|\le n,\quad X[i:i+|v|]=v).
\end{aligned}
\]

The triple contains the number of starts, a cost, and a witness in tie order. Concatenation \(\odot\) adds the two integers and concatenates the witnesses. Absence is the identity for minimum and absorbing for concatenation. The identity tile has \((0,0,\epsilon)\) on the diagonal and every other entry absent. For adjacent tiles define

\[
(A\otimes B)_{a,c}=\min_b A_{a,b}\odot B_{b,c}.
\]

Then

\[
\boxed{\operatorname{spell}_D(X)=
\operatorname{witness}\!\left[\left(\bigotimes_{i=0}^{n-1} A_i\right)_{0,0}\right].}
\]

**Bijection.** A legal word starts at state zero, consumes its first byte and leaves exactly its length minus one covered bytes. Their transitions are forced. Repeating this construction gives one path from 0 to 0. Conversely such a path starts only exact matches, skips exactly the bytes already paid for and ends with no unpaid continuation. These constructions undo one another. Literals ensure existence, including at the last byte. The empty product handles an empty interval.

**Composition.** Any path through adjacent tiles has one middle state. For fixed endpoints the prefix and suffix may be optimized independently. Counts and scores add. If both tie, the witnesses have equal numbers of entries, so appending a common suffix cannot reverse their order. Prepending a common prefix also preserves order. Both parenthesizations of three tiles therefore minimize \(A_{a,b}\odot B_{b,c}\odot C_{c,d}\) over exactly the same \((b,c)\). This proves associativity and the displayed formula by induction. No argument requires a physical seam to be a legal token boundary. A lookup may borrow up to \(L-1\) following bytes inside the same disclosure.

**Finite representation.** In a row with fixed entrance, two distinct witness sequences ending in different columns cannot be proper prefixes. The shorter would already reach or pass the end of the tile. Equal left witnesses imply equal middle states. Thus a comparison uses the pair of child row ranks, and replacing the ordered pairs by their row ordinals preserves every future comparison. One cell needs a count, integer score, middle state and ordinal. Counts and scores must be wide enough for the interval. No cell stores an expanding string. For endpoints \(a,c\) on \([i,j)\), all its charged words cover the same range \([i+a,j+c)\) when this range is nonempty. Subtracting the scores of the literal spelling of that range gives the same comparison. A forced one-cell tile can drop this constant.

**Sparsity.** Let \(M_i\) be the maximum length of a matching word at \(i\). In the direction of the tie order define

\[
H=\bigvee_i\left((2^{M_i-1}-1)\ll(i+1)\right).
\]

The bit at cut \(j\) is set precisely when some matching edge crosses \(j\). A clear bit forces state zero and the product splits there. A set bit permits an overlap and need not belong to the winning path. The formula is a union over bounded register windows with seam contributions. It never requires a document-sized integer or dense byte-by-byte transition matrices. If the longest match at the start of a connected component spans the entire component, that one word is the unique one-entry optimum. The remaining overlapping components retain the same product.

**Work and span.** For \(n>0\) a balanced tree has \(n-1\) joins and height \(\lceil\log_2 n\rceil\). With bounded trie extension work \(d\) per byte and at most \(q\le L\) boundary states, work is \(O(n(Ld+q^3))\) including ordinal ranks. For a fixed book, bounded physical tile width and constant-time borrowed-byte access this gives \(O(n)\) work and \(O(1+\log n)\) dependency depth, including downward propagation. At a split \(b\), the left destination starts at the parent's base and the right at that base plus the selected left count. Within a register the output coordinate of an owned start is its base plus the population count of lower selected starts. This constructs the witness without a sequential traceback. Hardware throughput, source parsing and memory traffic need their own measurements.

The permanent tree needs O(ceil(N/B) q²) entries. Scratch for concurrent local trees is O(P B q²) in the dense upper bound. A segmented source adds view descriptors. The dictionary, borrowed bytes and 2K-byte final destination are separate. No whole-document buffer of local winning paths is required.

## Related algorithms

[MinGram](https://arxiv.org/html/2606.27019v1#S3.SS1) and [PathPiece](https://arxiv.org/html/2402.18376v1#S2.SS3) specify the segmentation objectives. [Word Break on SLP-Compressed Texts](https://arxiv.org/pdf/2503.23759#page=4) composes Boolean reachability across concatenations. Here each reachable pair additionally needs a cost, order and selected split. A Boolean multiplication bound does not automatically apply to this product.

[Temporal parallelization of inference in hidden Markov models](https://arxiv.org/abs/2102.05743) and [Temporal parallelisation of the Viterbi algorithm](https://users.aalto.fi/~ssarkka/pub/eusipco_2023_viterbi.pdf) describe associative path optimization. [Blelloch's scan](https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf) gives the balanced reduction and propagation pattern. [Merrill and Garland](https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back) and [FlashAttention](https://arxiv.org/abs/2205.14135) motivate trading bounded local recomputation for lower traffic. Their throughput and traffic bounds apply to their own operators.
