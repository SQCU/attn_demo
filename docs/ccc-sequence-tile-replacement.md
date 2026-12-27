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

## Why the tree preserves the answer

Fix an incoming state. Two distinct paths through a piece of input cannot be proper prefixes of one another in the sequence of chosen words. The shorter path would already reach or cross the end, leaving no further start in that piece. For equal incoming and outgoing states, discarding a costlier path or a later equal-cost path is safe for every continuation. Each surviving row therefore has a total lexicographic order of paths. Comparing the two child ranks in order compares the composed paths. The right ranks are compared only when the left paths agree and hence have the same middle state. Replacing each row's ordered pairs by ordinal ranks preserves this comparison at the next height. This gives the same winning word sequence for every parenthesization. Numeric ranks and internal split points are local to their chosen tree.

The first cost component is the number of starts. The second may subtract the contribution of spelling the covered range as individual bytes. For fixed endpoints this changes every candidate by the same amount. A literal then has zero secondary contribution. MinGram orders exact ties by the longest leading word. The marked method gives numeric compounds lower precedence on an exact tie. PathPiece-L reverses the view, matches the reversed book with zero score and reverses the destination order.

For N bytes, maximum matching length L, bounded extension cost d, maximum states q ≤ L and fixed physical width B, one conservative work bound is O(N(Ld + q³)). A join considers q³ triples and row rankings take at most q³ comparisons. There are fewer joins than leaves in a binary tree. Building the local trees twice adds a constant factor. Following one split per interior node and visiting the selected starts adds linear work. With fixed dictionary, B and machine word width the span is O(1 + log N), giving an ideal scheduling bound O(N/P + log N) for P workers. The variables hidden in this statement matter. Input parsing, device work, storage, scheduling costs and the bytes per second available at each cache are separate quantities.

The permanent tree needs O(ceil(N/B) q²) entries. Scratch for concurrent local trees is O(P B q²) in the dense upper bound. A segmented source adds view descriptors. The dictionary, borrowed bytes and 2K-byte final destination are separate. No whole-document buffer of local winning paths is required.

## Related algorithms

[MinGram](https://arxiv.org/html/2606.27019v1#S3.SS1) and [PathPiece](https://arxiv.org/html/2402.18376v1#S2.SS3) specify the segmentation objectives. [Word Break on SLP-Compressed Texts](https://arxiv.org/pdf/2503.23759#page=4) composes Boolean reachability across concatenations. Here each reachable pair additionally needs a cost, order and selected split. A Boolean multiplication bound does not automatically apply to this product.

[Temporal parallelization of inference in hidden Markov models](https://arxiv.org/abs/2102.05743) and [Temporal parallelisation of the Viterbi algorithm](https://users.aalto.fi/~ssarkka/pub/eusipco_2023_viterbi.pdf) describe associative path optimization. [Blelloch's scan](https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf) gives the balanced reduction and propagation pattern. [Merrill and Garland](https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back) and [FlashAttention](https://arxiv.org/abs/2205.14135) motivate trading bounded local recomputation for lower traffic. Their throughput and traffic bounds apply to their own operators.
