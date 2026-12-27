You asked for **the entire transformation as one tile program**, from borrowed source bytes to canonical CCC bytes and dictionary IDs, with the hardware schedule derived from that program. I ran an implementation that covered only part of that schedule.

At `a13f6fad`, the ANE colour transform and Metal Q32 contraction were connected to the output. The program could spell independent dictionary interiors and recycle some pages. It still walked time in order inside each spatial owner, built linked coefficient records, waited for the whole band to drain them, and waited for all contributing bands to finish each layer. Some callers copied and reparsed the wire. The earlier runs also lacked both device dispatches.

Here is the requested pseudocode, including the missing work.

```ocaml
type tile a = {
  domain      : occupied_indices
  read        : index -> a
  inherited   : index -> a
  rank        : index -> canonical_ordinal
  destination : index -> page * offset
  readers     : set consumer
}

type machine = {
  pages       : fixed_shared_page_table
  cpu         : workers_grouped_by_shared_L2
  gpu         : resident_command_buffers
  ane         : mapped_inference_requests
  vocabulary  : immutable_dictionary
}

encode machine release sink =
  facts = parse_borrowed_views release
  grid  = restrict facts (available_prerequisites release)

  grid
  |> map expand_occupied_claims
  |> scan_by spatial_owner compose_interval
  |> map lift_changed_sites
  |> map change_of_basis
  |> fold_by (support, pivot, lane) exact_product_sum
  |> map round_once_and_omit_zero
  |> fold_by canonical_rank merge_sparse_fragments
  |> map disclose_support_then_values
  |> map dictionary_transfer
  |> scan_right_by role compose_cost
  |> map resolve_local_choices
  |> scan_left_by role compose_exit_and_count
  |> emit_to sink
```

**The missing temporal scan** gives each interval its incoming state without making it replay every earlier interval. A temporary paint can change what was displayed while leaving the carried state unchanged.

```ocaml
type effect = Inherit | Set of value

overlay earlier later =
  match later with
  | Inherit -> earlier
  | Set v   -> Set v

summary event =
  shown = opaque_claims event
  carry =
    match event.disposal with
    | Keep     -> shown
    | Restore  -> empty_patch
    | Clear    -> overlay shown event.clear_rectangle
  Nonempty { shown; carry }

compose_interval a b =
  match a, b with
  | Empty, x | x, Empty -> x
  | Nonempty a, Nonempty b ->
      Nonempty {
        shown = overlay a.carry b.shown
        carry = overlay a.carry b.carry
      }

time_tiles owner =
  intervals = partition_by_live_bytes owner.claims
  summaries = parallel_map (fold compose_interval Empty) intervals
  incoming  = exclusive_tree_scan compose_interval Empty summaries

  parallel_for i in intervals:
    previous, carried = apply incoming[i] owner.seed
    local = exclusive_scan compose_interval Empty intervals[i]
    parallel_for event in intervals[i]:
      before = apply local[event] (previous, carried)
      after  = apply (summary event) before
      changed = differing_claims before.shown after.shown
      lift_changed_sites changed before.shown after.shown
```

A disposal followed by a gap contributes an event at its own clock. Each lift reads the old and new parents before subtracting their coefficients. The integer low-pass rounding makes that distinction necessary.

**The missing direct sparse write** removes the packet chains and the band-wide transpose. Each output belongs to a declared rank interval before the device runs.

```ocaml
project tile =
  parallel_for (p, lane) in incident_pivots tile:
    s = reduce_exact_add [
      weight_q32[p,t] * change[t,lane]
      for t in incident_changes[p,lane]
    ]
    v = own[p,lane] + ((s + 2^31) >> 32)
    if v != 0:
      yield (rank p lane, v)

write_fragment rank_interval values =
  parallel_for word in occupied_words rank_interval:
    m = ballot (value != 0)
    if m != 0:
      write_support_word word.rank m
      write_present_ancestors word.rank
      parallel_for lane in set_bits m:
        j = popcount (m & lower_bits lane)
        z = zigzag_nonzero (value lane)
        write_digit word.page j (min z 255)
        if z >= 255:
          write_carry word.page j (z - 255)

merge_sparse_fragments left right =
  merge_shared_boundary_words_by_OR left right
  concatenate_ranked_page_views left right
  add_counts left right
```

**The missing scheduling rule** is that each consumer wakes on its own last input. The header needs its declared counts. A coefficient tile can run before those counts are known. A dictionary word may cross a physical page.

```ocaml
on_fragment_ready f =
  publish f.rank f.support f.digits f.carries
  offer_ready_neighbour_pairs_to_ordered_fold f

  for role in f.roles:
    a, b = find_cuts_with_no_crossing_word role vocabulary
    launch_dictionary_transfer role[a:b]
    retain_unresolved_edges role[0:a] role[b:end]

on_neighbour_ready left right =
  join_only_their_unresolved_edges left right
  compose_their_dictionary_transfers()
  advance_only_newly_determined_output_offsets()

on_consumer_finished input =
  if last_reader input:
    recycle_to_local_page_table input.pages

on_output_ready span =
  match sink with
  | Bytes          -> publish_ranked_byte_view span
  | DictionaryIDs  -> publish_ranked_id_view span
  | TrainingWindow -> bind_requested_id_views span
  | Contiguous dst -> write_once_at_final_offset dst span
```

**The physical schedule** is part of the assignment. The program I ran had device slots, but lacked cooperative packing across small producers, full lifetime-based reuse, and direct consumption throughout.

```ocaml
open_machine topology =
  reserve_and_map_pages_once()
  install_lookup_tables_once_per_cache_group()
  bind_cpu_workers_by_shared_cache topology
  bind_metal_buffers_and_argument_tables_once()
  bind_ane_input_output_surfaces_once()

on_ready tile =
  choose_group_by_resident_inputs_and_output_ownership tile
  pack_compatible_occupied_lanes_across_ready_tiles()
  choose_one_engine_by_exact_range_and_available_capacity()
  dispatch_without_waiting_for_unrelated_tiles()

cpu_tile registers =
  load_only_occupied_lanes()
  issue_integer_masks_ranks_and_address_arithmetic()
  issue_independent_exact_fma_lanes_when_range_permits()
  compact_and_store_once()

ane_tile x =
  conv1x1 [[0,1,0,0], [1,-1,0,0],
           [0,-1,1,0], [0,0,0,1]] x

gpu_tile rows =
  parallel_for row in rows:
    contract_incident_changes_in_registers row
    ballot_and_compact_directly_into_ranked_pages row

on_device_completion job =
  publish_owned_output_views job
  release_last_read_inputs job
  wake_only_newly_ready_consumers()
  refill_vacated_slot_from_ready_work()
```

The missing GPU step is specific. The current kernel returns signed four-channel values. CPU code then constructs masks, digits and carries. The pseudocode puts that compaction at the producing tile. I should have identified each of these gaps when I reported the runs.
