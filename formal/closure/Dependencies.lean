import Stages
import Residual
import Bounded
import Composition
import Cuts
import ObservationDependencies
import Bindings
import Actions
import Canonical

/-! Dependencies of the public laws. The compiler prints the transitive
axioms needed by each proof, including the concrete observation examples. -/
open Closure

#print axioms permutation_iff
#print axioms idempotent
#print axioms physical_pairs
#print axioms physical_groups
#print axioms field_replay
#print axioms exception_iff
#print axioms read64_iff
#print axioms scalar_iff
#print axioms placement_iff
#print axioms exact_support
#print axioms split_header_support
#print axioms header_reads
#print axioms body_reads
#print axioms inverse
#print axioms exact_inverse
#print axioms stable_generated_prefix
#print axioms future_independent
#print axioms under_contract
#print axioms Derives.canonical
#print axioms Reaches.functional
#print axioms support_before_values
#print axioms Live.every_answer
#print axioms fragment
#print axioms progress
#print axioms rank_omission
#print axioms gap_choice
#print axioms length_choice
#print axioms forced_positive_count
#print axioms count_violation
#print axioms impossible_prefix
#print axioms coincident_cuts
#print axioms restrict_twice
#print axioms combine
#print axioms commute
#print axioms closed_views
#print axioms depth_closed
#print axioms depth_meet
#print axioms program_read
#print axioms Recorded.reading_fiber
#print axioms Recorded.unit_change

-- Normal forms relative to the public question, viable digits and cut.
#print axioms Normal.idempotent
#print axioms Normal.silent_iff
#print axioms Normal.live
#print axioms Normal.traces
#print axioms Normal.unique_spelling
#print axioms Normal.question_word
#print axioms Normal.only_forced
#print axioms Normal.scope_iff
#print axioms Normal.scope_cancel
#print axioms Normal.body_cancel
#print axioms Normal.header_cancel
#print axioms Normal.program
#print axioms Normal.unit_edit
#print axioms Normal.next_iff
#print axioms Normal.first_two_counts
#print axioms Normal.high_bit
#print axioms Normal.live_iff
#print axioms Normal.word_free
#print axioms Normal.spell_append
#print axioms Normal.spell_cancel
#print axioms Normal.image_free
#print axioms Normal.reflect_prefix
#print axioms Normal.branches
#print axioms Normal.stable
#print axioms Normal.high_spell
#print axioms Normal.path_iff
#print axioms Normal.read_unique
#print axioms Normal.awaiting
#print axioms Normal.trace_inverse
#print axioms Normal.trace_prefix
#print axioms Normal.nested
#print axioms Normal.premature
#print axioms Normal.append_stages
#print axioms Normal.split_stages
#print axioms Normal.exact_stages
#print axioms Normal.presence_cuts
#print axioms Normal.instruction_cuts
#print axioms Normal.presence_fiber
#print axioms Normal.staged_program
#print axioms Normal.moved_ports
#print axioms Normal.moved_disclosure
#print axioms Normal.safe_quotient
#print axioms Normal.branching_iff
#print axioms Normal.bounded_eq
#print axioms Normal.front_spell
#print axioms Normal.field_free
#print axioms Normal.field_spell
#print axioms Normal.compose_ask
#print axioms Normal.local_global
#print axioms Normal.reversal
#print axioms Normal.reemit
#print axioms Normal.real_choice
#print axioms Normal.local_prefix
#print axioms Normal.live_cut
#print axioms Normal.cut_prefix
#print axioms Normal.cut_reversal
#print axioms Normal.cut_exact
#print axioms Normal.cut_iff
#print axioms Dictionary.tie_length
#print axioms Dictionary.same_count
#print axioms Dictionary.join_cover
#print axioms Dictionary.fourgram_budget
#print axioms Dictionary.cut
#print axioms Dictionary.phase_cover
#print axioms Dictionary.phase_count
#print axioms Dictionary.continuous_lower
#print axioms Dictionary.gibibyte_lower
#print axioms Dictionary.pair_inverse
#print axioms Dictionary.pair_cost
#print axioms Dictionary.pair_alphabet
#print axioms Dictionary.scatter
#print axioms Dictionary.chart_literals
#print axioms Dictionary.binding_cost
#print axioms Dictionary.binding_alphabet
#print axioms Dictionary.binding_inverse
#print axioms Dictionary.separation
#print axioms Dictionary.family_exists
#print axioms Dictionary.aligned
#print axioms Dictionary.last_stable
#print axioms Dictionary.disjoint_actions
#print axioms Dictionary.productive_iff
#print axioms Dictionary.last_edge
#print axioms Dictionary.cut_cost
#print axioms Dictionary.pending_offset
#print axioms Dictionary.offset_update
#print axioms Dictionary.drop_pending
#print axioms Dictionary.right_step

#print axioms ID.literals
#print axioms ID.atoms
#print axioms ID.undo
#print axioms ID.layer
#print axioms ID.lift_read
#print axioms ID.separate
#print axioms ID.incremental
#print axioms ID.pushes
#print axioms ID.resume
#print axioms ID.reachable
#print axioms ID.witness

#print axioms ID.Bellman.expansion
#print axioms ID.Bellman.shortest
#print axioms ID.Bellman.bounded
#print axioms ID.Bellman.book
#print axioms ID.terminal
#print axioms ID.partition
#print axioms ID.positive
#print axioms ID.conditional

#print axioms ID.normalize_twice
#print axioms ID.fixed_iff
#print axioms ID.admission_iff
#print axioms ID.Bellman.local_minimum
#print axioms ID.Bellman.head_step
#print axioms ID.RightState.split
#print axioms ID.RightState.live_iff
#print axioms ID.RightState.close_iff
