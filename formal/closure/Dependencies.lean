import Inverse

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
