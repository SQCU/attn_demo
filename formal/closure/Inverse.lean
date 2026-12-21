import Envelope
import Recorded

/-! Public state changes only after a complete record. Acceptance of a header
or chart may be further restricted by the source contract. -/
namespace Closure
variable {S : Type} (policy : Policy S)

def readsPacket (s : S) (w : Tape) (p : Packet) (t : Tape) :=
  ∃ u, readHeader w p.head u ∧ readBody (policy.chart s p.head) u p.rows t

theorem packet_iff {s : S} {w t : Tape} {p : Packet} :
    readsPacket policy s w p t ↔ typed policy s p ∧ w = packetBytes policy s p ++ t := by
  simp only [readsPacket,header_reads,body_reads,packetBytes,List.append_assoc,typed]
  constructor
  · rintro ⟨_,⟨a,rfl⟩,b,rfl⟩
    exact ⟨⟨a,b⟩,rfl⟩
  · rintro ⟨⟨a,b⟩,rfl⟩
    exact ⟨_,⟨a,rfl⟩,b,rfl⟩

inductive Receive : S → Tape → List Packet → Tape → Prop
  | close {s t} : Receive s (0::t) [] t
  | step {s w p u ps t} (one : readsPacket policy s w p u)
      (rest : Receive (policy.advance s p) u ps t) :
      Receive s (1::w) (p::ps) t

theorem receives_iff {s : S} {w t : Tape} {ps : List Packet} :
    Receive policy s w ps t ↔ admissible policy s ps ∧ w = emitted policy s ps ++ (0::t) := by
  constructor
  · intro h
    induction h with
    | close => exact ⟨trivial,rfl⟩
    | step one _ ih =>
      obtain ⟨a,rfl⟩ := (packet_iff policy).mp one
      exact ⟨⟨a,ih.1⟩,by rw [ih.2,emitted,List.cons_append,List.append_assoc]⟩
  · rintro ⟨h,rfl⟩
    induction ps generalizing s with
    | nil => exact .close
    | cons p ps ih =>
      rw [emitted,List.cons_append,List.append_assoc]
      exact .step ((packet_iff policy).mpr ⟨h.1,rfl⟩) (ih h.2)

def decodes (s : S) (w : Tape) (ps : List Packet) :=
  ∃ body, w = [67,76,2] ++ body ∧ Receive policy s body ps []

/-- Accepted tapes are exactly the writer's image, for the same public prior. -/
theorem inverse {s : S} {w : Tape} {ps : List Packet} :
    decodes policy s w ps ↔ admissible policy s ps ∧ w = canonicalBytes policy s ps := by
  simp only [decodes,receives_iff,canonicalBytes,List.append_assoc]
  constructor
  · rintro ⟨_,rfl,a,rfl⟩
    exact ⟨a,rfl⟩
  · rintro ⟨a,rfl⟩
    exact ⟨_,rfl,a,rfl⟩

theorem exact_inverse {s : S} {ps qs : List Packet} (h : admissible policy s ps) :
    decodes policy s (canonicalBytes policy s ps) qs ↔ ps = qs := by
  constructor
  · intro r
    obtain ⟨g,eq⟩ := (inverse policy).mp r
    exact (stream_iff policy h g).mp eq
  · rintro rfl
    exact (inverse policy).mpr ⟨h,rfl⟩

/-- The continuation can complete a partial integer, and may choose a
different future. Encoding the result preserves the actual received prefix. -/
theorem stable_generated_prefix {s : S} {ps : List Packet} {seen tail : Tape}
    (live : decodes policy s (seen ++ tail) ps) :
    (canonicalBytes policy s ps).take seen.length = seen := by
  rw [← ((inverse policy).mp live).2]
  exact List.take_left

/-- A deterministic additional restriction on packets or completion states
only restricts the domain. It cannot create another spelling. -/
theorem under_contract {s : S} {w : Tape} {ps : List Packet}
    (permitted : S → List Packet → Prop) :
    (decodes policy s w ps ∧ permitted s ps) ↔
    (admissible policy s ps ∧ permitted s ps) ∧ w = canonicalBytes policy s ps := by
  rw [inverse]
  exact ⟨fun h => ⟨⟨h.1.1,h.2⟩,h.1.2⟩,fun h => ⟨⟨h.1.1,h.2⟩,h.1.2⟩⟩

theorem program_read {xs : Body} {u v : Tape} :
    readBody Recorded.ports (Recorded.portBytes ++ u) xs v ↔
      xs = Recorded.instructions ∧ v = u := by
  constructor
  · intro h
    obtain ⟨a,b⟩ := body_reads.mp h
    exact (Recorded.instruction_fiber a).mp b.symm
  · rintro ⟨rfl,rfl⟩
    exact body_reads.mpr ⟨Recorded.program_typed,by rw [Recorded.program_written]⟩

end Closure
