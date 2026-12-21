import Metadata

/-! A CL2 stream of canonical deltas and sparse bodies. The parser supplies
the closure. From a prior and received header the public interpretation is
deterministic. All claims quantify over that interpretation. -/
namespace Closure

structure Packet where
  head : Header
  rows : Body

structure Policy (S : Type) where
  chart : S → Header → Chart
  advance : S → Packet → S

variable {S : Type} (policy : Policy S)

def packetBytes (s : S) (p : Packet) :=
  headerBytes p.head ++ bodyBytes (policy.chart s p.head) p.rows

def typed (s : S) (p : Packet) :=
  typedHeader p.head ∧ declared (policy.chart s p.head) p.rows

theorem split_packet {s : S} {p q : Packet} {u v : Tape}
    (hp : typed policy s p) (hq : typed policy s q)
    (eq : packetBytes policy s p ++ u = packetBytes policy s q ++ v) :
    p = q ∧ u = v := by
  rcases p with ⟨ph,px⟩
  rcases q with ⟨qh,qx⟩
  simp only [packetBytes,List.append_assoc] at eq
  obtain ⟨h,t⟩ := split_header hp.1 hq.1 eq
  change ph = qh at h
  subst qh
  obtain ⟨body,r⟩ := split_body hp.2 hq.2 t
  change px = qx at body
  exact ⟨by rw [body],r⟩

def emitted (s : S) : List Packet → Tape
  | [] => []
  | p :: ps => 1 :: (packetBytes policy s p ++ emitted (policy.advance s p) ps)

def resulting (s : S) (ps : List Packet) := ps.foldl policy.advance s

def admissible (s : S) : List Packet → Prop
  | [] => True
  | p :: ps => typed policy s p ∧ admissible (policy.advance s p) ps

def canonicalBytes (s : S) (ps : List Packet) : Tape :=
  [67,76,2] ++ emitted policy s ps ++ [0]

/-- No future input is needed to write a completed release. The final close
is a distinct fact. It is excluded from the reusable prefix. -/
theorem append_publications (s : S) (past next : List Packet) :
    emitted policy s (past ++ next) =
    emitted policy s past ++ emitted policy (resulting policy s past) next := by
  induction past generalizing s with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.cons_append,emitted,List.append_assoc,ih]
    rfl

theorem future_independent (s : S) (past left right : List Packet) :
    let n := 3 + (emitted policy s past).length
    (canonicalBytes policy s (past ++ left)).take n =
      (canonicalBytes policy s (past ++ right)).take n := by
  let initial : Tape := [67,76,2] ++ emitted policy s past
  have committed (next : List Packet) :
      (canonicalBytes policy s (past ++ next)).take initial.length = initial := by
    unfold canonicalBytes
    rw [append_publications,← List.append_assoc,List.append_assoc initial]
    exact List.take_left
  have len : initial.length = 3 + (emitted policy s past).length := by
    simp [initial]
    omega
  dsimp only
  rw [← len, committed left, committed right]

theorem closed_cancel {s : S} {xs ys : List Packet} {u v : Tape}
    (hx : admissible policy s xs) (hy : admissible policy s ys)
    (e : emitted policy s xs ++ (0 :: u) = emitted policy s ys ++ (0 :: v)) :
    xs = ys ∧ u = v := by
  induction xs generalizing s ys with
  | nil =>
    cases ys with
    | nil => exact ⟨rfl,(List.cons.inj e).2⟩
    | cons => simp [emitted] at e
  | cons x xs ih =>
    cases ys with
    | nil => simp [emitted] at e
    | cons y ys =>
      simp only [emitted,List.cons_append,List.cons.injEq,List.append_assoc,true_and] at e
      obtain ⟨h,r⟩ := split_packet policy hx.1 hy.1 e
      subst y
      obtain ⟨eq,t⟩ := ih hx.2 hy.2 r
      exact ⟨by rw [eq],t⟩

theorem stream_iff {s : S} {xs ys : List Packet}
    (hx : admissible policy s xs) (hy : admissible policy s ys) :
    canonicalBytes policy s xs = canonicalBytes policy s ys ↔ xs = ys := by
  constructor
  · intro h
    have e : emitted policy s xs ++ [0] = emitted policy s ys ++ [0] := by
      simpa [canonicalBytes,List.append_assoc] using h
    exact (closed_cancel policy hx hy e).1
  · rintro rfl
    rfl

end Closure
