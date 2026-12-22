import Dictionary

/-! Q29. The object in these laws is the sequence of byte expansions at
one public cut. Nothing here presupposes what the bytes represent. -/
namespace Closure.Dictionary

variable {I : Type}
abbrev expandTape (word : I → Tape) (p : List I) : Tape := p.flatMap word

structure Spelling (word : I → Tape) (spell : Tape → List I)
    (wins : List I → List I → Prop) : Prop where
  inverse : ∀ x, expandTape word (spell x) = x
  improves : ∀ p, spell (expandTape word p) ≠ p → wins (spell (expandTape word p)) p
  optimal : ∀ x p, expandTape word p = x → ¬ wins p (spell x)
  extend : ∀ p q r, expandTape word p = expandTape word q → wins p q → wins (p ++ r) (q ++ r)

variable {word : I → Tape} {spell : Tape → List I} {wins : List I → List I → Prop}

def lastWins (w : I → Tape) (p q : List I) :=
  p.length < q.length ∨ (p.length = q.length ∧
    List.Lex (fun i j => (w i).length > (w j).length) p.reverse q.reverse)

/-- PathPiece-L supplies exactly the common-suffix law used in aligned. -/
theorem last_stable {p q : List I} (r : List I) (beats : lastWins word p q) :
    lastWins word (p ++ r) (q ++ r) := by
  simp only [lastWins, List.length_append, List.reverse_append]
  rcases beats with h | ⟨h,lex⟩
  · exact Or.inl (Nat.add_lt_add_right h _)
  · refine Or.inr ⟨by rw [h], ?_⟩
    generalize r.reverse = s
    induction s with
    | nil => exact lex
    | cons _ _ ih => exact .cons ih

/-- No two different actions at the same prefix can claim one answer. -/
theorem disjoint_actions {p : List I} {a b : I} {x : Tape}
    (ha : p ++ [a] <+: spell x) (hb : p ++ [b] <+: spell x) : a = b := by
  have h : p ++ [a] = p ++ [b] := by
    rcases List.prefix_or_prefix_of_prefix ha hb with h | h
    · exact h.eq_of_length (by simp)
    · exact (h.eq_of_length (by simp)).symm
  simpa using h

/-- Any recognizer for *complete* canonical answers yields the specified
live rows by retaining exactly the states admitting a finite continuation. -/
theorem productive_iff {S : Type} (s : S) (step : S → I → S) (final : S → Prop)
    (ok : Tape → Prop)
    (recognizes : ∀ p, final (p.foldl step s) ↔ ∃ x, ok x ∧ spell x = p)
    (p : List I) (a : I) :
    (∃ z : List I, final (z.foldl step (step (p.foldl step s) a))) ↔
    ∃ x, ok x ∧ p ++ [a] <+: spell x := by
  have join (z : List I) :
      (p ++ [a] ++ z).foldl step s = z.foldl step (step (p.foldl step s) a) := by
    rw [List.foldl_append, List.foldl_append]
    rfl
  constructor
  · rintro ⟨z,h⟩
    rw [← join, recognizes] at h
    obtain ⟨x,good,e⟩ := h
    exact ⟨x,good,z,e.symm⟩
  · rintro ⟨x,good,z,e⟩
    exact ⟨z,by rw [← join, recognizes]; exact ⟨x,good,e.symm⟩⟩

/-- The common-suffix hypothesis applies at a *token* cut. -/
theorem aligned (law : Spelling word spell wins) {p q : List I} {x : Tape}
    (chooses : spell x = p ++ q) : spell (expandTape word p) = p := by
  apply Classical.byContradiction
  intro differs
  have beats := law.extend _ p q (law.inverse _) (law.improves p differs)
  rw [← chooses] at beats
  apply law.optimal x _ _ beats
  have exactBytes := law.inverse x
  rw [chooses] at exactBytes
  rw [expandTape, List.flatMap_append] at exactBytes ⊢
  exact (congrArg (· ++ q.flatMap word) (law.inverse _)).trans exactBytes

/-- Only the winning last edge is needed once the previous IDs have been admitted. -/
theorem last_edge (law : Spelling word spell wins) {p : List I}
    (known : spell (expandTape word p) = p) (v : I) :
    spell (expandTape word p ++ word v) = p ++ [v] ↔
    ∃ r, spell (expandTape word p ++ word v) = r ++ [v] := by
  refine ⟨fun h => ⟨p,h⟩, ?_⟩
  rintro ⟨r,h⟩
  have inv := law.inverse (expandTape word p ++ word v)
  rw [h] at inv
  simp only [expandTape,List.flatMap_append,List.flatMap_cons,List.flatMap_nil,List.append_nil] at inv
  have same : expandTape word r = expandTape word p := List.append_cancel_right inv
  have head := aligned law h
  rw [same,known] at head
  rw [h,head]

/-- The shortest count on any byte prefix needs at most L-1 extra atoms. -/
theorem cut_cost {d : Tape → Nat} {L : Nat}
    (atoms : ∀ x, d x ≤ x.length) (add : ∀ x y, d (x ++ y) ≤ d x + d y)
    (unit : ∀ i, d (word i) ≤ 1) (width : ∀ i, (word i).length ≤ L)
    (p : List I) {x : Tape} (sub : x <+: expandTape word p) :
    d x ≤ p.length + (L-1) := by
  induction p generalizing x with
  | nil =>
    have h := sub.length_le
    simp only [expandTape, List.flatMap_nil, List.length_nil] at h ⊢
    have := atoms x
    omega
  | cons i p ih =>
    change x <+: word i ++ expandTape word p at sub
    rw [List.length_cons]
    rcases List.prefix_or_prefix_of_prefix sub (List.prefix_append _ _) with h | ⟨y,e⟩
    · have := h.length_le
      have := atoms x
      have := width i
      omega
    · subst x
      have q : y <+: expandTape word p := (List.prefix_append_right_inj _).mp sub
      have := ih q
      have := add (word i) y
      have := unit i
      omega

theorem pending_offset {d : Tape → Nat} {L : Nat}
    (atoms : ∀ x, d x ≤ x.length) (add : ∀ x y, d (x ++ y) ≤ d x + d y)
    (unit : ∀ i, d (word i) ≤ 1) (width : ∀ i, (word i).length ≤ L)
    (attains : ∀ y, ∃ p, expandTape word p = y ∧ d y = p.length)
    (x s : Tape) (proper : s.length < L) :
    d x ≤ d (x ++ s) + (L-1) ∧ d (x ++ s) ≤ d x + (L-1) := by
  obtain ⟨p,h,c⟩ := attains (x ++ s)
  have sub : x <+: expandTape word p := by rw [h]; exact List.prefix_append _ _
  have := cut_cost atoms add unit width p sub
  have := atoms s
  have := add x s
  omega

/-- Subtracting the new optimum preserves relative costs even on a downward jump. -/
theorem offset_update (past now next : Int) :
    (past-now) - (next-now) = past-next := by omega

/-- Fresh tiling of any tail beats a dominated crossing. -/
theorem drop_pending {d : Tape → Nat} (add : ∀ x y, d (x ++ y) ≤ d x + d y)
    (x s : Tape) (u : Nat) (price : d (x ++ s) + u ≤ d x) :
    ∀ t, d t ≤ u → d (x ++ s ++ t) < d x + 1 := by
  intro t h
  have := add (x ++ s) t
  omega

/-- A right residual characterizes, for each suffix y, the predicate that
the fixed previous actions will be selected before y. -/
theorem right_step {S : Type} {p : List I} {v : I} {u : Option I}
    (r : Tape → S) (prepend : I → S → S) (winner : Option I → S → Option I)
    (P : S → Prop)
    (advance : ∀ y, prepend v (r y) = r (word v ++ y))
    (before : ∀ y, P (r y) ↔ p <+: spell (expandTape word p ++ y))
    (next : ∀ y, p <+: spell (expandTape word p ++ word v ++ y) →
      (winner u (r (word v ++ y)) = some v ↔
        p ++ [v] <+: spell (expandTape word p ++ word v ++ y)))
    (y : Tape) :
    (P (prepend v (r y)) ∧ winner u (prepend v (r y)) = some v) ↔
      p ++ [v] <+: spell (expandTape word (p ++ [v]) ++ y) := by
  have app : expandTape word (p ++ [v]) = expandTape word p ++ word v := by simp [expandTape]
  rw [advance, before, ← List.append_assoc, app]
  constructor
  · exact fun h => (next y h.1).mp h.2
  · intro h
    have b := (List.prefix_append p [v]).trans h
    exact ⟨b,(next y b).mpr h⟩

end Closure.Dictionary
