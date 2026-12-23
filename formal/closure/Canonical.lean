import Continuations

/-! Q42. Raw expansion can admit aliases. Which completed ID paths can a
sampler admit if it must preserve both inverses? How can a forward actor
use the right-to-left recurrence of a scored dictionary? -/
namespace Closure.ID

section Inverses
variable {X A : Type} (encode : X → A) (read : A → Option X)

/-- Keep malformed paths outside the domain of the normalization. -/
def normalize (a : A) : Option A := (read a).map encode

theorem normalize_twice (undo : ∀ x, read (encode x) = some x) (a : A) :
    (normalize encode read a).bind (normalize encode read) = normalize encode read a := by
  cases h : read a <;> simp [normalize, h, undo]

theorem fixed_iff (undo : ∀ x, read (encode x) = some x) (a : A) :
    normalize encode read a = some a ↔ ∃ x, encode x = a := by
  constructor
  · unfold normalize
    cases h : read a with
    | none => simp
    | some x =>
      intro e
      exact ⟨x, Option.some.inj e⟩
  · rintro ⟨x,rfl⟩
    simp [normalize, undo]

/-- Coverage is necessary. With no coverage requirement, the empty
language would satisfy the second inverse vacuously. -/
theorem admission_iff (undo : ∀ x, read (encode x) = some x) (allowed : A → Prop) :
    ((∀ x, allowed (encode x)) ∧
      ∀ a, allowed a → normalize encode read a = some a) ↔
    ∀ a, allowed a ↔ ∃ x, encode x = a := by
  constructor
  · rintro ⟨covers,stable⟩ a
    refine ⟨fun ha => (fixed_iff encode read undo a).mp (stable a ha), ?_⟩
    rintro ⟨x,rfl⟩
    exact covers x
  · intro h
    exact ⟨fun x => (h _).mpr ⟨x,rfl⟩,fun a ha => (fixed_iff encode read undo a).mpr ((h a).mp ha)⟩
end Inverses

variable {V : Nat} {S : Type} {t : Bellman V}

/-- Any aligned run in a minimum-count path is itself minimum-count.
In particular, an available pair rules out its two adjacent atoms at
every location in the same leaf, regardless of scores or future bytes. -/
theorem Bellman.local_minimum (b : Bellman V) (x : Octets)
    (left run right replacement : List (Fin V))
    (cut : b.path x = left ++ run ++ right)
    (same : replacement.flatMap b.text = run.flatMap b.text) :
    run.length ≤ replacement.length := by
  have e := b.expansion x
  rw [cut] at e
  have bytes : (left ++ replacement ++ right).flatMap b.text = x := by
    simpa only [List.flatMap_append,same] using e
  have le := b.shortest (left ++ replacement ++ right)
  rw [bytes,cut] at le
  simp only [List.length_append] at le
  omega

/-- The summary of y must suffice to prepend a piece and decide if
that piece wins at the new start. Rounding and tie rules belong to
the writer. This interface never reorders a score reduction. -/
structure RightState (t : Bellman V) (S : Type) where
  summary : Octets → S
  prepend : Fin V → S → S
  wins : Fin V → S → Prop
  prepend_ok : ∀ v y, prepend v (summary y) = summary (t.text v ++ y)
  wins_ok : ∀ v y, wins v (summary y) ↔ (t.path (t.text v ++ y)).head? = some v

/-- Existence alone costs no hypothesis on the size of an efficient summary. -/
def Bellman.fullSuffix (b : Bellman V) : RightState b Octets where
  summary y := y
  prepend v y := b.text v ++ y
  wins v y := (b.path (b.text v ++ y)).head? = some v
  prepend_ok _ _ := rfl
  wins_ok _ _ := Iff.rfl

theorem Bellman.head_step (b : Bellman V) (v : Fin V) (y : Octets)
    (wins : (b.path (b.text v ++ y)).head? = some v) :
    b.path (b.text v ++ y) = v :: b.path y := by
  have ne : b.text v ++ y ≠ [] := fun h => b.progress v (List.append_eq_nil_iff.mp h).1
  obtain ⟨i,r,bytes,chosen⟩ := b.edge _ ne
  rw [chosen] at wins
  have index : i = v := Option.some.inj wins
  subst i
  have rest : y = r := List.append_cancel_left bytes
  subst r
  exact chosen

namespace RightState
variable (r : RightState t S)

/-- One token, in generation order. P restricts the old possible suffixes. -/
def advance (P : S → Prop) (v : Fin V) (s : S) : Prop :=
  P (r.prepend v s) ∧ r.wins v s

/-- Factor the complete optimum at an arbitrary list of proposed actions.
The remaining path can depend on the suffix. No left-to-right stability
of the score on an unfinished string is required. -/
theorem split (p q : List (Fin V)) (y : Octets) (P : S → Prop) :
    (p.foldl r.advance P (r.summary y) ∧ t.path y = q) ↔
    (P (r.summary (p.flatMap t.text ++ y)) ∧ t.path (p.flatMap t.text ++ y) = p ++ q) := by
  induction p generalizing P with
  | nil => simp
  | cons v p ih =>
    rw [List.foldl_cons, ih]
    simp only [advance, r.prepend_ok, r.wins_ok, List.flatMap_cons, List.append_assoc,
      List.cons_append]
    generalize p.flatMap t.text ++ y = z
    constructor
    · rintro ⟨⟨prior,win⟩,tail⟩
      exact ⟨prior,(t.head_step v z win).trans (congrArg (List.cons v) tail)⟩
    · rintro ⟨prior,chosen⟩
      have win : (t.path (t.text v ++ z)).head? = some v := by rw [chosen]; rfl
      exact ⟨⟨prior,win⟩,(List.cons.inj ((t.head_step v z win).symm.trans chosen)).2⟩

def pending (p : List (Fin V)) : S → Prop := p.foldl r.advance (fun _ => True)

/-- A byte grammar can restrict the suffix independently. Apply this to
p ++ [i] to obtain the exact next-ID predicate, with existential suffixes
derived from the grammar, never read from the actual target. -/
theorem live_iff (ok : Octets → Prop) (p : List (Fin V)) :
    (∃ y, ok (p.flatMap t.text ++ y) ∧ r.pending p (r.summary y)) ↔
    ∃ x, ok x ∧ p <+: t.path x := by
  constructor
  · rintro ⟨y,legal,live⟩
    have h := (r.split p (t.path y) y (fun _ => True)).mp ⟨live,rfl⟩
    exact ⟨_,legal,_,h.2.symm⟩
  · rintro ⟨x,legal,q,eq⟩
    have bytes := t.expansion x
    rw [← eq, List.flatMap_append] at bytes
    refine ⟨q.flatMap t.text, by rw [bytes]; exact legal, ?_⟩
    exact ((r.split p q (q.flatMap t.text) (fun _ => True)).mpr ⟨trivial,by rw [bytes,eq]⟩).1

/-- At a grammar end there is exactly one suffix to try, the empty one. -/
theorem close_iff (p : List (Fin V)) :
    r.pending p (r.summary []) ↔ t.path (p.flatMap t.text) = p := by
  simpa [pending,t.empty] using r.split p [] [] (fun _ => True)

end RightState
end Closure.ID
