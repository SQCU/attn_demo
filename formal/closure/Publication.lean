import Dialogue
import Support
import Views

/-! An emitted trace may stop between any two public questions. The
remaining program carries the outstanding obligations, including cuts. -/
namespace Closure
variable {L : Type}

inductive Reaches : Program L → List (Fact L) → Tape → Program L → Prop
  | here {p} : Reaches p [] [] p
  | cut {v p xs a r} (d : Reaches p xs a r) :
      Reaches (.cut v p) (.visible v :: xs) a r
  | ask {s m n k xs a r} (i : Fin n) (d : Reaches (k i) xs a r) :
      Reaches (.ask s m n k) (.recorded s i.val :: xs) (send m n i.val ++ a) r

variable {p q r : Program L} {xs ys : List (Fact L)} {a b : Tape}

theorem Reaches.extend (h : Reaches p xs a q) (g : Derives q ys b) :
    Derives p (xs ++ ys) (a ++ b) := by
  induction h with
  | here => exact g
  | cut _ ih => exact .cut (ih g)
  | ask i _ ih =>
    rw [List.append_assoc]
    exact .ask i (ih g)

/-- Equal admitted answers force identical bytes and the same next program.
The continuations need not have the same size, values or structure. -/
theorem Reaches.functional (h : Reaches p xs a q) (g : Reaches p ys b r)
    (eq : xs = ys) : a = b ∧ q = r := by
  induction h generalizing ys b r with
  | here => cases g <;> simp_all
  | cut d ih =>
    cases g with
    | here => cases eq
    | cut e => exact ih e (List.cons.inj eq).2
  | ask i d ih =>
    cases g with
    | here => cases eq
    | ask j e =>
      have ij : i = j := Fin.ext (Fact.recorded.inj (List.cons.inj eq).1).2
      subst j
      obtain ⟨u,v⟩ := ih e (List.cons.inj eq).2
      exact ⟨by rw [u],v⟩

/-- This specializes to a cut after publishing all addresses. -/
theorem support_before_values (h : Reaches p xs a q) (left : Derives q ys b)
    {zs : List (Fact L)} {c : Tape} (right : Derives q zs c) :
    Derives p (xs ++ ys) (a ++ b) ∧ Derives p (xs ++ zs) (a ++ c) ∧
    (a ++ b).take a.length = (a ++ c).take a.length :=
  ⟨h.extend left,h.extend right,by simp⟩

/-- Equality in both directions after a parser normalizes a sparse row.
The binding between the normal form and questions is a proof obligation
of each parser. Spelling alone cannot establish this premise. -/
theorem source_law {V : Type} {u v : List (Row V)}
    (hu : Functional u) (binding : xs = ys ↔ normalize u = normalize v)
    (left : Derives p xs a) (right : Derives p ys b) :
    a = b ↔ u.Perm v := by
  rw [left.canonical right,binding,permutation_iff hu]

theorem digits_nonempty (n : Nat) : digits n ≠ [] := by
  rw [digits]
  split <;> simp

theorem rank_omission (lo n : Nat) (i : Fin n) :
    send (.rank lo) n i.val = [] ↔ n = 1 := by
  by_cases h : n = 1 <;> simp [send,h,digits_nonempty]

theorem count_violation :
    (∀ i j : Fin 1, i = j) ∧ send (.count 1) 1 0 = [1] :=
  ⟨fun _ _ => Subsingleton.elim _ _,by simp [send,digits]⟩

/-- The native unsigned reader can suspend on a continuation digit even if
the current semantic bound excludes every possible completion. -/
theorem impossible_prefix {k : Nat} (bound : k ≤ 1) (tail : Tape) :
    digits k ≠ 128 :: tail := by
  rw [digits]
  split
  · intro eq
    have := (List.cons.inj eq).1
    omega
  · omega

/-- A decoder observing only a byte prefix cannot return two distinct
views at a coincident physical boundary. -/
theorem coincident_cuts {V : Type} {i j : Nat} {x y : V} (different : x ≠ y)
    (wire : Tape) (decode : Tape → V) (hx : decode (wire.take i) = x)
    (hy : decode (wire.take j) = y) : i ≠ j := by
  rintro rfl
  exact different (hx.symm.trans hy)

end Closure
