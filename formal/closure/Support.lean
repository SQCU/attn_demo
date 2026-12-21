import Wire

/-! Sparse supports in enclosure_changes.h. All four scopes use this relation.
The gap after the first run excludes the compulsory unoccupied separator.
Here f counts unoccupied sites still free and k counts remaining occupied sites. -/
namespace Closure

structure Span where
  gap : Nat
  len : Nat

inductive Fits : Nat → Nat → List Span → Prop
  | done {f} : Fits f 0 []
  | step {f k g n tail} (gap : g ≤ f) (live : 0 < n) (bound : n ≤ k)
      (space : g = f → n = k) (rest : Fits (f-g-1) (k-n) tail) :
      Fits f k (⟨g,n⟩ :: tail)

theorem fits_count {f k : Nat} {xs : List Span} (h : Fits f k xs) :
    (xs.map Span.len).sum = k := by
  induction h with
  | done => rfl
  | step _ _ _ _ _ ih => simp only [List.map_cons, List.sum_cons, ih]; omega

theorem suffix_exists (f k : Nat) : ∃ tail, Fits f k tail := by
  cases k with
  | zero => exact ⟨[], .done⟩
  | succ j =>
    refine ⟨[⟨0,j+1⟩], .step (by omega) (by omega) (by omega) (fun _ => rfl) ?_⟩
    rw [Nat.sub_self]
    exact .done

/-- Every advertised choice has a completion, even at the boundary. -/
theorem attainable {f k g n : Nat} :
    (∃ tail, Fits f k (⟨g,n⟩ :: tail)) ↔
      g ≤ f ∧ 0 < n ∧ n ≤ k ∧ (g = f → n = k) := by
  constructor
  · rintro ⟨_, h⟩
    cases h with | step a b c d _ => exact ⟨a,b,c,d⟩
  · rintro ⟨a,b,c,d⟩
    obtain ⟨tail, h⟩ := suffix_exists (f-g-1) (k-n)
    exact ⟨tail, .step a b c d h⟩

theorem gap_choice {f k : Nat} (h : k > 0) :
    (∃ g n tail, Fits f k (⟨g,n⟩ :: tail) ∧ g ≠ 0) ↔ f > 0 := by
  constructor
  · rintro ⟨g,n,tail,r,d⟩
    have := attainable.mp ⟨tail,r⟩
    omega
  · intro h'
    obtain ⟨tail,r⟩ := (attainable (f:=f) (k:=k) (g:=f) (n:=k)).mpr (by omega)
    exact ⟨f,k,tail,r,by omega⟩

theorem length_choice {f k g : Nat} :
    (∃ n tail, Fits f k (⟨g,n⟩ :: tail) ∧ n ≠ k) ↔ g < f ∧ 1 < k := by
  constructor
  · rintro ⟨n,tail,r,d⟩
    have := attainable.mp ⟨tail,r⟩
    omega
  · rintro ⟨a,b⟩
    obtain ⟨tail,r⟩ := (attainable (f:=f) (k:=k) (g:=g) (n:=1)).mpr (by omega)
    exact ⟨1,tail,r,by omega⟩

def runs (f k : Nat) : List Span → Tape
  | [] => []
  | s :: rest =>
    (if f > 0 then digits s.gap else []) ++
      ((if s.gap < f ∧ k > 1 then digits (s.len-1) else []) ++
        runs (f-s.gap-1) (k-s.len) rest)

private theorem split_field {p : Prop} [Decidable p] {a b : Nat} {x y : Tape}
    (forced : ¬p → a = b)
    (eq : (if p then digits a else []) ++ x = (if p then digits b else []) ++ y) :
    a = b ∧ x = y := by
  by_cases h : p
  · simp only [h, ↓reduceIte] at eq
    exact split_digits eq
  · simp only [h, ↓reduceIte, List.nil_append] at eq
    exact ⟨forced h, eq⟩

/-- Local inverse, including the unconsumed suffix of the enclosing publication. -/
theorem split_runs {f k : Nat} {xs ys : List Span} {x y : Tape}
    (hx : Fits f k xs) (hy : Fits f k ys)
    (eq : runs f k xs ++ x = runs f k ys ++ y) : xs = ys ∧ x = y := by
  induction hx generalizing ys with
  | done =>
    cases hy with
    | done => exact ⟨rfl,eq⟩
    | step => omega
  | @step f k g n tail a b c d _ ih =>
    cases hy with
    | done => omega
    | @step _ _ g' n' tail' a' b' c' d' rest =>
      simp only [runs,List.append_assoc] at eq
      obtain ⟨eg,eq⟩ := split_field (by omega) eq
      subst g'
      obtain ⟨en,eq⟩ := split_field (by omega) eq
      have : n = n' := by omega
      subst n'
      obtain ⟨e,r⟩ := ih rest eq
      exact ⟨by rw [e],r⟩

def countBytes (extent k : Nat) := if extent > 0 then digits k else []

theorem split_support {extent k j : Nat} {xs ys : List Span} {x y : Tape}
    (a : k ≤ extent) (b : j ≤ extent)
    (hx : Fits (extent-k) k xs) (hy : Fits (extent-j) j ys)
    (eq : countBytes extent k ++ (runs (extent-k) k xs ++ x) =
          countBytes extent j ++ (runs (extent-j) j ys ++ y)) :
    k = j ∧ xs = ys ∧ x = y := by
  unfold countBytes at eq
  obtain ⟨e,rest⟩ := split_field (by omega) eq
  subst j
  exact ⟨rfl,split_runs hx hy rest⟩

/-- Cardinality at the instant a containing scope has promised nonemptiness.
This covers occupied sections and same-extent edits of a changed field. -/
theorem forced_positive_count (n : Nat) (hn : 0 < n) :
    (∀ a b : Nat, 0 < a → a ≤ n → 0 < b → b ≤ n → a = b) ↔ n = 1 := by
  constructor
  · intro h
    exact h n 1 hn (by omega) (by omega) hn
  · intro _ a b
    omega

theorem cl2_repeats_count : (∀ k : Nat, 0 < k → k ≤ 1 → k = 1) ∧
    countBytes 1 1 = [1] := by
  exact ⟨by omega, by simp [countBytes, digits]⟩

end Closure
