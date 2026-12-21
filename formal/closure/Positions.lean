import Support

/-! Relate actual sparse ordinals to CL2 maximal runs without expanding the
complement. The intermediate list has exactly one gap per occupied site. -/
namespace Closure

/-- Each step consumes one site, and all later sites start after it. -/
def Inside (start limit : Nat) : List Nat → Prop
  | [] => start ≤ limit
  | i :: is => start ≤ i ∧ Inside (i+1) limit is

def gaps (start : Nat) : List Nat → List Nat
  | [] => []
  | i :: is => (i-start) :: gaps (i+1) is

def sites (start : Nat) : List Nat → List Nat
  | [] => []
  | g :: gs => (start+g) :: sites (start+g+1) gs

theorem gaps_inverse {a n : Nat} {xs : List Nat} (h : Inside a n xs) :
    sites a (gaps a xs) = xs := by
  induction xs generalizing a with
  | nil => rfl
  | cons i is ih =>
    obtain ⟨lo,hi⟩ := h
    simp only [gaps,sites,Nat.add_sub_of_le lo,ih hi]

theorem gap_budget {a n : Nat} {xs : List Nat} (h : Inside a n xs) :
    (gaps a xs).sum + xs.length + a ≤ n := by
  induction xs generalizing a with
  | nil => simpa [gaps] using (show a ≤ n from h)
  | cons i is ih =>
    obtain ⟨lo,hi⟩ := h
    have := ih hi
    simp only [gaps,List.sum_cons,List.length_cons]
    omega

theorem gap_length (a : Nat) (xs : List Nat) : (gaps a xs).length = xs.length := by
  induction xs generalizing a <;> simp_all [gaps]

/-- A zero gap extends the adjacent run. At a positive gap exactly one
unoccupied site is implicit between maximal runs. -/
def prepend (g : Nat) : List Span → List Span
  | [] => [⟨g,1⟩]
  | ⟨0,n⟩ :: tail => ⟨g,n+1⟩ :: tail
  | ⟨h+1,n⟩ :: tail => ⟨g,1⟩ :: ⟨h,n⟩ :: tail

def coalesce : List Nat → List Span
  | [] => []
  | g :: gs => prepend g (coalesce gs)

def separate : List Nat → List Nat
  | [] => []
  | h :: hs => (h+1) :: hs

def expand : List Span → List Nat
  | [] => []
  | s :: tail => s.gap :: (List.replicate (s.len-1) 0 ++ separate (expand tail))

theorem prepend_fits {f k : Nat} {ss : List Span} (h : Fits f k ss) (g : Nat) :
    Fits (g+f) (k+1) (prepend g ss) := by
  cases h with
  | done => exact .step (by omega) (by omega) (by omega) (by omega) .done
  | @step f k j n tail a b c d rest =>
    cases j with
    | zero =>
      rw [prepend]
      apply Fits.step (by omega) (by omega) (by omega) (by omega)
      simpa using rest
    | succ j =>
      rw [prepend]
      apply Fits.step (by omega) (by omega) (by omega) (by omega)
      apply Fits.step (by omega) b (by omega) (by omega)
      rw [show g+f-g-1-j-1 = f-(j+1)-1 by omega,show k+1-1-n = k-n by omega]
      exact rest

theorem coalesce_fits {gs : List Nat} {f : Nat} (h : gs.sum ≤ f) :
    Fits f gs.length (coalesce gs) := by
  induction gs generalizing f with
  | nil => exact .done
  | cons g gs ih =>
    rw [List.sum_cons] at h
    have r := prepend_fits (ih (f:=f-g) (by omega)) g
    rw [Nat.add_sub_of_le (by omega : g ≤ f)] at r
    exact r

theorem expand_prepend {f k : Nat} {ss : List Span} (h : Fits f k ss) (g : Nat) :
    expand (prepend g ss) = g :: expand ss := by
  cases h with
  | done => rfl
  | @step _ _ j n tail a b c d rest =>
    cases j with
    | zero =>
      simp only [prepend,expand,Nat.add_sub_cancel]
      cases n with
      | zero => omega
      | succ n => simp [List.replicate_succ]
    | succ j => simp [prepend,expand,separate]

theorem expand_coalesce (gs : List Nat) : expand (coalesce gs) = gs := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    rw [coalesce,expand_prepend (coalesce_fits (Nat.le_refl gs.sum)),ih]

def placement (extent : Nat) (xs : List Nat) : Tape :=
  countBytes extent xs.length ++
    runs (extent-xs.length) xs.length (coalesce (gaps 0 xs))

theorem placement_fits {n : Nat} {xs : List Nat} (h : Inside 0 n xs) :
    Fits (n-xs.length) xs.length (coalesce (gaps 0 xs)) := by
  have b := gap_budget h
  have r := coalesce_fits (f:=n-xs.length) (gs:=gaps 0 xs) (by omega)
  rwa [gap_length] at r

theorem split_placement {n : Nat} {xs ys : List Nat} {u v : Tape}
    (x : Inside 0 n xs) (y : Inside 0 n ys)
    (eq : placement n xs ++ u = placement n ys ++ v) :
    xs = ys ∧ u = v := by
  have bx := gap_budget x
  have by' := gap_budget y
  simp only [placement,List.append_assoc] at eq
  obtain ⟨_,same,tail⟩ := split_support (by omega) (by omega)
    (placement_fits x) (placement_fits y) eq
  have e := congrArg (fun ss => sites 0 (expand ss)) same
  simp only [expand_coalesce,gaps_inverse x,gaps_inverse y] at e
  exact ⟨e,tail⟩

end Closure
