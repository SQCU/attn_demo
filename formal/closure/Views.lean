/-! Observation equivalence is defined independently of a byte spelling.
A row is an address and a value. A view denotes a restriction of a partial
map. No claim of equality between independent fits or changed declarations. -/
namespace Closure
variable {V : Type}

abbrev Row (V : Type) := Nat × V

def earlier (a b : Row V) := decide (a.1 ≤ b.1)

def normalize (xs : List (Row V)) := xs.mergeSort earlier

/-- A public address has one binding. Input frames additionally exclude
duplicate assignments even if the assigned value is identical. -/
def Functional (xs : List (Row V)) :=
  ∀ a b, a ∈ xs → b ∈ xs → a.1 = b.1 → a = b

theorem ordered (xs : List (Row V)) :
    (normalize xs).Pairwise (fun a b => a.1 ≤ b.1) := by
  have h := List.pairwise_mergeSort (le:=@earlier V)
    (by intros; simp [earlier] at *; omega)
    (by intros; simp [earlier]; omega) xs
  simpa [normalize,earlier] using h

theorem permutation_iff {xs ys : List (Row V)} (hx : Functional xs) :
    normalize xs = normalize ys ↔ xs.Perm ys := by
  have f := List.mergeSort_perm xs earlier
  have g := List.mergeSort_perm ys earlier
  constructor
  · intro eq
    apply f.symm.trans
    change (normalize xs).Perm ys
    rw [eq]
    exact g
  · intro p
    refine List.Perm.eq_of_pairwise ?_ (ordered xs) (ordered ys)
      (f.trans (p.trans g.symm))
    intro a b m n ab ba
    exact hx _ _ (f.subset m) (p.symm.subset (g.subset n)) (Nat.le_antisymm ab ba)

theorem idempotent (xs : List (Row V)) :
    normalize (normalize xs) = normalize xs := by
  apply List.mergeSort_of_pairwise
  simpa [earlier] using ordered xs

/-- The changed octets of a fixed field are exactly the differences from
the inherited field, extended or cropped to the new declared extent. -/
theorem undo_edit (old new : Nat) : old ^^^ (old ^^^ new) = new := by
  rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]

theorem edit_support (old new : Nat) : old ^^^ new = 0 ↔ old = new := by
  constructor
  · intro h
    have u := undo_edit old new
    rwa [h, Nat.xor_zero] at u
  · rintro rfl
    exact Nat.xor_self _

variable {A : Type}

abbrev View (A V : Type) := A → Option V

/-- A settled absence (none) and an occupied zero (some 0) differ. An open
question belongs to the continuation, outside this settled domain. -/
def project (p : A → Bool) (x : View A V) : View A V :=
  fun a => if p a then x a else none

def join (x y : View A V) : View A V := fun a => (x a).or (y a)

/-- Same inherited observation. Arbitrary conflicts are excluded. -/
theorem restrict_twice (p q : A → Bool) (x : View A V) :
    project p (project q x) = project (fun a => p a && q a) x := by
  funext a
  cases hp : p a <;> cases hq : q a <;> simp [project,hp,hq]

theorem combine (p q : A → Bool) (x : View A V) :
    join (project p x) (project q x) = project (fun a => p a || q a) x := by
  funext a
  cases hp : p a <;> cases hq : q a <;> cases hx : x a <;> simp [join,project,hp,hq,hx]

theorem commute (p q : A → Bool) (x : View A V) :
    join (project p x) (project q x) = join (project q x) (project p x) := by
  rw [combine, combine]
  simp only [Bool.or_comm]

def ClosedUnder (depends : A → A → Prop) (p : A → Bool) :=
  ∀ a b, depends a b → p a = true → p b = true

theorem closed_views {r : A → A → Prop} {p q : A → Bool}
    (hp : ClosedUnder r p) (hq : ClosedUnder r q) :
    ClosedUnder r (fun a => p a && q a) ∧ ClosedUnder r (fun a => p a || q a) := by
  constructor
  · intro a b ab
    simp only [Bool.and_eq_true]
    exact fun h => ⟨hp a b ab h.1,hq a b ab h.2⟩
  · intro a b ab
    simp only [Bool.or_eq_true]
    exact fun h => h.imp (hp a b ab) (hq a b ab)

theorem depth_closed {r : A → A → Prop} {depth : A → Nat}
    (earlierDepth : ∀ a b, r a b → depth b ≤ depth a) (level : Nat) :
    ClosedUnder r (fun a => decide (depth a ≤ level)) := by
  intro a b ab
  simp only [decide_eq_true_eq]
  exact Nat.le_trans (earlierDepth a b ab)

theorem depth_meet (depth : A → Nat) (i j : Nat) (x : View A V) :
    project (fun a => decide (depth a ≤ i)) (project (fun a => decide (depth a ≤ j)) x) =
    project (fun a => decide (depth a ≤ min i j)) x := by
  rw [restrict_twice]
  funext a
  simp [project,Nat.le_min]

end Closure
