import NextDigit

/-! The smallest byte decisions for a fixed public tree. Keep the labels of
real alternatives. Contract a forced edge while retaining its effect.
Use a prefix-free question including any observable termination decision. -/
namespace Closure.Normal

abbrev Language := Tape → Prop

def branch (r : Language) (b : Nat) : Language := fun suffix => r (b::suffix)

def other (r : Language) (b : Nat) := ∃ c tail, c ≠ b ∧ r (c::tail)

open Classical in
/-- A mathematical specification of the emitted digits on a legal path.
Membership is a premise. This function never licenses a malformed path.
An implementation needs an effective domain such as the integer interval. -/
noncomputable def spell (r : Language) : Tape → Tape
  | [] => []
  | b::xs =>
    if other r b then b :: spell (branch r b) xs
    else spell (branch r b) xs

def image (r : Language) : Language := fun w => ∃ x, r x ∧ spell r x = w

def PrefixFree (r : Language) :=
  ∀ ⦃x t : Tape⦄, r x → r (x ++ t) → t = []

theorem word_free (lo hi : Nat) : PrefixFree (word lo hi) := by
  rintro _ t ⟨i,_,_,rfl⟩ ⟨j,_,_,e⟩
  exact (split_digits (n:=i) (m:=j) (x:=t) (y:=[]) (by simpa using e)).2

theorem subtree {r : Language} (h : PrefixFree r) (b : Nat) :
    PrefixFree (branch r b) := by
  intro x y a d
  exact h (x:=b::x) a d

theorem spell_append (r : Language) (u v : Tape) :
    spell r (u ++ v) = spell r u ++ spell (fun t => r (u ++ t)) v := by
  induction u generalizing r with
  | nil => rfl
  | cons b xs ih =>
    by_cases h : other r b <;>
      simp only [List.cons_append,spell,h,↓reduceIte,ih] <;> rfl

/-- Even in front of an arbitrary next field, a complete spelling
identifies its original path and consumes exactly its own bytes. -/
theorem spell_cancel {r : Language} (free : PrefixFree r) {x y u v : Tape}
    (hx : r x) (hy : r y) (e : spell r x ++ u = spell r y ++ v) :
    x = y ∧ u = v := by
  induction x generalizing r y with
  | nil =>
    have ynil : y = [] := free (x:=[]) hx hy
    subst y
    exact ⟨rfl,e⟩
  | cons b x ih =>
    cases y with
    | nil => cases free (x:=[]) (t:=b::x) hy hx
    | cons c y =>
      by_cases same : b = c
      · subst c
        have rest : spell (branch r b) x ++ u = spell (branch r b) y ++ v := by
          by_cases h : other r b <;> simpa [spell,h] using e
        obtain ⟨a,t⟩ := ih (subtree free b) hx hy rest
        exact ⟨by rw [a],t⟩
      · have left : other r b := ⟨c,y,Ne.symm same,hy⟩
        have right : other r c := ⟨b,x,same,hx⟩
        simp [spell,left,right,same] at e

def Branching (r : Language) :=
  ∀ p b t, r (p ++ b::t) → other (fun w => r (p ++ w)) b

/-- At every retained digit there is a different next digit with a complete
legal witness at exactly the same emitted prefix. -/
theorem branches (r : Language) : Branching (image r) := by
  rintro p b t ⟨x,hx,eq⟩
  induction x generalizing r p with
  | nil => cases p <;> cases eq
  | cons c xs ih =>
    by_cases alt : other r c
    · rw [spell] at eq
      simp only [alt,↓reduceIte] at eq
      cases p with
      | nil =>
        have cb := (List.cons.inj eq).1
        subst b
        obtain ⟨d,u,ne,ok⟩ := alt
        have alt' : other r d := ⟨c,xs,Ne.symm ne,hx⟩
        exact ⟨d,spell (branch r d) u,ne,d::u,ok,by simp [spell,alt']⟩
      | cons a p =>
        obtain ⟨ca,rest⟩ := List.cons.inj eq
        subst a
        obtain ⟨d,u,ne,y,ok,ey⟩ := ih (branch r c) p hx rest
        exact ⟨d,u,ne,c::y,ok,by simp [spell,alt,ey]⟩
    · simp only [spell,alt,↓reduceIte] at eq
      obtain ⟨d,u,ne,y,ok,ey⟩ := ih (branch r c) p hx eq
      exact ⟨d,u,ne,c::y,ok,by simp [spell,alt,ey]⟩

theorem already (r : Language) (hr : Branching r) {w : Tape} (h : r w) :
    spell r w = w := by
  induction w generalizing r with
  | nil => rfl
  | cons b t ih =>
    have a : other r b := hr [] b t h
    have child : Branching (branch r b) := by
      intro p c u sub
      exact hr (b::p) c u sub
    simp only [spell,a,↓reduceIte,ih _ child h]

theorem stable {r : Language} {w : Tape} (h : r w) :
    spell (image r) (spell r w) = spell r w :=
  already _ (branches r) ⟨w,h,rfl⟩

end Closure.Normal
