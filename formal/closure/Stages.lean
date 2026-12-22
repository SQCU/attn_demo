import ReducedRecords

/-! Exact disclosure for successive public frontiers. A stage in the
example has one publicly identified section. Its site support can carry
the empty case itself. This uses the existing section grammar. -/
namespace Closure.Normal

/-- Equality of the partitions induced by a visible prefix and the promised
observation. Include public controls, lengths and side channels in P. -/
def ExactView {X A B : Type} (U : X → A) (P : X → B) :=
  ∀ x y, P x = P y ↔ U x = U y

theorem nested {X A B C D : Type} {u : X → A} {v : X → B} {p : X → C} {q : X → D}
    (first : ExactView u p) (later : ExactView v q)
    (recognize : ∀ x y, q x = q y → p x = p y) :
    ∀ x y, v x = v y → u x = u y :=
  fun x y eq => (first x y).mp (recognize x y ((later x y).mpr eq))

/-- The ordered list of stage identities and domains is public.
No future support is transmitted in the declaration. -/
def legalStages (c : Chart) (i : Nat) : List Rows → Prop
  | [] => i ≤ c.sections
  | x::xs => ready (c.extent i) (c.scalar i) x ∧ legalStages c (i+1) xs

def stages (c : Chart) (i : Nat) : List Rows → Tape
  | [] => []
  | x::xs => sectionBytes (c.extent i) (c.scalar i) x ++ stages c (i+1) xs

theorem append_stages (c : Chart) (i : Nat) (xs ys : List Rows) :
    stages c i (xs ++ ys) = stages c i xs ++ stages c (i+xs.length) ys := by
  induction xs generalizing i with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append,stages,ih,List.length_cons,List.append_assoc]
    rw [show i+1+xs.length=i+(xs.length+1) by omega]

theorem split_stages {c : Chart} {i : Nat} {xs ys : List Rows} {a b : Tape}
    (hx : legalStages c i xs) (hy : legalStages c i ys)
    (same : xs.length = ys.length) (eq : stages c i xs ++ a = stages c i ys ++ b) :
    xs = ys ∧ a = b := by
  induction xs generalizing ys i with
  | nil =>
    cases ys with
    | nil => exact ⟨rfl,eq⟩
    | cons => cases same
  | cons x xs ih =>
    cases ys with
    | nil => cases same
    | cons y ys =>
      simp only [stages,List.append_assoc] at eq
      obtain ⟨e,r⟩ := split_section hx.1 hy.1 eq
      obtain ⟨f,t⟩ := ih hx.2 hy.2 (by simpa using same) r
      exact ⟨by rw [e,f],t⟩

/-- The first k stage bytes distinguish exactly the first k ordered rows.
After those stages, arbitrarily different releases can follow. -/
theorem exact_stages {X : Type} (c : Chart) (front : X → List Rows) (k : Nat)
    (typed : ∀ x, legalStages c 0 (front x)) (count : ∀ x, (front x).length = k) :
    ExactView front (fun x => stages c 0 (front x)) := by
  intro x y
  change stages c 0 (front x) = stages c 0 (front y) ↔ front x = front y
  constructor
  · intro e
    exact (split_stages (typed x) (typed y) ((count x).trans (count y).symm)
      (a:=[]) (b:=[]) (by rw [e])).1
  · intro e
    rw [e]

open Recorded

/-- Retain each port and replace the instruction with the sole legal value. -/
def flags : Chart := {ports with scalar := fun _ => .coeff 1 0 false}
def rows := instructions.map Prod.snd
def presence := rows.map (fun xs => xs.map (fun x => (x.1,Coeff.pos 0)))

theorem admitted_flags : legalStages flags 0 presence := by
  simp [flags,ports,presence,rows,instructions,legalStages,ready,Inside,allowed,legal]

private theorem small {n : Nat} (h : n < 128) : digits n = [n] := by
  rw [digits]
  simp [h]

theorem presence_cuts :
    stages flags 0 (presence.take 1) = [1] ∧
    stages flags 0 (presence.take 2) = [1,2] ∧
    stages flags 0 presence = [1,2,2,0,1] := by
  simp [stages,flags,presence,rows,instructions,ports,sectionBytes,placement,countBytes,
    gaps,coalesce,prepend,runs,values,emit,width,Bool.toNat,send,small]

theorem instruction_cuts :
    stages ports 0 (rows.take 1) = [1,8] ∧
    stages ports 0 (rows.take 2) = [1,8,2,6,16] ∧
    stages ports 0 rows = [1,8,2,6,16,2,0,1,48,34] := by
  simp [stages,rows,instructions,ports,sectionBytes,placement,countBytes,
    gaps,coalesce,prepend,runs,values,emit,width,rank,Bool.toNat,send,small]

end Closure.Normal
