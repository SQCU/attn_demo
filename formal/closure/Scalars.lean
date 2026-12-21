import Reader
import Section

/-! Recognition of the three scalar domains and sequential reading with a
previously determined list of addresses. -/
namespace Closure

def readScalar (s : Scalar) (w : Tape) (x : Coeff) (t : Tape) : Prop :=
  match s with
  | .coeff p m o =>
    ∃ i, i < width p m o ∧ consume (width p m o ≠ 1) i w t ∧ x = fromRank p m o i
  | .octet =>
    ∃ b : Nat, 0 < b ∧ b < 256 ∧ w = b :: t ∧
      x = if b < 128 then .pos (b-1) else .neg (255-b)

theorem scalar_iff {s : Scalar} {w t : Tape} {x : Coeff} :
    readScalar s w x t ↔ allowed s x ∧ w = emit s x ++ t := by
  cases s with
  | coeff p m o =>
    constructor
    · rintro ⟨i,bound,c,rfl⟩
      obtain ⟨ok,r⟩ := rerank bound
      refine ⟨ok,?_⟩
      simpa [emit,send,r] using consumed.mp c
    · rintro ⟨ok,rfl⟩
      exact ⟨_,rank_in_range ok,consumed.mpr (by simp [emit,send]),(recover ok).symm⟩
  | octet =>
    constructor
    · rintro ⟨b,lo,hi,rfl,rfl⟩
      split <;> simp [emit,raw,allowed,legal] <;> omega
    · rintro ⟨ok,rfl⟩
      cases x with
      | zero => cases ok
      | pos k =>
        have small : k < 127 := ok
        refine ⟨k+1,by omega,by omega,rfl,?_⟩
        simp [show k+1 < 128 by omega]
      | neg k =>
        have small : k < 128 := ok
        refine ⟨255-k,by omega,by omega,rfl,?_⟩
        simp only [show ¬255-k < 128 by omega,↓reduceIte]
        exact congrArg Coeff.neg (by omega)

/-- Bind the continuation of each successful read to the next address. -/
inductive Scan {A X : Type} (step : A → Tape → X → Tape → Prop) :
    List A → Tape → List X → Tape → Prop
  | done {w} : Scan step [] w [] w
  | next {a w x r as xs t} (one : step a w x r) (more : Scan step as r xs t) :
      Scan step (a::as) w (x::xs) t

theorem scan_iff {A X : Type} {step : A → Tape → X → Tape → Prop}
    {good : X → Prop} {addr : X → A} {put : X → Tape}
    (law : ∀ {a w x t}, step a w x t ↔ good x ∧ a = addr x ∧ w = put x ++ t)
    {as : List A} {xs : List X} {w t : Tape} :
    Scan step as w xs t ↔ (∀ x ∈ xs, good x) ∧ as = xs.map addr ∧ w = xs.flatMap put ++ t := by
  constructor
  · intro r
    induction r with
    | done => simp
    | next one _ ih =>
      obtain ⟨g,rfl,rfl⟩ := law.mp one
      simpa [g,ih.2.1,ih.2.2] using ih.1
  · rintro ⟨ok,rfl,rfl⟩
    induction xs with
    | nil => exact .done
    | cons x xs ih =>
      rw [List.map_cons,List.flatMap_cons,List.append_assoc]
      exact .next (law.mpr ⟨ok x (by simp),rfl,rfl⟩)
        (ih (fun y h => ok y (by simp [h])))

def readValues (s : Scalar) :=
  Scan (fun i w (e : Row Coeff) t => i = e.1 ∧ readScalar s w e.2 t)

theorem values_iff {s : Scalar} {sites : List Nat} {w t : Tape} {xs : Rows} :
    readValues s sites w xs t ↔
      (∀ x ∈ xs, allowed s x.2) ∧ sites = xs.map Prod.fst ∧ w = values s xs ++ t := by
  apply scan_iff (good:=fun x : Row Coeff => allowed s x.2) (addr:=Prod.fst)
    (put:=fun x => emit s x.2)
  intro i w x t
  rw [scalar_iff,and_left_comm]

end Closure
