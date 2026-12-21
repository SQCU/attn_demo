import Positions

/-! Recognition of complete minimal unsigned integers. A failed read here
means no complete accepted field on this input. It does not identify
incomplete and malformed prefixes in the operational receiver. -/
namespace Closure

def readDigits : Tape → Option (Nat × Tape)
  | [] => none
  | b :: bs =>
    if b < 128 then some (b,bs)
    else if b < 256 then
      match readDigits bs with
      | some (q,tail) => if q = 0 then none else some (b-128 + 128*q,tail)
      | none => none
    else none

theorem read_written (n : Nat) (tail : Tape) :
    readDigits (digits n ++ tail) = some (n,tail) := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    rw [digits]
    split
    · rename_i low
      simp [readDigits,low]
    · have h := ih (n/128) (by omega)
      have a : ¬128+n%128 < 128 := by omega
      have b : 128+n%128 < 256 := by omega
      have c : n/128 ≠ 0 := by omega
      simp only [List.cons_append,readDigits,a,b,c,h,↓reduceIte]
      congr 2
      omega

theorem write_read {t tail : Tape} {n : Nat} (r : readDigits t = some (n,tail)) :
    digits n ++ tail = t := by
  induction t generalizing n with
  | nil => cases r
  | cons b bs ih =>
    rw [readDigits] at r
    split at r
    · rename_i h
      injection r with e
      cases e
      rw [digits]
      simp [h]
    · split at r
      · cases hq : readDigits bs with
        | none => simp [hq] at r
        | some pair =>
          rcases pair with ⟨q,rest⟩
          simp only [hq] at r
          split at r
          · contradiction
          · injection r with e
            obtain ⟨en,et⟩ := Prod.mk.inj e
            subst rest
            have h := ih hq
            rw [digits,show n%128 = b-128 by omega, show n/128 = q by omega]
            simp only [show ¬n < 128 by omega,↓reduceIte,
                       show 128+(b-128) = b by omega,List.cons_append,h]
      · contradiction

def read64 (t : Tape) :=
  (readDigits t).filter (fun z => decide (z.1 < 2^64))

theorem read64_iff {t tail : Tape} {n : Nat} :
    read64 t = some (n,tail) ↔ n < 2^64 ∧ t = digits n ++ tail := by
  constructor
  · intro e
    unfold read64 at e
    cases h : readDigits t with
    | none => simp [h] at e
    | some pair =>
      rcases pair with ⟨q,u⟩
      by_cases fit : q < 2^64
      · simp [h,Option.filter,fit] at e
        obtain ⟨rfl,rfl⟩ := e
        exact ⟨fit,(write_read h).symm⟩
      · simp [h,Option.filter,fit] at e
  · rintro ⟨fit,rfl⟩
    simp [read64,read_written,Option.filter,fit]

private theorem separated (g h : Nat) (ss : List Span) :
    prepend g (prepend (h+1) ss) = ⟨g,1⟩ :: prepend h ss := by
  cases ss with
  | nil => rfl
  | cons s tail =>
    rcases s with ⟨j,_⟩
    cases j <;> rfl

/-- Undo the reader's mandatory separator. -/
private theorem rebuild (g len : Nat) (ss : List Span) (h : 0 < len)
    (ih : coalesce (expand ss) = ss) :
    coalesce (expand (⟨g,len⟩ :: ss)) = ⟨g,len⟩ :: ss := by
  induction len generalizing g with
  | zero => omega
  | succ n step =>
    cases n with
    | zero =>
      cases ss with
      | nil => rfl
      | cons s tail =>
        rw [expand]
        simp only [Nat.sub_self,List.replicate_zero,List.nil_append,expand,separate]
        rw [coalesce,coalesce,separated]
        simp only [expand,coalesce] at ih
        exact congrArg (List.cons ⟨g,1⟩) ih
    | succ m =>
      have prev := step 0 (by omega)
      simp only [expand,Nat.add_sub_cancel] at prev ⊢
      rw [List.replicate_succ,List.cons_append,coalesce,prev,prepend]

theorem coalesce_expand {f k : Nat} {ss : List Span} (r : Fits f k ss) :
    coalesce (expand ss) = ss := by
  induction r with
  | done => rfl
  | step _ live _ _ _ ih => exact rebuild _ _ _ live ih

end Closure
