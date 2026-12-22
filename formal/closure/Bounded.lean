import Branches

/-! Executable specialization of the public residual language to integer
intervals. Only the quotient bounds and the next digit are required. -/
namespace Closure.Normal

/-- These subtractions match the unsigned native implementation. -/
theorem safe_quotient (lo hi d : Nat) :
    lowerQ lo d = (if lo > d then 1+(lo-d-1)/128 else 1) ∧
    upperQ hi d = (if hi ≥ d then (hi-d)/128 else 0) := by
  unfold lowerQ upperQ
  split <;> split <;> omega

private theorem low_digit (n : Nat) : ∃ b t, digits n = b::t ∧ b%128 = n%128 := by
  rw [digits]
  split
  · exact ⟨_,_,rfl,rfl⟩
  · exact ⟨_,_,rfl,by omega⟩

/-- Two consecutive possible integers always have distinct first digits.
Thus a forced leading digit means the entire residual integer is forced. -/
theorem branching_iff {lo hi b : Nat} {t : Tape} (legal : word lo hi (b::t)) :
    other (word lo hi) b ↔ lo < hi := by
  constructor
  · rintro ⟨c,u,ne,k,a,d,e⟩
    obtain ⟨j,p,q,f⟩ := legal
    by_cases eq : k = j
    · rw [eq,← f] at e
      exact False.elim (ne (List.cons.inj e).1)
    omega
  · intro h
    obtain ⟨c,u,ec,mc⟩ := low_digit lo
    obtain ⟨d,v,ed,md⟩ := low_digit (lo+1)
    by_cases same : b = c
    · exact ⟨d,v,by omega,lo+1,by omega,h,ed.symm⟩
    · exact ⟨c,u,Ne.symm same,lo,by omega,by omega,ec.symm⟩

theorem sole_word {r : Language} {w : Tape} (ok : r w) (only : ∀ y, r y → y = w) :
    spell r w = [] := by
  cases e : spell r w with
  | nil => rfl
  | cons b t =>
    obtain ⟨c,u,ne,y,hy,ey⟩ := branches r [] b t ⟨w,ok,e⟩
    rw [only y hy] at ey
    exact False.elim (ne (List.cons.inj (ey.symm.trans e)).1)

def bounded (lo hi : Nat) : Tape → Tape
  | [] => []
  | b::t => if lo=hi then [] else if b<128 then [b] else
      b::bounded (lowerQ lo (b-128)) (upperQ hi (b-128)) t

theorem bounded_eq {lo hi : Nat} {w : Tape} (h : word lo hi w) :
    bounded lo hi w = spell (word lo hi) w := by
  induction w generalizing lo hi with
  | nil => rfl
  | cons b t ih =>
    by_cases eq : lo=hi
    · have only : ∀ y, word lo hi y → y = b::t := by
        rintro y ⟨k,a,d,rfl⟩
        obtain ⟨n,p,q,e⟩ := h
        rw [show k=n by omega,← e]
      rw [sole_word h only]
      simp only [bounded,eq,↓reduceIte]
    have alt : other (word lo hi) b := by
      apply (branching_iff h).mpr
      obtain ⟨_,_,_,_⟩ := h
      omega
    simp only [bounded,eq,spell,alt,↓reduceIte]
    split
    · rename_i small
      obtain ⟨_,_,rfl⟩ := (terminal small).mp h
      rfl
    · have small : b-128 < 128 := by
        obtain ⟨k,_,_,e⟩ := h
        have bound := digit_range k b (by rw [← e]; simp)
        omega
      have sub : branch (word lo hi) b =
          word (lowerQ lo (b-128)) (upperQ hi (b-128)) := by
        funext s
        apply propext
        simpa only [branch,show 128+(b-128)=b by omega] using
          (continuation (lo:=lo) (hi:=hi) (t:=s) small)
      have ht : branch (word lo hi) b t := h
      rw [sub] at ht ⊢
      rw [ih ht]

end Closure.Normal
