import NormalForm

/-! A pending minimal unsigned integer can be described by the closed
interval of its remaining quotients. The criterion below is exact when
every member of that interval has a legal continuation. -/
namespace Closure.Normal

def word (lo hi : Nat) (w : Tape) :=
  ∃ n : Nat, lo ≤ n ∧ n ≤ hi ∧ w = digits n

def possible (lo hi byte : Nat) := ∃ rest, word lo hi (byte :: rest)

def lowerQ (lo d : Nat) := max 1 ((lo+127-d)/128)
def upperQ (hi d : Nat) := (hi-d)/128

theorem quotient {lo hi d q : Nat} (small : d < 128) :
    lowerQ lo d ≤ q ∧ q ≤ upperQ hi d ↔
      1 ≤ q ∧ lo ≤ d+128*q ∧ d+128*q ≤ hi := by
  unfold lowerQ upperQ
  omega

theorem terminal {lo hi b : Nat} {t : Tape} (small : b < 128) :
    word lo hi (b::t) ↔ lo ≤ b ∧ b ≤ hi ∧ t = [] := by
  constructor
  · rintro ⟨n,a,c,h⟩
    rw [digits] at h
    split at h <;> simp only [List.cons.injEq] at h
    · exact ⟨by omega,by omega,h.2⟩
    · omega
  · rintro ⟨a,c,rfl⟩
    exact ⟨b,a,c,by rw [digits]; simp [small]⟩

/-- After a continuation octet the residual language is precisely another
minimal integer language. Its lower bound excludes a redundant high zero. -/
theorem continuation {lo hi d : Nat} {t : Tape} (small : d < 128) :
    word lo hi ((128+d)::t) ↔ word (lowerQ lo d) (upperQ hi d) t := by
  constructor
  · rintro ⟨n,a,c,h⟩
    rw [digits] at h
    split at h <;> simp only [List.cons.injEq] at h
    · omega
    · have bounds := (quotient (lo:=lo) (hi:=hi) (q:=n/128) small).mpr (by omega)
      exact ⟨n/128,bounds.1,bounds.2,h.2⟩
  · rintro ⟨q,a,c,rfl⟩
    obtain ⟨live,low,high⟩ := (quotient small).mp ⟨a,c⟩
    refine ⟨d+128*q,low,high,?_⟩
    rw [digits.eq_def (d+128*q)]
    simp only [show ¬ d+128*q < 128 by omega,↓reduceIte,
      show (d+128*q)%128=d by omega,show (d+128*q)/128=q by omega]

theorem next_iff {lo hi b : Nat} (byte : b < 256) :
    possible lo hi b ↔
      if b < 128 then lo ≤ b ∧ b ≤ hi else lowerQ lo (b-128) ≤ upperQ hi (b-128) := by
  split
  · rename_i small
    simp [possible,terminal small]
  · have d : b-128 < 128 := by omega
    have eq : ∀ t, word lo hi (b::t) ↔ word (lowerQ lo (b-128)) (upperQ hi (b-128)) t := by
      intro t
      simpa only [show 128+(b-128)=b by omega] using
        (continuation (lo:=lo) (hi:=hi) (t:=t) d)
    simp only [possible,eq]
    constructor
    · rintro ⟨_,_,a,c,_⟩
      omega
    · intro h
      exact ⟨_,_,Nat.le_refl _,h,rfl⟩

theorem first_two_counts {b : Nat} (byte : b < 256) :
    (possible 1 1 b ↔ b = 1) ∧ (possible 1 2 b ↔ b = 1 ∨ b = 2) := by
  rw [next_iff byte,next_iff byte]
  unfold lowerQ upperQ
  split <;> omega

theorem high_bit {hi : Nat} : possible 0 hi 128 ↔ 128 ≤ hi := by
  rw [next_iff (by decide : 128 < 256)]
  simp [lowerQ,upperQ]
  omega

/-- Any digit admitted in a productive program has an actual extension.
The definition inspects the language after this digit, rather than the
transport cursor's request for a byte. -/
def nextLive {L : Type} (p : Program L) (seen : Tape) (b : Nat) :=
  ∃ xs t, residual p (seen ++ [b]) xs t

theorem live_iff {L : Type} {p : Program L} {seen : Tape} {b : Nat} :
    nextLive p seen b ↔ ∃ xs t, residual p seen xs (b::t) := by
  simp [nextLive,fragment]

end Closure.Normal
