/-! Integer and coefficient semantics of enclosure_cursor.h and enclosure_changes.h.
Natural numbers model quantities that fit the declared machine bounds. -/
namespace Closure

abbrev Tape := List Nat

/-- Minimal little-endian base 128. -/
def digits (n : Nat) : Tape :=
  if n < 128 then [n] else (128 + n % 128) :: digits (n / 128)
termination_by n
decreasing_by omega

theorem digit_range (n b : Nat) (h : b ∈ digits n) : b < 256 := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    rw [digits] at h
    split at h
    · simp at h
      omega
    · rcases List.mem_cons.mp h with h | h
      · omega
      · exact ih _ (by omega) h

/-- One number determines both its value and where the next question starts. -/
theorem split_digits {n m : Nat} {x y : Tape}
    (h : digits n ++ x = digits m ++ y) : n = m ∧ x = y := by
  induction n using Nat.strongRecOn generalizing m with
  | ind n ih =>
    rw [digits.eq_def n, digits.eq_def m] at h
    split at h <;> split at h <;> simp only [List.cons_append, List.nil_append,
      List.cons.injEq] at h
    · exact h
    · omega
    · omega
    · obtain ⟨low, tail⟩ := h
      obtain ⟨high, rest⟩ := ih (n/128) (by omega) tail
      exact ⟨by omega, rest⟩

/-- Positive and negative store magnitude minus one. A measured zero has
its own constructor and is never used for an absent site. -/
inductive Coeff where
  | pos (k : Nat)
  | neg (k : Nat)
  | zero
  deriving DecidableEq

def legal (p m : Nat) (observe : Bool) : Coeff → Prop
  | .pos k => k < p
  | .neg k => k < m
  | .zero => observe = true

def width (p m : Nat) (o : Bool) := p + m + o.toNat

def rank (p m : Nat) (o : Bool) : Coeff → Nat
  | .pos k => k + min k m + o.toNat
  | .neg k => k + min (k+1) p + o.toNat
  | .zero => 0

def fromRank (p m : Nat) (o : Bool) (i : Nat) : Coeff :=
  let j := i - o.toNat
  let half := min p m
  if i < o.toNat then .zero
  else if j < 2 * half then
    if j % 2 = 0 then .pos (j/2) else .neg (j/2)
  else if p > m then .pos (j-half) else .neg (j-half)

theorem rank_in_range {p m : Nat} {o : Bool} {v : Coeff} (h : legal p m o v) :
    rank p m o v < width p m o := by
  cases v <;> cases o <;> simp [rank, legal, width, Bool.toNat] at * <;> omega

theorem recover {p m : Nat} {o : Bool} {v : Coeff} (h : legal p m o v) :
    fromRank p m o (rank p m o v) = v := by
  cases v <;> cases o <;> simp [rank, legal, fromRank, Bool.toNat] at * <;>
    (repeat' split) <;> first | omega | congr 1 <;> omega

theorem rerank {p m i : Nat} {o : Bool} (h : i < width p m o) :
    legal p m o (fromRank p m o i) ∧ rank p m o (fromRank p m o i) = i := by
  cases o <;> simp [width, fromRank, Bool.toNat] at * <;>
    (repeat' split) <;> simp [rank, legal, Bool.toNat] <;> omega

end Closure
