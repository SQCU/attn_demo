import Reachability
import Init.Data.Rat.Lemmas

/-! The local MinGram recurrence and the induced space of continuations.
Only the first comparison (number of IDs) is needed for minimality.
Tie scores determine a particular spelling, already fixed by the writer. -/
namespace Closure.ID
open Normal Dictionary

variable {V : Nat}

/-- The three local obligations of a suffix table. The last one charges
one ID for every matching edge, including the single-octet fallback. -/
structure Bellman (V : Nat) where
  atom : Fin 256 → Fin V
  text : Fin V → Octets
  single : ∀ b, text (atom b) = [b]
  progress : ∀ i, text i ≠ []
  path : Octets → List (Fin V)
  empty : path [] = []
  edge : ∀ x, x ≠ [] → ∃ i rest, x = text i ++ rest ∧ path x = i :: path rest
  relax : ∀ i rest, (path (text i ++ rest)).length ≤ (path rest).length + 1

namespace Bellman
variable (t : Bellman V)

theorem expansion (x : Octets) : (t.path x).flatMap t.text = x := by
  by_cases h : x = []
  · simp [h,t.empty]
  obtain ⟨i,r,eq,head⟩ := t.edge x h
  rw [head,List.flatMap_cons,expansion r]
  exact eq.symm
termination_by x.length
decreasing_by
  have positive := List.length_pos_iff.mpr (t.progress i)
  rw [eq,List.length_append]
  omega

theorem shortest (q : List (Fin V)) :
    (t.path (q.flatMap t.text)).length ≤ q.length := by
  induction q with
  | nil => simp [t.empty]
  | cons i q ih =>
    rw [List.flatMap_cons,List.length_cons]
    exact Nat.le_trans (t.relax i _) (Nat.succ_le_succ ih)

theorem bounded (x : Octets) : (t.path x).length ≤ x.length := by
  induction x with
  | nil => simp [t.empty]
  | cons b x ih =>
    have step := t.relax (t.atom b) x
    rw [t.single,List.singleton_append] at step
    exact Nat.le_trans step (Nat.succ_le_succ ih)

/-- The local recurrence discharges the leaf coverage hypothesis for
every finite string, even one containing no frequent compounds. -/
def book : Book V where
  atom := t.atom
  word i := raw (t.text i)
  bytes b := by simp [raw,t.single]
  progress i := by simpa [raw] using t.progress i
  leaf := t.path
  cover x := by
    have eq := congrArg raw (t.expansion x)
    simpa [raw,expandTape,List.map_flatMap] using eq

end Bellman

variable {L X : Type} {p : Program L}
variable (d : Book V) (encode : X → List Part)

/-- Under a fixed release convention each complete ID event names the
original observation. Recoverability of the parser's facts is essential. -/
theorem terminal (fact : X → List (Fact L))
    (recover : ∀ x y, fact x = fact y → x = y)
    (live : Closure.Live p) (emit : ∀ x, Emits p (fact x) (wire (encode x)))
    (x y : X) : ids d (encode x) <+: ids d (encode y) ↔ x = y := by
  constructor
  · rintro ⟨tail,h⟩
    exact recover x y (separate d live (emit x) (emit y) h).1
  · rintro rfl
    exact ⟨[],List.append_nil _⟩

/-- At a nonterminal prefix, the cylinder of possible observations is the
disjoint union of the next-ID cylinders. No frequency information enters. -/
theorem partition (u : List (Fin V)) (away : ∀ x, ids d (encode x) ≠ u) (x : X) :
    u <+: ids d (encode x) ↔
      ∃ i, u ++ [i] <+: ids d (encode x) ∧
        ∀ j, u ++ [j] <+: ids d (encode x) → i = j := by
  constructor
  · rintro ⟨tail,h⟩
    cases tail with
    | nil => exact False.elim (away x (by simpa using h.symm))
    | cons i tail =>
      have a : u ++ [i] <+: ids d (encode x) := ⟨tail,by simpa using h⟩
      refine ⟨i,a,fun j b => ?_⟩
      have eq : u ++ [i] = u ++ [j] := by
        rcases List.prefix_or_prefix_of_prefix a b with l | r
        · exact l.eq_of_length (by simp)
        · exact (r.eq_of_length (by simp)).symm
      simpa using eq
  · rintro ⟨i,⟨tail,h⟩,_⟩
    exact ⟨i::tail,by simpa using h⟩

/-- Use rational probabilities to make finite-path identities exact. -/
def weight (policy : List (Fin V) → Fin V → Rat)
    (seen : List (Fin V)) : List (Fin V) → Rat
  | [] => 1
  | i :: rest => policy seen i * weight policy (seen ++ [i]) rest

theorem positive (policy : List (Fin V) → Fin V → Rat)
    {seen suffix : List (Fin V)}
    (possible : follows (fun u i => 0 < policy u i) seen suffix) :
    0 < weight policy seen suffix := by
  induction suffix generalizing seen with
  | nil => rw [weight]; decide
  | cons i suffix ih =>
    rw [weight]
    exact Rat.mul_pos possible.1 (ih possible.2)

/-- Chain rule for the conditional law on a path. Its entire ID cost
telescopes to the probability of the observation given the prefix. -/
theorem conditional (mass : List (Fin V) → Rat) (seen suffix : List (Fin V))
    (supported : ∀ q, q <+: suffix → mass (seen ++ q) ≠ 0) :
    weight (fun u i => mass (u ++ [i]) / mass u) seen suffix =
      mass (seen ++ suffix) / mass seen := by
  induction suffix generalizing seen with
  | nil =>
    have nz := supported [] ⟨[],rfl⟩
    simp only [List.append_nil] at nz
    rw [weight,List.append_nil,Rat.div_def,Rat.mul_inv_cancel _ nz]
  | cons i tail ih =>
    have nz := supported [i] ⟨tail,rfl⟩
    have step := ih (seen ++ [i]) (by
      rintro q ⟨r,h⟩
      rw [List.append_assoc,List.singleton_append]
      exact supported (i::q) ⟨r,congrArg (List.cons i) h⟩)
    rw [weight,step,List.append_assoc,List.singleton_append,Rat.div_def,Rat.div_def,
        Rat.div_def,Rat.mul_comm (mass (seen ++ [i])),Rat.mul_assoc,
        ← Rat.mul_assoc (mass (seen ++ [i])),Rat.mul_comm (mass (seen ++ [i])),
        Rat.mul_assoc _ (mass (seen ++ [i])),Rat.mul_inv_cancel _ nz,Rat.mul_one,Rat.mul_comm]

end Closure.ID
