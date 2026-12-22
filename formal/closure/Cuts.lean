import Composition
import Stages

/-! Stop a dependent dialogue after a public number of logical cuts.
A cut can follow several placements and values, or consume no bytes at
all. The observable trace includes inferred answers and control flow. -/
namespace Closure.Normal

variable {L : Type} {p : Program L}

/-- A public stopping rule. If fewer cuts exist, finish the dialogue. -/
def stopAt : Program L → Nat → Program L
  | _, 0 => .stop
  | .stop, _+1 => .stop
  | .cut v next, n+1 => .cut v (stopAt next n)
  | .ask q m size next, n+1 => .ask q m size (fun i => stopAt (next i) (n+1))
termination_by structural p _ => p

/-- Which facts were obtained by that time, including the cut itself. -/
def beforeCut : List (Fact L) → Nat → List (Fact L)
  | _, 0 => []
  | [], _+1 => []
  | .visible v :: xs, n+1 => .visible v :: beforeCut xs n
  | .recorded q i :: xs, n+1 => .recorded q i :: beforeCut xs (n+1)
termination_by structural xs _ => xs

theorem live_cut (h : Live p) (k : Nat) : Live (stopAt p k) := by
  induction h generalizing k with
  | stop => cases k <;> exact .stop
  | cut _ ih =>
    cases k with
    | zero => exact .stop
    | succ n => exact .cut (ih n)
  | ask pos _ ih =>
    cases k with
    | zero => exact .stop
    | succ n => exact .ask pos (fun i => ih i (n+1))

/-- Cutting the *program* gives a literal prefix of executing it in full.
The byte split is inferred without inspecting any subsequent answers. -/
theorem cut_prefix {xs : List (Fact L)} {w : Tape} (e : Emits p xs w) (k : Nat) :
    ∃ a b, w = a ++ b ∧ Emits (stopAt p k) (beforeCut xs k) a := by
  induction e generalizing k with
  | stop => cases k <;> exact ⟨[],[],rfl,.stop⟩
  | cut _ ih =>
    cases k with
    | zero => exact ⟨[],_,rfl,.stop⟩
    | succ n =>
      obtain ⟨a,b,rfl,g⟩ := ih n
      exact ⟨a,b,rfl,.cut g⟩
  | @ask q m size next xs t i _ ih =>
    cases k with
    | zero => exact ⟨[],_,rfl,.stop⟩
    | succ n =>
      obtain ⟨a,b,rfl,g⟩ := ih (n+1)
      exact ⟨put m i ++ a,b,(List.append_assoc _ _ _).symm,.ask i g⟩

/-- With a longer tape already in hand, read through exactly this cut.
No digit from the following group belongs to this prefix. -/
theorem cut_reversal {xs : List (Fact L)} {w : Tape} (h : Live p) (e : Emits p xs w) (k : Nat) :
    ∃ a b, w = a ++ b ∧ Emits (stopAt p k) (beforeCut xs k) a ∧
      ∀ u ys v, reads (stopAt p k) (a ++ u) ys v ↔ beforeCut xs k = ys ∧ u = v := by
  obtain ⟨a,b,eq,d⟩ := cut_prefix e k
  exact ⟨a,b,eq,d,fun _ _ _ => reversal (live_cut h k) d⟩

/-- Under a fixed productive program the byte prefix distinguishes exactly
the public facts through the cut. Arbitrary answers may follow it. -/
theorem cut_exact {X : Type} (h : Live p) (k : Nat)
    (facts : X → List (Fact L)) (bytes : X → Tape)
    (typed : ∀ x, Emits (stopAt p k) (beforeCut (facts x) k) (bytes x)) :
    ExactView (fun x => beforeCut (facts x) k) bytes := by
  have g := live_cut h k
  intro x y
  constructor
  · intro eq
    exact ((reversal g (typed x) (u:=[]) (v:=[])).mp
      ((reemit g).mpr ⟨_,typed y,by rw [eq]⟩)).1
  · intro eq
    obtain ⟨a,d,xw⟩ := (local_global g).mp (typed x)
    obtain ⟨b,f,yw⟩ := (local_global g).mp (typed y)
    rw [xw,yw,d.unique f eq]

/-- A requested view is exact iff its partition is the partition of all
facts already bound. Control metadata that splits a view matters too. -/
theorem cut_iff {X A : Type} (h : Live p) (k : Nat)
    (facts : X → List (Fact L)) (bytes : X → Tape)
    (typed : ∀ x, Emits (stopAt p k) (beforeCut (facts x) k) (bytes x)) (view : X → A) :
    ExactView view bytes ↔ ExactView view (fun x => beforeCut (facts x) k) := by
  have same := cut_exact h k facts bytes typed
  constructor
  · exact fun exactBytes x y => (same x y).symm.trans (exactBytes x y)
  · exact fun exactFacts x y => (same x y).trans (exactFacts x y)

end Closure.Normal
