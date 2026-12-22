import Actions
import Cuts

/-! The ID boundary of a closure publication. Every byte in a control
and every byte of a value uses the same alphabet. A producer selects one
deterministic covering of each value. No optimality or probability law
is needed for the lifting argument. -/
namespace Closure.ID

open Normal
open Dictionary (expandTape)

abbrev Octets := List (Fin 256)
abbrev raw (x : Octets) : Tape := x.map Fin.val

variable {V : Nat}

structure Book (V : Nat) where
  atom : Fin 256 → Fin V
  word : Fin V → Tape
  bytes : ∀ b, word (atom b) = [b.val]
  progress : ∀ i, word i ≠ []
  leaf : Octets → List (Fin V)
  cover : ∀ x, expandTape word (leaf x) = raw x

/-- A concrete witness with exactly 256 actions for every source. -/
def literals : Book 256 where
  atom b := b
  word b := [b.val]
  bytes _ := rfl
  progress _ := by simp
  leaf x := x
  cover x := by
    induction x with
    | nil => rfl
    | cons _ _ ih => exact congrArg (List.cons _) ih

variable (d : Book V)

theorem atoms (x : Octets) : expandTape d.word (x.map d.atom) = raw x := by
  induction x with
  | nil => rfl
  | cons b x ih =>
    simp only [List.map_cons,expandTape,List.flatMap_cons,d.bytes,List.singleton_append]
    exact congrArg (List.cons _) ih

structure Part where
  control : Octets
  value : Octets

def wire (a : List Part) := a.flatMap (fun u => raw u.control ++ raw u.value)
def ids (a : List Part) := a.flatMap (fun u => u.control.map d.atom ++ d.leaf u.value)

theorem undo (a : List Part) : expandTape d.word (ids d a) = wire a := by
  induction a with
  | nil => rfl
  | cons u a ih =>
    have hc := atoms d u.control
    have hv := d.cover u.value
    simp only [expandTape,ids,wire,List.flatMap_cons,List.flatMap_append] at *
    rw [hc,hv,ih]

theorem layer (a b : List Part) :
    ids d (a ++ b) = ids d a ++ ids d b ∧ expandTape d.word (ids d a) = wire a :=
  ⟨List.flatMap_append,undo d a⟩

theorem nonempty {u : List (Fin V)} (empty : expandTape d.word u = []) : u = [] := by
  cases u with
  | nil => rfl
  | cons i _ =>
    rw [expandTape,List.flatMap_cons] at empty
    exact False.elim (d.progress i (List.append_eq_nil_iff.mp empty).1)

variable {L : Type} {p : Program L} {xs ys : List (Fact L)} {a b : List Part}

/-- A residual reader of an ordinary productive byte dialogue recovers
all facts, leaving an arbitrary further ID stream untouched in expansion. -/
theorem lift_read (h : Closure.Live p) (e : Emits p xs (wire a))
    {suffix : List (Fin V)} {r : Tape} :
    reads p (expandTape d.word (ids d a ++ suffix)) ys r ↔
      xs = ys ∧ expandTape d.word suffix = r := by
  rw [expandTape,List.flatMap_append]
  have w := undo d a
  unfold expandTape at w
  rw [w]
  exact reversal h e

/-- A publication cannot finish in the middle of another canonical
publication in the same environment. Even the empty expansion has a
unique spelling. No transport extent is required by the ID dialogue. -/
theorem separate (h : Closure.Live p) (x : Emits p xs (wire a)) (y : Emits p ys (wire b))
    {tail : List (Fin V)} (join : ids d a ++ tail = ids d b) :
    xs = ys ∧ tail = [] := by
  have r : reads p (expandTape d.word (ids d a ++ tail)) ys [] := by
    rw [join,undo]
    simpa using (reversal h y (ys:=ys) (u:=[]) (v:=[])).mpr ⟨rfl,rfl⟩
  obtain ⟨e,g⟩ := (lift_read d h x).mp r
  exact ⟨e,nonempty d g⟩

/-- Actual ID cuts can stop inside a value. Only the expanded prefix
has run. No byte of the remaining portion has been read. -/
theorem incremental {S : Type} (step : S → Nat → S) (initial : S)
    {left right : List (Fin V)} (cut : ids d a = left ++ right) :
    (expandTape d.word right).foldl step ((expandTape d.word left).foldl step initial) =
      (wire a).foldl step initial := by
  rw [← List.foldl_append,← List.flatMap_append,← cut]
  exact congrArg (fun w : Tape => w.foldl step initial) (undo d a)

/-- Consume just one ordinary ID at a time. -/
def push {S : Type} (step : S → Nat → S) (s : S) (i : Fin V) :=
  (d.word i).foldl step s

theorem pushes {S : Type} (step : S → Nat → S) (s : S) (t : List (Fin V)) :
    t.foldl (push d step) s = (expandTape d.word t).foldl step s := by
  induction t generalizing s with
  | nil => rfl
  | cons i t ih =>
    rw [List.foldl_cons,ih]
    unfold expandTape
    rw [List.flatMap_cons,List.foldl_append]
    rfl

theorem resume {S : Type} (step : S → Nat → S) (initial : S)
    {left right : List (Fin V)} (cut : ids d a = left ++ right) :
    right.foldl (push d step) (left.foldl (push d step) initial) =
      (wire a).foldl step initial := by
  rw [pushes,pushes]
  exact incremental d step initial cut

/-- The branch set only talks about legal outputs. Its existence does
not imply an inexpensive next-ID oracle for all free headers and scores. -/
def admits (legal : List Part → Prop) (seen : List (Fin V)) (i : Fin V) :=
  ∃ b, legal b ∧ seen ++ [i] <+: ids d b

def follows (permits : List (Fin V) → Fin V → Prop) (seen : List (Fin V)) :
    List (Fin V) → Prop
  | [] => True
  | i::rest => permits seen i ∧ follows permits (seen ++ [i]) rest

theorem reachable {legal : List Part → Prop} (ok : legal a)
    {permits : List (Fin V) → Fin V → Prop}
    (covers : ∀ u i, admits d legal u i → permits u i)
    {left right : List (Fin V)} (cut : ids d a = left ++ right) :
    follows permits left right := by
  induction right generalizing left with
  | nil => trivial
  | cons i rest ih =>
    have split : ids d a = left ++ [i] ++ rest := by simpa using cut
    exact ⟨covers left i ⟨a,ok,rest,split.symm⟩,ih split⟩

theorem witness {legal : List Part → Prop} {u : List (Fin V)} {i : Fin V}
    (live : admits d legal u i) :
    ∃ b rest, legal b ∧ ids d b = u ++ [i] ++ rest ∧
      follows (admits d legal) (u ++ [i]) rest := by
  obtain ⟨b,ok,rest,cut⟩ := live
  exact ⟨b,rest,ok,cut.symm,reachable d ok (fun _ _ h => h) cut.symm⟩

end Closure.ID
