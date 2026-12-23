import Cuts

/-! Measurement of a promised view and of the residual action language.
The domain X is fixed independently of the machine being observed.
Missing observations have their own coverage obligation. -/
namespace Closure.Observation
open Normal

variable {X V Z I : Type}

/-- A baseline must be a legal source in the very same class. -/
structure Representatives (view : X → V) where
  choose : X → X
  keeps : ∀ x, view (choose x) = view x
  shared : ∀ x y, view x = view y → choose x = choose y

/-- One comparison per member to its own representative, followed by
injectivity on the representatives, suffices even for a dependent view. -/
theorem representatives_iff (view : X → V) (seen : X → Z) (r : Representatives view) :
    ExactView view seen ↔
      (∀ x, seen x = seen (r.choose x)) ∧
      (∀ x y, seen (r.choose x) = seen (r.choose y) → view x = view y) := by
  constructor
  · intro h
    refine ⟨fun x => (h _ _).mpr (r.keeps x).symm, ?_⟩
    intro x y eq
    exact (r.keeps x).symm.trans (((h _ _).mp eq).trans (r.keeps y))
  · rintro ⟨same,apart⟩ x y
    constructor
    · intro eq
      exact apart x y ((same x).symm.trans (eq.trans (same y)))
    · intro eq
      exact (same x).trans ((congrArg seen (r.shared x y eq)).trans (same y).symm)

/-- In a live dialogue we can measure on the facts, including silent
bindings, even when two logical cuts have the same byte offset. -/
theorem at_cut {L : Type} {p : Program L} (live : Live p) (k : Nat)
    (facts : X → List (Fact L)) (wire : X → Tape)
    (typed : ∀ x, Emits (stopAt p k) (beforeCut (facts x) k) (wire x))
    (view : X → V) (r : Representatives view) :
    ExactView view wire ↔
      (∀ x, beforeCut (facts x) k = beforeCut (facts (r.choose x)) k) ∧
      (∀ x y, beforeCut (facts (r.choose x)) k = beforeCut (facts (r.choose y)) k →
        view x = view y) :=
  (cut_iff live k facts wire typed view).trans (representatives_iff view _ r)

/-- Prefixes and alternatives come from the reference language. A stop
is a possible outcome at a prefix, never an invented ID in the alphabet. -/
def viable (ref : X → List I) (p : List I) := ∃ x, p <+: ref x
def branch (ref : X → List I) (p : List I) : Option I → Prop
  | none => ∃ x, ref x = p
  | some i => viable ref (p ++ [i])

/-- A missing row cannot count as an empty row. Coverage concerns every
viable reference prefix, including one the implementation cannot reach. -/
structure Rows (ref : X → List I) (measured : List I → Prop)
    (offers : List I → Option I → Prop) : Prop where
  coverage : ∀ p, viable ref p → measured p
  agreement : ∀ p, measured p → viable ref p → ∀ a, offers p a ↔ branch ref p a

/-- A physical run starts empty and advances by one offered ID. -/
inductive Walk (offers : List I → Option I → Prop) : List I → Prop
  | start : Walk offers []
  | advance {p i} : Walk offers p → offers p (some i) → Walk offers (p ++ [i])

variable {ref : X → List I} {measured : List I → Prop}
    {offers : List I → Option I → Prop}

private theorem earlier {p q : List I} (ok : viable ref (p ++ q)) : viable ref p := by
  obtain ⟨x,h⟩ := ok
  exact ⟨x,(List.prefix_append p q).trans h⟩

/-- A legal suffix cannot become inaccessible by an earlier omission. -/
theorem follow (rows : Rows ref measured offers) (p q : List I) (walked : Walk offers p)
    (ok : viable ref (p ++ q)) : Walk offers (p ++ q) := by
  induction q generalizing p with
  | nil => simpa using walked
  | cons i t ih =>
    have rest : viable ref (p ++ [i] ++ t) := by simpa using ok
    have curr := earlier ok
    have next := (rows.agreement _ (rows.coverage _ curr) curr (some i)).mpr (earlier rest)
    simpa using ih (p ++ [i]) (.advance walked next) rest

/-- Only reference prefixes need to be measured. A first spurious edge
would itself leave a reference prefix, where the comparison sees it. -/
theorem paths_iff (start : Nonempty X) (rows : Rows ref measured offers) (p : List I) :
    Walk offers p ↔ viable ref p := by
  constructor
  · intro walk
    induction walk with
    | start =>
      obtain ⟨x⟩ := start
      exact ⟨x,ref x,by simp⟩
    | @advance p i _ allows ih =>
      exact (rows.agreement p (rows.coverage _ ih) ih (some i)).mp allows
  · intro h
    simpa using follow rows [] p .start (by simpa using h)

/-- Completeness and soundness at actual termination follow separately. -/
theorem terminals_iff (start : Nonempty X) (rows : Rows ref measured offers) (p : List I) :
    Walk offers p ∧ offers p none ↔ ∃ x, ref x = p := by
  rw [paths_iff start rows]
  constructor
  · rintro ⟨h,stop⟩
    exact (rows.agreement _ (rows.coverage _ h) h none).mp stop
  · rintro ⟨x,h⟩
    have ok : viable ref p := ⟨x,[],by simp [h]⟩
    exact ⟨ok,(rows.agreement _ (rows.coverage _ ok) ok none).mpr ⟨x,h⟩⟩

/-- The successors seen in a corpus form a lower bound on the required
set. Even an exact empirical histogram need not exhaust that set. -/
theorem sample_subset (sample : X → Prop) (ref : X → List I) (p : List I) (a : Option I) :
    branch (fun x : Subtype sample => ref x.val) p a → branch ref p a := by
  cases a <;> rintro ⟨x,h⟩ <;> exact ⟨x.val,h⟩

end Closure.Observation
