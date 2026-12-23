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

/-! An independent calculation of forced high digits from the *original*
integer domain. The recorder uses this at every continuation, separately
from the changing quotient in the production cursor. -/
def marked (ds : Tape) := ds.map fun d => 128+d

def assemble : Tape → Nat → Nat
  | [], q => q
  | d::ds, q => d + 128 * assemble ds q

private theorem assemble_ge (ds : Tape) (q : Nat) : q ≤ assemble ds q := by
  induction ds with
  | nil => exact Nat.le_refl _
  | cons _ _ ih => rw [assemble]; omega

private theorem assemble_eq (ds : Tape) (q : Nat) :
    assemble ds q = assemble ds 0 + 128 ^ ds.length * q := by
  induction ds with
  | nil => simp [assemble]
  | cons d ds ih =>
    simp only [assemble, List.length_cons, Nat.pow_succ]
    rw [ih, Nat.mul_add, Nat.mul_comm (128^ds.length) 128, Nat.mul_assoc]
    omega

theorem residue_lt (ds : Tape) (small : ∀ d ∈ ds, d < 128) :
    assemble ds 0 < 128 ^ ds.length := by
  induction ds with
  | nil => simp [assemble]
  | cons d ds ih =>
    have h := small d (by simp)
    have t := ih (fun e he => small e (by simp [he]))
    rw [assemble, List.length_cons, Nat.pow_succ]
    omega

private theorem word_marked (ds : Tape) (small : ∀ d ∈ ds, d < 128)
    (lo hi : Nat) (pos : ds ≠ [] ∨ 0 < lo) (t : Tape) :
    word lo hi (marked ds ++ t) ↔
      ∃ q, 1 ≤ q ∧ lo ≤ assemble ds q ∧ assemble ds q ≤ hi ∧ t = digits q := by
  induction ds generalizing lo hi with
  | nil =>
    have h : 0 < lo := pos.resolve_left (by simp)
    simp only [marked, List.map_nil, List.nil_append, word, assemble]
    apply exists_congr
    intro q
    constructor
    · rintro ⟨a,b,e⟩
      exact ⟨by omega,a,b,e⟩
    · rintro ⟨_,a,b,e⟩
      exact ⟨a,b,e⟩
  | cons d ds ih =>
    have h := small d (by simp)
    have sub := ih (fun e he => small e (by simp [he])) (lowerQ lo d) (upperQ hi d)
      (.inr (by unfold lowerQ; omega))
    change word lo hi ((128+d)::(marked ds ++ t)) ↔ _
    rw [continuation h,sub]
    apply exists_congr
    intro q
    have le := assemble_ge ds q
    have eq := quotient (lo:=lo) (hi:=hi) (q:=assemble ds q) h
    rw [assemble]
    constructor
    · rintro ⟨a,b,c,e⟩
      exact ⟨a,(eq.mp ⟨b,c⟩).2.1,(eq.mp ⟨b,c⟩).2.2,e⟩
    · rintro ⟨a,b,c,e⟩
      have f := eq.mpr ⟨by omega,b,c⟩
      exact ⟨a,f.1,f.2,e⟩

/-- A nonempty sequence of low digits with continuation marks leaves
positive quotients. A lower bound ≤ 128 is then automatically met. -/
theorem residual_interval (ds : Tape) (small : ∀ d ∈ ds, d < 128) (used : ds ≠ [])
    {lo hi : Nat} (low : lo ≤ 128) (t : Tape) :
    word lo hi (marked ds ++ t) ↔ word 1 ((hi - assemble ds 0)/128^ds.length) t := by
  rw [word_marked ds small lo hi (.inl used)]
  unfold word
  apply exists_congr
  intro q
  have m : 128 ≤ 128^ds.length := by
    cases ds with
    | nil => contradiction
    | cons _ ds =>
      have pos : 0 < 128^ds.length := Nat.pow_pos (by decide)
      rw [List.length_cons, Nat.pow_succ]
      omega
  rw [Nat.le_div_iff_mul_le (by omega : 0 < 128^ds.length), Nat.mul_comm q,
      assemble_eq ds q]
  constructor
  · rintro ⟨h,_,c,e⟩
    exact ⟨h,by omega,e⟩
  · rintro ⟨h,c,e⟩
    have le := Nat.mul_le_mul_left (128^ds.length) h
    rw [Nat.mul_one] at le
    exact ⟨h,by omega,by omega,e⟩

theorem implied_tail_iff (ds : Tape) (small : ∀ d ∈ ds, d < 128) (used : ds ≠ [])
    {lo hi b : Nat} (low : lo ≤ 128) {t : Tape}
    (legal : word lo hi (marked ds ++ b::t)) :
    ¬other (fun w => word lo hi (marked ds ++ w)) b ↔
      (hi - assemble ds 0)/128^ds.length = 1 := by
  have eq : (fun w => word lo hi (marked ds ++ w)) =
      word 1 ((hi - assemble ds 0)/128^ds.length) := by
    funext w
    exact propext (residual_interval ds small used low w)
  have suffix := (residual_interval ds small used low _).mp legal
  rw [eq,branching_iff suffix]
  obtain ⟨q,a,c,_⟩ := suffix
  omega

end Closure.Observation
