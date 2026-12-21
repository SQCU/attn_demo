import Publication

/-! Normalize a *live*, publicly ordered question tree. A forced answer is
still recorded, and its continuation still runs. Only its occurrence on the
wire disappears. A cut is kept even if no new bytes preceded it. -/
namespace Closure.Normal

variable {L : Type}

def form (m : Format) (n : Nat) := if n = 1 then Format.rank 0 else m

def reduce : Program L → Program L
  | .stop => .stop
  | .cut v next => .cut v (reduce next)
  | .ask q m n k => .ask q (form m n) n (fun i => reduce (k i))

theorem idempotent (p : Program L) : reduce (reduce p) = reduce p := by
  induction p with
  | stop => rfl
  | cut _ _ ih => simp [reduce,ih]
  | ask q m n k ih =>
    have modes : form (form m n) n = form m n := by
      by_cases h : n=1 <;> simp [form,h]
    simp only [reduce,modes,ih]

theorem silent_iff {n : Nat} (i : Fin n) (m : Format) :
    send (form m n) n i.val = [] ↔ n = 1 := by
  by_cases h : n=1
  · simp [form,send,h]
  · cases m <;> simp [form,send,h,digits_nonempty]

theorem live {p : Program L} (h : Live p) : Live (reduce p) := by
  induction h with
  | stop => exact .stop
  | cut _ ih => exact .cut ih
  | ask positive _ ih => exact .ask positive ih

/-- Both directions preserve every answer and publication, including the
sequence of observable cuts that share a physical offset. -/
theorem traces (p : Program L) (facts : List (Fact L)) :
    (∃ t, Derives (reduce p) facts t) ↔ (∃ t, Derives p facts t) := by
  induction p generalizing facts with
  | stop => rfl
  | cut v p ih =>
    constructor
    · rintro ⟨_,d⟩
      rw [reduce] at d
      cases d with
      | cut h =>
        obtain ⟨_,g⟩ := (ih _).mp ⟨_,h⟩
        exact ⟨_,.cut g⟩
    · rintro ⟨_,d⟩
      cases d with
      | cut h =>
        obtain ⟨_,g⟩ := (ih _).mpr ⟨_,h⟩
        exact ⟨_,.cut g⟩
  | ask q m n k ih =>
    constructor
    · rintro ⟨_,d⟩
      rw [reduce] at d
      cases d with
      | ask i h =>
        obtain ⟨_,g⟩ := (ih i _).mp ⟨_,h⟩
        exact ⟨_,.ask i g⟩
    · rintro ⟨_,d⟩
      cases d with
      | ask i h =>
        obtain ⟨_,g⟩ := (ih i _).mpr ⟨_,h⟩
        exact ⟨_,.ask i g⟩

/-- Every legal trace gets a unique new spelling. -/
theorem unique_spelling {p : Program L} {facts : List (Fact L)} {old : Tape}
    (h : Derives p facts old) :
    ∃ w, Derives (reduce p) facts w ∧ ∀ v, Derives (reduce p) facts v → v = w := by
  obtain ⟨w,e⟩ := (traces p facts).mpr ⟨_,h⟩
  exact ⟨w,e,fun _ g => g.unique e rfl⟩

end Closure.Normal
