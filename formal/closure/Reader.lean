import Read

/-! The sparse reader as rules of inference. A missing gap or length reads
no bytes. A required number must be accepted by the minimal number reader.
Successful consumption leaves an explicit tail. -/
namespace Closure

def consume (useWord : Prop) [Decidable useWord] (answer : Nat) (w t : Tape) :=
  if useWord then readDigits w = some (answer,t) else w = t

theorem consumed {p : Prop} [Decidable p] {n : Nat} {w t : Tape} :
    consume p n w t ↔ w = (if p then digits n else []) ++ t := by
  by_cases h : p
  · simp only [consume,h,↓reduceIte]
    exact ⟨fun e => (write_read e).symm, by rintro rfl; exact read_written _ _⟩
  · simp [consume,h]

/-- A length of one is stored as zero. The length is forced to k when
there is no free separator or only one remaining site. -/
inductive Visit : Nat → Nat → Tape → List Span → Tape → Prop
  | done {f w} : Visit f 0 w [] w
  | run {f k g n w u v spans t}
      (gap : consume (f>0) g w u) (fit : g ≤ f)
      (len : consume (g<f ∧ k>1) (n-1) u v)
      (pos : 0 < n) (bound : n ≤ k) (full : g=f → n=k)
      (rest : Visit (f-g-1) (k-n) v spans t) :
      Visit f k w (⟨g,n⟩ :: spans) t

theorem visit_iff {f k : Nat} {w t : Tape} {ss : List Span} :
    Visit f k w ss t ↔ Fits f k ss ∧ w = runs f k ss ++ t := by
  constructor
  · intro h
    induction h with
    | done => exact ⟨.done,rfl⟩
    | run g a n b c d r ih =>
      refine ⟨.step a b c d ih.1,?_⟩
      rw [consumed.mp g,consumed.mp n,ih.2,runs,List.append_assoc,List.append_assoc]
  · rintro ⟨h,rfl⟩
    induction h with
    | done => exact .done
    | step a b c d _ ih =>
      rw [runs,List.append_assoc,List.append_assoc]
      exact .run (consumed.mpr rfl) a (consumed.mpr rfl) b c d ih

theorem expanded_size {f k : Nat} {ss : List Span} (h : Fits f k ss) :
    (expand ss).length = k ∧ (expand ss).sum ≤ f := by
  induction h with
  | done => simp [expand]
  | @step f k g n tail a b c d _ ih =>
    rw [expand]
    cases hx : expand tail with
    | nil =>
      rw [hx] at ih
      simp [separate,List.sum_replicate_nat] at ih ⊢
      omega
    | cons i more =>
      rw [hx] at ih
      simp [separate,List.sum_replicate_nat] at ih ⊢
      omega

theorem place_gaps (start : Nat) (xs : List Nat) :
    gaps start (sites start xs) = xs ∧ (sites start xs).length = xs.length := by
  induction xs generalizing start with
  | nil => exact ⟨rfl,rfl⟩
  | cons x xs ih =>
    obtain ⟨a,b⟩ := ih (start+x+1)
    simp [sites,gaps,a,b]

theorem inside_sites {start limit : Nat} {xs : List Nat}
    (h : xs.sum + xs.length + start ≤ limit) : Inside start limit (sites start xs) := by
  induction xs generalizing start with
  | nil => simpa [Inside,sites] using h
  | cons x xs ih =>
    simp only [List.sum_cons,List.length_cons] at h
    exact ⟨by omega, ih (by omega)⟩

def readsPlacement (n : Nat) (w : Tape) (xs : List Nat) (t : Tape) :=
  ∃ k u ss, k ≤ n ∧ consume (n>0) k w u ∧
    Visit (n-k) k u ss t ∧ xs = sites 0 (expand ss)

/-- Both directions include the next field, even if the support is empty. -/
theorem placement_iff {n : Nat} {w t : Tape} {xs : List Nat} :
    readsPlacement n w xs t ↔ Inside 0 n xs ∧ w = placement n xs ++ t := by
  constructor
  · rintro ⟨k,u,ss,b,c,r,rfl⟩
    obtain ⟨ok,bytes⟩ := visit_iff.mp r
    obtain ⟨size,budget⟩ := expanded_size ok
    obtain ⟨inv,len⟩ := place_gaps 0 (expand ss)
    exact ⟨inside_sites (by omega),by
      rw [consumed.mp c,bytes,placement,inv,len,size,coalesce_expand ok,List.append_assoc]
      rfl⟩
  · rintro ⟨h,rfl⟩
    have bound := gap_budget h
    rw [placement,List.append_assoc]
    refine ⟨xs.length,_,coalesce (gaps 0 xs),by omega,consumed.mpr rfl,
      visit_iff.mpr ⟨placement_fits h,rfl⟩,?_⟩
    rw [expand_coalesce,gaps_inverse h]

end Closure
