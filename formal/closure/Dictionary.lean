import Wire

/-! Shortest-path ties and a lower bound for a continuous byte stream.
A piece can cross any number of record boundaries. The proof counts actual
merge rules, including rules whose results are no longer in the dictionary. -/
namespace Closure.Dictionary

/-- The secondary preference can use any information admitted at a leaf.
Only the primary order matters here. -/
def Best (legal : Tape → Prop) (prefer : Tape → Tape → Prop) (x : Tape) :=
  legal x ∧ ∀ y, legal y → x.length < y.length ∨
    (x.length = y.length ∧ prefer x y)

theorem tie_length {legal : Tape → Prop} {p q : Tape → Tape → Prop} {x y : Tape}
    (hp : Best legal p x) (hq : Best legal q y) : x.length = y.length := by
  have a := hp.2 y hq.1
  have b := hq.2 x hp.1
  omega

/-- Two complete spellings of the same sequence of legal choices. Literal
control intervals are singleton languages. The scoring state may differ. -/
inductive SameCuts : List Tape → List Tape → Prop
  | endCuts : SameCuts [] []
  | next {legal p q x y xs ys} : Best legal p x → Best legal q y →
      SameCuts xs ys → SameCuts (x::xs) (y::ys)

theorem same_count {xs ys : List Tape} (h : SameCuts xs ys) :
    xs.flatten.length = ys.flatten.length := by
  induction h with
  | endCuts => rfl
  | next p q _ ih => simp only [List.flatten_cons, List.length_append, ih, tie_length p q]

/-- Allow even a perfect tiling algorithm over every available entry. -/
inductive Merges : Nat → (Tape → Prop) → Prop
  | atoms : Merges 0 (fun w => w.length = 1)
  | join {n d x y} : Merges n d → d x → d y →
      Merges (n+1) (fun w => d w ∨ w = x ++ y)

def Covered (qs : List Tape) (s : Tape) :=
  ∀ w, w <:+: s → w.length = 4 → w ∈ qs

def bridge (x y : Tape) (i : Nat) :=
  x.drop (x.length - i) ++ y.take (4-i)

/-- At most three new four-byte words can appear at one join. -/
theorem join_cover {x y : Tape} {qs : List Tape} (a : Covered qs x) (b : Covered qs y) :
    Covered (bridge x y 1 :: bridge x y 2 :: bridge x y 3 :: qs) (x ++ y) := by
  intro w sub size
  rcases List.infix_append_iff_ne_nil.mp sub with l | r | ⟨u,v,nu,nv,e,lu,rv⟩
  · simp [a w l size]
  · simp [b w r size]
  · have n := List.length_pos_iff.mpr nu
    have m := List.length_pos_iff.mpr nv
    rw [e,List.length_append] at size
    have atJoin : w = bridge x y u.length := by
      have h : 4-u.length = v.length := by omega
      rw [e,bridge,h,← List.suffix_iff_eq_drop.mp lu,← List.prefix_iff_eq_take.mp rv]
    have widths : u.length=1 ∨ u.length=2 ∨ u.length=3 := by omega
    rcases widths with h | h | h <;> rw [h] at atJoin <;> simp [atJoin]

theorem fourgram_budget {n : Nat} {d : Tape → Prop} (h : Merges n d) :
    ∃ qs : List Tape, qs.length = 3*n ∧ ∀ s, d s → Covered qs s := by
  induction h with
  | atoms =>
    refine ⟨[], rfl, ?_⟩
    intro s len w sub size
    have := sub.length_le
    change s.length=1 at len
    omega
  | @join n d x y _ dx dy ih =>
    obtain ⟨qs,budget,all⟩ := ih
    refine ⟨bridge x y 1 :: bridge x y 2 :: bridge x y 3 :: qs, ?_, ?_⟩
    · simp only [List.length_cons]
      omega
    · rintro s (old | rfl)
      · intro w sub size
        simp [all s old w sub size]
      · exact join_cover (all x dx) (all y dy)

/-- Cutting a continuous sequence at a given byte boundary needs at most
one additional piece. In particular no upper bound on piece width is used. -/
def Fragments (qs ps : List Tape) := ∀ p ∈ ps, Covered qs p

theorem cut {qs ps : List Tape} {x y : Tape}
    (h : Fragments qs ps) (e : ps.flatten = x ++ y) :
    ∃ l r : List Tape, l.flatten=x ∧ r.flatten=y ∧ Fragments qs l ∧
      Fragments qs r ∧ l.length + r.length ≤ ps.length + 1 := by
  induction ps generalizing x with
  | nil =>
    obtain ⟨rfl,rfl⟩ := List.append_eq_nil_iff.mp e.symm
    exact ⟨[],[],rfl,rfl,h,h,by simp⟩
  | cons p ps ih =>
    have a := h p (by simp)
    have b : Fragments qs ps := fun t ht => h t (List.mem_cons_of_mem p ht)
    rw [List.flatten_cons] at e
    rcases List.append_eq_append_iff.mp e with ⟨z,rfl,tail⟩ | ⟨z,eq,rfl⟩
    · obtain ⟨l,r,el,er,hl,hr,n⟩ := ih b tail
      refine ⟨p::l,r,by simp [el],er,?_,hr,?_⟩
      · intro t ht
        rcases List.mem_cons.mp ht with rfl | ht
        · exact a
        · exact hl t ht
      · simp only [List.length_cons]
        omega
    · rw [eq] at a
      refine ⟨[x],z::ps,by simp,rfl,?_,?_,by simp [Nat.add_comm]⟩
      · intro t ht
        obtain rfl := List.mem_singleton.mp ht
        exact fun w sub => a w (sub.trans (List.prefix_append x z).isInfix)
      · intro t ht
        rcases List.mem_cons.mp ht with rfl | ht
        · exact fun w sub => a w (sub.trans (List.suffix_append x z).isInfix)
        · exact b t ht

abbrev Triple := Nat × Nat × Nat
abbrev Row := Triple × Tape

def pixels (k : Triple) : Tape → Tape
  | [] => []
  | a::as => k.1 :: k.2.1 :: k.2.2 :: a :: pixels k as

def bytes (r : Row) := pixels r.1 r.2

def phases : Tape → List Triple
  | a::b::c::d::_ => [(a,b,c),(d,a,b),(c,d,a),(b,c,d)]
  | _ => []

theorem pixel_length (k : Triple) (as : Tape) :
    (pixels k as).length = 4 * as.length := by
  induction as with
  | nil => rfl
  | cons a as ih =>
    simp only [pixels,List.length_cons,ih]
    omega

/-- The fourth coordinate is completely unrestricted. -/
theorem phase_cover {k : Triple} {as w : Tape}
    (sub : w <:+: pixels k as) (size : w.length=4) : k ∈ phases w := by
  induction as with
  | nil =>
    have := sub.length_le
    simp [pixels,size] at this
  | cons a as ih =>
    rw [pixels] at sub
    rcases List.infix_cons_iff.mp sub with p | sub
    · have e := List.prefix_iff_eq_take.mp p
      rw [size] at e
      rw [e]
      simp [phases]
    rcases List.infix_cons_iff.mp sub with p | sub
    · have e := List.prefix_iff_eq_take.mp p
      rw [size] at e
      cases as with
      | nil => have := p.length_le; simp [pixels,size] at this
      | cons b bs => rw [e]; simp [pixels,phases]
    rcases List.infix_cons_iff.mp sub with p | sub
    · have e := List.prefix_iff_eq_take.mp p
      rw [size] at e
      cases as with
      | nil => have := p.length_le; simp [pixels,size] at this
      | cons b bs => rw [e]; simp [pixels,phases]
    rcases List.infix_cons_iff.mp sub with p | sub
    · have e := List.prefix_iff_eq_take.mp p
      rw [size] at e
      cases as with
      | nil => have := p.length_le; simp [pixels,size] at this
      | cons b bs => rw [e]; simp [pixels,phases]
    exact ih sub

theorem phase_count (qs : List Tape) :
    (qs.flatMap phases).length ≤ 4 * qs.length := by
  induction qs with
  | nil => simp
  | cons q qs ih =>
    have h : (phases q).length ≤ 4 := by unfold phases; split <;> decide
    rw [List.flatMap_cons,List.length_append,List.length_cons]
    omega

end Closure.Dictionary
