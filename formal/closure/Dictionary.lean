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
        exact fun w sub => a w (sub.trans (List.prefix_append _ z).isInfix)
      · intro t ht
        rcases List.mem_cons.mp ht with rfl | ht
        · exact fun w sub => a w (sub.trans (List.suffix_append x _).isInfix)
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
    have h : (phases q).length ≤ 4 := by unfold phases; split <;> simp
    rw [List.flatMap_cons,List.length_append,List.length_cons]
    omega

/-- Without a covered window each fragment of this row spans at most
three bytes. This counts fragments after cutting, before removing cuts. -/
private theorem short_fragments {ps qs : List Tape} {k : Triple} {as : Tape}
    (miss : k ∉ qs.flatMap phases) (h : Fragments qs ps)
    (sub : ps.flatten <:+: pixels k as) : ps.flatten.length ≤ 3*ps.length := by
  induction ps with
  | nil => exact Nat.le_refl 0
  | cons p ps ih =>
    rw [List.flatten_cons] at sub
    have three : p.length ≤ 3 := by
      apply Classical.byContradiction
      intro big
      have win := (List.take_prefix 4 p).isInfix
      have four : (p.take 4).length = 4 := by rw [List.length_take]; omega
      have m := h p (by simp) (p.take 4) win four
      have inside := win.trans ((List.prefix_append p ps.flatten).isInfix.trans sub)
      exact miss (List.mem_flatMap.mpr ⟨_,m,phase_cover inside four⟩)
    have rem := ih (fun q hq => h q (List.mem_cons_of_mem p hq))
      ((List.suffix_append p ps.flatten).isInfix.trans sub)
    rw [List.flatten_cons,List.length_append,List.length_cons]
    omega

/-- Charge 171 fragments to an ordinary row, or a single fragment and
one of the remaining phase triples. -/
private theorem charge {r : Row} {qs ps : List Tape} {keys : List Triple}
    (width : r.2.length=128) (h : Fragments qs ps) (e : ps.flatten=bytes r)
    (budget : r.1 ∈ qs.flatMap phases → r.1 ∈ keys) :
    171+170*(keys.erase r.1).length ≤ ps.length+170*keys.length := by
  have n : ps.flatten.length=512 := by rw [e,bytes,pixel_length,width]
  by_cases hit : r.1 ∈ keys
  · have nonempty : 0 < ps.length := by
      cases ps with
      | nil => simp at n
      | cons x xs => simp
    have paid := List.length_pos_of_mem hit
    rw [List.length_erase_of_mem hit]
    omega
  · have sub : ps.flatten <:+: pixels r.1 r.2 := by simp [e,bytes]
    have := short_fragments (fun a => hit (budget a)) h sub
    rw [List.erase_of_not_mem hit]
    omega

private theorem count {rs : List Row} {ps qs : List Tape} {keys : List Triple}
    (pos : rs ≠ []) (width : ∀ r ∈ rs, r.2.length=128)
    (unique : (rs.map Prod.fst).Nodup)
    (budget : ∀ r ∈ rs, r.1 ∈ qs.flatMap phases → r.1 ∈ keys)
    (h : Fragments qs ps) (e : ps.flatten=(rs.map bytes).flatten) :
    170*rs.length + 1 ≤ ps.length + 170*keys.length := by
  induction rs generalizing ps keys with
  | nil => contradiction
  | cons r rs ih =>
    have wr := width r (by simp)
    have br := budget r (by simp)
    rw [List.map_cons,List.flatten_cons] at e
    rw [List.length_cons]
    by_cases last : rs = []
    · rw [last] at e ⊢
      simp only [List.map_nil,List.flatten_nil,List.append_nil] at e
      have paid := charge wr h e br
      simp only [List.length_nil]
      omega
    · obtain ⟨l,t,el,et,hl,ht,n⟩ := cut h e
      have paid := charge wr hl el br
      rw [List.map_cons,List.nodup_cons] at unique
      have left : ∀ s ∈ rs, s.1 ∈ qs.flatMap phases → s.1 ∈ keys.erase r.1 := by
        intro s mem occ
        have ne : s.1 ≠ r.1 := fun eq =>
          unique.1 (List.mem_map.mpr ⟨s,mem,eq⟩)
        exact (List.mem_erase_of_ne ne).mpr (budget s (List.mem_cons_of_mem r mem) occ)
      have tail := ih last (fun s mem => width s (List.mem_cons_of_mem r mem))
        unique.2 left ht et
      omega

/-- The source may be in any record order. Each RGB triple occurs at
most once. No distributional hypothesis is made about the alpha bytes,
and no record alignment or length bound is imposed on vocabulary pieces. -/
theorem continuous_lower {n : Nat} {d : Tape → Prop} {rs : List Row} {ps : List Tape}
    (grammar : Merges n d) (pos : rs ≠ []) (width : ∀ r ∈ rs, r.2.length=128)
    (unique : (rs.map Prod.fst).Nodup) (legal : ∀ p ∈ ps, d p)
    (same : ps.flatten=(rs.map bytes).flatten) :
    170*rs.length + 1 ≤ ps.length + 170*(12*n) := by
  obtain ⟨qs,num,cover⟩ := fourgram_budget grammar
  have limit := phase_count qs
  have all : Fragments qs ps := fun p hp => cover p (legal p hp)
  have charged := count (keys:=qs.flatMap phases) pos width unique
    (fun _ _ h => h) all same
  omega

theorem gibibyte_lower {n : Nat} {d : Tape → Prop} {rs : List Row} {ps : List Tape}
    (grammar : Merges n d) (rules : n+256 ≤ 32768) (size : rs.length=2097152)
    (width : ∀ r ∈ rs, r.2.length=128) (unique : (rs.map Prod.fst).Nodup)
    (legal : ∀ p ∈ ps, d p) (same : ps.flatten=(rs.map bytes).flatten) :
    290191361 ≤ ps.length := by
  have pos : rs ≠ [] := by intro e; simp [e] at size
  have := continuous_lower grammar pos width unique legal same
  omega

end Closure.Dictionary
