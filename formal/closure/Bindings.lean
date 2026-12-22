import Dictionary

/-! A constructive comparison for the conforming one-GiB source family.
The reader uses the transmitted column map. No claim that a width search
chooses this particular description enters the comparison. -/
namespace Closure.Dictionary

def representatives (r : Row) : Tape := r.1.1 :: r.1.2.1 :: r.1.2.2 :: r.2

def Low (s : Tape) := ∀ x ∈ s, x < 128

def pair : Tape → Tape
  | [] => []
  | [x] => [x]
  | a::b::xs => (256+128*a+b) :: pair xs

def expand (id : Nat) : Tape :=
  if id < 256 then [id] else [(id-256)/128,(id-256)%128]

theorem pair_inverse (s : Tape) (small : Low s) : (pair s).flatMap expand = s := by
  induction s using pair.induct with
  | case1 => rfl
  | case2 x =>
    have h := small x (by simp)
    simp [pair,expand,show x < 256 by omega]
  | case3 a b xs ih =>
    have h := small b (by simp)
    have v : expand (256+128*a+b) = [a,b] := by
      simp only [expand,ite_eq_right (show ¬ 256+128*a+b < 256 by omega)]
      have x : (256+128*a+b-256)/128=a := by omega
      have y : (256+128*a+b-256)%128=b := by omega
      rw [x,y]
    have tail : Low xs := fun x hx => small x (by simp [hx])
    rw [pair,List.flatMap_cons,v,ih tail]
    rfl

theorem pair_cost (s : Tape) : (pair s).length = (s.length+1)/2 := by
  induction s using pair.induct with
  | case1 => rfl
  | case2 x => simp [pair]
  | case3 a b xs ih =>
    rw [pair,List.length_cons,ih,List.length_cons,List.length_cons]
    omega

theorem pair_alphabet (s : Tape) (small : Low s) : ∀ t ∈ pair s, t < 16640 := by
  induction s using pair.induct with
  | case1 => simp [pair]
  | case2 x =>
    have h := small x (by simp)
    simp [pair,show x < 16640 by omega]
  | case3 a b xs ih =>
    have ma := small a (by simp)
    have mb := small b (by simp)
    intro t ht
    rw [pair] at ht
    rcases List.mem_cons.mp ht with e | e
    · omega
    · exact ih (fun x hx => small x (by simp [hx])) t e

def addresses (n : Nat) : Tape := pixels (0,1,2) ((List.range n).map (·+3))

def lookup (s : Tape) (i : Nat) := s[i]?.getD 0

theorem pixels_map (k : Triple) (as : Tape) (f : Nat → Nat) :
    (pixels k as).map f = pixels (f k.1,f k.2.1,f k.2.2) (as.map f) := by
  induction as with
  | nil => rfl
  | cons a as ih => simp [pixels,ih]

theorem scatter (r : Row) :
    (addresses r.2.length).map (lookup (representatives r)) = bytes r := by
  have h : ((List.range r.2.length).map (·+3)).map (lookup (representatives r)) = r.2 := by
    apply List.ext_getElem (by simp)
    intro i _ hi
    simp [lookup,representatives,List.getElem?_eq_getElem hi]
  rw [addresses,pixels_map,h]
  rfl

/-- One byte of mode, width 512 in two LE bytes, 2^30 in eight LE bytes. -/
def fixedHeader : Tape := [1,0,2,0,0,0,64,0,0,0,0]

def chart : Tape := addresses 128
def flagAndValues (r : Row) : Tape := 0 :: pair (representatives r)
def encodeRows (rs : List Row) := fixedHeader ++ (chart ++ rs.flatMap flagAndValues)
def conforms (r : Row) := r.2.length = 128 ∧ Low (representatives r)

theorem chart_size : chart.length = 512 := by
  rw [chart,addresses,pixel_length,List.length_map,List.length_range]

theorem chart_literals : ∀ x ∈ chart, x < 256 := by
  have aux (as : Tape) (h : ∀ x ∈ as, x < 256) :
      ∀ x ∈ pixels (0,1,2) as, x < 256 := by
    induction as with
    | nil => simp [pixels]
    | cons a as ih =>
      intro x hx
      simp only [pixels,List.mem_cons] at hx
      rcases hx with rfl | rfl | rfl | rfl | m
      · decide
      · decide
      · decide
      · exact h x (by simp)
      · exact ih (fun v hv => h v (by simp [hv])) x m
  apply aux
  intro x hx
  obtain ⟨i,inside,rfl⟩ := List.mem_map.mp hx
  have := List.mem_range.mp inside
  omega

theorem row_cost {r : Row} (h : conforms r) : (flagAndValues r).length = 67 := by
  simp [flagAndValues,pair_cost,representatives,h.1]

theorem body_cost {rs : List Row} (h : ∀ r ∈ rs, conforms r) :
    (rs.flatMap flagAndValues).length = 67*rs.length := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    rw [List.flatMap_cons,List.length_append,row_cost (h r (by simp)),
        ih (fun x hx => h x (List.mem_cons_of_mem r hx)),List.length_cons]
    omega

theorem binding_cost {rs : List Row} (h : ∀ r ∈ rs, conforms r) :
    (encodeRows rs).length = 523 + 67*rs.length := by
  rw [encodeRows,List.length_append,List.length_append,chart_size,body_cost h]
  change 11 + (512 + 67 * rs.length) = _
  omega

theorem binding_alphabet {rs : List Row} (h : ∀ r ∈ rs, conforms r) :
    ∀ id ∈ encodeRows rs, id < 16640 := by
  intro id occ
  rw [encodeRows,List.mem_append,List.mem_append] at occ
  rcases occ with head | m | body
  · simp [fixedHeader] at head
    omega
  · have := chart_literals id m
    omega
  · obtain ⟨r,mem,inside⟩ := List.mem_flatMap.mp body
    rcases List.mem_cons.mp inside with e | e
    · omega
    · exact pair_alphabet _ (h r mem).2 id e

/-- Read the map from the message itself, expand each row and scatter.
The comparison concerns only the conforming, flag-zero family. -/
def scatterRows (m : Tape) : Nat → Tape → Tape
  | 0, _ => []
  | n+1, s =>
      let values := (s.take 67).tail.flatMap expand
      m.map (lookup values) ++ scatterRows m n (s.drop 67)

theorem scatter_inverse {rs : List Row} (h : ∀ r ∈ rs, conforms r) :
    scatterRows chart rs.length (rs.flatMap flagAndValues) = (rs.map bytes).flatten := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    have hr := h r (by simp)
    have tail := ih (fun x hx => h x (List.mem_cons_of_mem r hx))
    have read : (flagAndValues r).tail.flatMap expand = representatives r :=
      pair_inverse _ hr.2
    have copy : chart.map (lookup (representatives r)) = bytes r := by
      have sc := scatter r
      rw [hr.1] at sc
      exact sc
    simp only [List.length_cons,List.flatMap_cons,scatterRows,
      List.take_left' (row_cost hr),List.drop_left' (row_cost hr),read,copy,tail,
      List.map_cons,List.flatten_cons]

def decodeGiB (t : Tape) : Tape :=
  let s := t.drop 11
  scatterRows (s.take 512) 2097152 (s.drop 512)

theorem binding_inverse {rs : List Row} (h : ∀ r ∈ rs, conforms r) (size : rs.length=2097152) :
    decodeGiB (encodeRows rs) = (rs.map bytes).flatten := by
  have headSize : fixedHeader.length=11 := rfl
  simp only [decodeGiB,encodeRows,List.drop_left' headSize,List.take_left' chart_size,
    List.drop_left' chart_size,← size,scatter_inverse h]

/-- One physical inverse and one vocabulary budget. Compare *positions*
with any tiling under at most 32,512 concatenations. -/
theorem separation {n : Nat} {d : Tape → Prop} {rs : List Row} {ps : List Tape}
    (grammar : Merges n d) (rules : n+256 ≤ 32768) (size : rs.length=2097152)
    (low : ∀ r ∈ rs, conforms r) (unique : (rs.map Prod.fst).Nodup)
    (legal : ∀ p ∈ ps, d p) (same : ps.flatten=(rs.map bytes).flatten) :
    decodeGiB (encodeRows rs) = ps.flatten ∧
    (∀ id ∈ encodeRows rs, id < 16640) ∧
    (encodeRows rs).length = 140509707 ∧
    206527*(encodeRows rs).length < 100000*ps.length := by
  have bound := gibibyte_lower grammar rules size (fun r mem => (low r mem).1) unique legal same
  have cost := binding_cost low
  refine ⟨(binding_inverse low size).trans same.symm,binding_alphabet low,?_,?_⟩ <;> omega

/-- These premises are jointly realizable. Enumerate the triples once,
without putting the resulting GiB in memory. Fourth bytes may be chosen
arbitrarily by the caller. -/
theorem family_exists (fourth : Nat → Tape)
    (valid : ∀ i, (fourth i).length = 128 ∧ Low (fourth i)) :
    ∃ rs : List Row, rs.length=2097152 ∧ (∀ r ∈ rs, conforms r) ∧
      (rs.map Prod.fst).Nodup := by
  let rgb : Nat → Triple := fun i => (i/16384,i/128%128,i%128)
  let row : Nat → Row := fun i => (rgb i,fourth i)
  refine ⟨(List.range 2097152).map row, ?_, ?_, ?_⟩
  · rw [List.length_map,List.length_range]
  · intro r mem
    obtain ⟨i,lt,rfl⟩ := List.mem_map.mp mem
    have bound := List.mem_range.mp lt
    refine ⟨(valid i).1, ?_⟩
    intro a occ
    simp only [representatives,row,rgb,List.mem_cons] at occ
    rcases occ with e | e | e | e
    · omega
    · omega
    · omega
    · exact (valid i).2 _ e
  · rw [List.map_map]
    have distinct : ∀ a b, a ≠ b → rgb a ≠ rgb b := by
      intro a b diff eq
      simp only [rgb,Prod.mk.injEq] at eq
      omega
    exact List.Pairwise.map rgb distinct List.nodup_range

end Closure.Dictionary
