import CountScope

/-! Lift public cardinality bounds to the two concrete CL2 examples.
Only the changed count rule is varied here. All other fields retain the
same spelling. These theorems concern the proposed grammar, not CL2. -/
namespace Closure.Normal

private theorem by_site {c : Chart} {x y : Block} {u v : Tape}
    (a : known c x) (b : known c y) (e : x.1 = y.1)
    (t : occupied c x ++ u = occupied c y ++ v) :
    addresses x = addresses y ∧ u = v := by
  have ix := a.2.1
  unfold occupied at t
  rw [e] at t ix
  have ax : 1 ≤ (x.2.map Prod.fst).length := by
    rw [List.length_map]
    exact List.length_pos_iff.mpr a.1
  have ay : 1 ≤ (y.2.map Prod.fst).length := by
    rw [List.length_map]
    exact List.length_pos_iff.mpr b.1
  obtain ⟨same,tail⟩ := scope_cancel ax ay ix b.2.1 t
  exact ⟨Prod.ext e same,tail⟩

theorem body_cancel {c : Chart} {xs ys : Body} {u v : Tape}
    (hx : declared c xs) (hy : declared c ys)
    (eq : body c xs ++ u = body c ys ++ v) : xs = ys ∧ u = v := by
  simp only [body,List.append_assoc] at eq
  obtain ⟨outer,r⟩ := split_placement hx.1 hy.1 eq
  obtain ⟨inner,t⟩ := concatenate (view:=addresses) (bytes:=occupied c)
    by_site hx.2 hy.2 outer r
  have same := (exact_support hx hy).mpr inner
  apply split_body hx hy
  simp only [bodyBytes,List.append_assoc,same,t]

def changed (prior : Nat → Nat) (e : Field) :=
  typedEdit e ∧ lower prior e ≤ e.2.changes.length

def consistent (prior : Nat → Nat) (h : Header) :=
  Inside 0 h.count (h.edits.map Prod.fst) ∧ ∀ x ∈ h.edits, changed prior x

private theorem by_edit {prior : Nat → Nat} {x y : Field} {u v : Tape}
    (a : changed prior x) (b : changed prior y) (e : x.1 = y.1)
    (t : edits prior x ++ u = edits prior y ++ v) :
    editSites x = editSites y ∧ u = v := by
  simp only [edits,List.append_assoc] at t
  obtain ⟨rep,r⟩ := split_digits t
  obtain ⟨kindEq,sizeEq⟩ := untag a.1.1 b.1.1 rep
  have lo : lower prior x = lower prior y := by simp [lower,rep,e]
  have ix := a.1.2.1
  have ax : lower prior x ≤ (x.2.changes.map Prod.fst).length := by simpa using a.2
  have ay : lower prior y ≤ (y.2.changes.map Prod.fst).length := by simpa using b.2
  rw [sizeEq] at ix r
  rw [lo] at ax r
  obtain ⟨sitesEq,rest⟩ := scope_cancel ax ay ix b.1.2.1 r
  exact ⟨by simp only [editSites,e,kindEq,sizeEq,sitesEq],rest⟩

theorem header_cancel {p : Nat → Nat} {x y : Header} {u v : Tape}
    (hx : consistent p x) (hy : consistent p y)
    (eq : header p x ++ u = header p y ++ v) : x = y ∧ u = v := by
  simp only [header,List.append_assoc] at eq
  obtain ⟨ct,r⟩ := split_digits eq
  have ix := hx.1
  rw [ct] at r ix
  obtain ⟨outer,s⟩ := split_placement ix hy.1 r
  obtain ⟨inner,t⟩ := concatenate (bytes:=edits p) (view:=editSites) by_edit hx.2 hy.2 outer s
  have same := congrArg (List.flatMap lengths) inner
  rw [List.flatMap_map,List.flatMap_map] at same
  have fields : x.edits.flatMap editBytes = y.edits.flatMap editBytes := same
  apply split_header ⟨hx.1, fun e m => (hx.2 e m).1⟩ ⟨hy.1, fun e m => (hy.2 e m).1⟩
  simp only [headerBytes,headerSupport,List.append_assoc,ct,outer,fields,t]

private theorem small {n : Nat} (h : n < 128) : digits n = [n] := by
  rw [digits]
  simp [h]

open Recorded

def programBody : Tape := [3,2,2,0,1,8,6,16,48,34]

theorem program {xs : Body} {u v : Tape} (h : declared ports xs) :
    body ports xs ++ u = programBody ++ v ↔ xs = instructions ∧ u = v := by
  have w : body ports instructions = programBody := by
    simp [body,ports,instructions,programBody,occupied,place,countWord,placement,countBytes,
      gaps,coalesce,prepend,runs,groupValues,values,emit,width,rank,Bool.toNat,send,small]
  rw [← w]
  exact ⟨body_cancel h program_typed,by rintro ⟨rfl,rfl⟩; rfl⟩

theorem unit_edit {p : Nat → Nat} (old : p 4 = 1)
    {x : Header} {u v : Tape} (h : consistent p x) :
    header p x ++ u = [6,1,4,1,1] ++ v ↔ x = units ∧ u = v := by
  have ok : consistent p units := by
    simp [units,consistent,changed,lower,typedEdit,Inside,ready,tag,Bool.toNat,allowed,legal,old]
  have w : header p units = [6,1,4,1,1] := by
    simp [header,units,edits,tag,Bool.toNat,lower,old,editValues,place,countWord,
      placement,countBytes,gaps,coalesce,prepend,runs,values,emit,raw,small]
  rw [← w]
  exact ⟨header_cancel h ok,by rintro ⟨rfl,rfl⟩; rfl⟩

end Closure.Normal
