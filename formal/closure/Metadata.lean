import Body

/-! CL2 metadata at a fixed public prior. Both byte fields and indexed
fields use an edit support followed by nonzero XOR octets. A field length
change can carry information even when there are no changed octets. -/
namespace Closure

structure Edit where
  indexed : Bool
  extent : Nat
  changes : Rows

abbrev Field := Row Edit

structure Header where
  count : Nat
  edits : List Field

def tag (e : Edit) := e.indexed.toNat * 2^63 + e.extent

def editSites (e : Field) :=
  (e.1,e.2.indexed,e.2.extent,e.2.changes.map Prod.fst)

def editBytes (e : Field) :=
  digits (tag e.2) ++ placement e.2.extent (e.2.changes.map Prod.fst)

def editValues (e : Field) := values .octet e.2.changes

def headerSupport (h : Header) :=
  digits h.count ++ (placement h.count (h.edits.map Prod.fst) ++ h.edits.flatMap editBytes)

def headerBytes (h : Header) := headerSupport h ++ h.edits.flatMap editValues

def typedEdit (e : Field) :=
  e.2.extent < 2^63 ∧ ready e.2.extent .octet e.2.changes

def typedHeader (h : Header) :=
  Inside 0 h.count (h.edits.map Prod.fst) ∧ ∀ x ∈ h.edits, typedEdit x

theorem untag {x y : Edit} (a : x.extent < 2^63) (b : y.extent < 2^63)
    (h : tag x = tag y) : x.indexed = y.indexed ∧ x.extent = y.extent := by
  cases hx : x.indexed <;> cases hy : y.indexed <;>
    simp [tag,hx,hy,Bool.toNat] at h ⊢ <;> omega

private theorem edits_step {x y : Field} {u v : Tape}
    (a : typedEdit x) (b : typedEdit y) (e : x.1 = y.1)
    (t : editBytes x ++ u = editBytes y ++ v) : editSites x = editSites y ∧ u = v := by
  simp only [editBytes,List.append_assoc] at t
  obtain ⟨tagEq,r⟩ := split_digits t
  obtain ⟨kindEq,sizeEq⟩ := untag a.1 b.1 tagEq
  have ix := a.2.1
  rw [sizeEq] at r ix
  obtain ⟨sitesEq,rest⟩ := split_placement ix b.2.1 r
  exact ⟨by simp only [editSites,e,kindEq,sizeEq,sitesEq],rest⟩

theorem split_header_support {x y : Header} {u v : Tape}
    (a : typedHeader x) (b : typedHeader y)
    (eq : headerSupport x ++ u = headerSupport y ++ v) :
    x.count = y.count ∧ x.edits.map editSites = y.edits.map editSites ∧ u = v := by
  simp only [headerSupport,List.append_assoc] at eq
  obtain ⟨countEq,r⟩ := split_digits eq
  have ix := a.1
  rw [countEq] at r ix
  obtain ⟨idx,t⟩ := split_placement ix b.1 r
  exact ⟨countEq,concatenate edits_step a.2 b.2 idx t⟩

private theorem octets_step {x y : Field} {u v : Tape}
    (a : typedEdit x) (b : typedEdit y) (e : editSites x = editSites y)
    (t : editValues x ++ u = editValues y ++ v) : id x = id y ∧ u = v := by
  rcases x with ⟨i,k,n,x⟩
  rcases y with ⟨j,l,m,y⟩
  simp only [editSites,Prod.mk.injEq] at e
  obtain ⟨rfl,rfl,rfl,idx⟩ := e
  obtain ⟨rows,tail⟩ := split_values a.2.2 b.2.2 idx t
  change x = y at rows
  exact ⟨by rw [rows],tail⟩

theorem split_header {x y : Header} {u v : Tape}
    (a : typedHeader x) (b : typedHeader y)
    (eq : headerBytes x ++ u = headerBytes y ++ v) : x = y ∧ u = v := by
  simp only [headerBytes,List.append_assoc] at eq
  obtain ⟨ct,sites,r⟩ := split_header_support a b eq
  obtain ⟨fields,t⟩ := concatenate (view:=id) (bytes:=editValues) octets_step a.2 b.2 sites r
  simp only [List.map_id] at fields
  cases x
  cases y
  simp_all only [Header.mk.injEq,and_self]

/-- Replaying the same XOR edits on the same inherited field recovers every
octet. The prior function already includes the type/extent reset to zero. -/
def delta (old new : Nat → Nat) (i : Nat) := old i ^^^ new i

theorem field_replay (old new : Nat → Nat) : delta old (delta old new) = new := by
  funext i
  exact undo_edit _ _

theorem exception_iff (old new : Nat → Nat) (i : Nat) :
    delta old new i ≠ 0 ↔ old i ≠ new i := not_congr (edit_support _ _)

end Closure
