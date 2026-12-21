import Receiver

/-! An edit address consists of a field number, its new representation
and extent, and a set of occupied octets. Only then can XOR values be read. -/
namespace Closure

abbrev MetadataLayout := Nat × Bool × Nat × List Nat

def readEditLayout (i : Nat) (w : Tape) (z : MetadataLayout) (t : Tape) :=
  ∃ size u, read64 w = some (size,u) ∧
    i = z.1 ∧ z.2.1 = decide (size ≥ 2^63) ∧ z.2.2.1 = size % 2^63 ∧
    readsPlacement z.2.2.1 u z.2.2.2 t

def readChanges (z : MetadataLayout) (w : Tape) (x : Field) (t : Tape) :=
  z.1 = x.1 ∧ z.2.1 = x.2.indexed ∧ z.2.2.1 = x.2.extent ∧
    readValues .octet z.2.2.2 w x.2.changes t

def readHeader (w : Tape) (x : Header) (t : Tape) :=
  ∃ u ids v layouts r, readDigits w = some (x.count,u) ∧
    readsPlacement x.count u ids v ∧ Scan readEditLayout ids v layouts r ∧
    Scan readChanges layouts r x.edits t

def fitsMeta (z : MetadataLayout) :=
  z.2.2.1 < 2^63 ∧ Inside 0 z.2.2.1 z.2.2.2

def lengths (z : MetadataLayout) :=
  digits (z.2.1.toNat * 2^63 + z.2.2.1) ++ placement z.2.2.1 z.2.2.2

def allowedChanges (e : Field) := ∀ x ∈ e.2.changes, allowed .octet x.2

theorem extent_iff {b : Bool} {size n : Nat} :
    size < 2^64 ∧ b = decide (size ≥ 2^63) ∧ n = size % 2^63 ↔
      n < 2^63 ∧ size = b.toNat * 2^63 + n := by
  cases b <;> simp [Bool.toNat] <;> omega

theorem layouts_read {ids : List Nat} {w t : Tape} {zs : List MetadataLayout} :
    Scan readEditLayout ids w zs t ↔ (∀ z ∈ zs, fitsMeta z) ∧ ids = zs.map Prod.fst ∧
      w = zs.flatMap lengths ++ t := by
  apply scan_iff (addr:=Prod.fst) (good:=fitsMeta) (put:=lengths)
  intro i w z t
  simp only [readEditLayout,read64_iff,placement_iff,fitsMeta,lengths,List.append_assoc]
  constructor
  · rintro ⟨size,u,⟨a,rfl⟩,rfl,b,c,d,rfl⟩
    obtain ⟨bound,rfl⟩ := extent_iff.mp ⟨a,b,c⟩
    exact ⟨⟨bound,d⟩,rfl,rfl⟩
  · rintro ⟨⟨bound,valid⟩,rfl,rfl⟩
    obtain ⟨a,b,c⟩ := (extent_iff (b:=z.2.1)).mpr ⟨bound,rfl⟩
    exact ⟨_,_,⟨a,rfl⟩,rfl,b,c,valid,rfl⟩

theorem changes_read {zs : List MetadataLayout} {w t : Tape} {xs : List Field} :
    Scan readChanges zs w xs t ↔ (∀ x ∈ xs, allowedChanges x) ∧ zs = xs.map editSites ∧
      w = xs.flatMap editValues ++ t := by
  apply scan_iff (addr:=editSites) (good:=allowedChanges) (put:=editValues)
  rintro ⟨i,b,n,sites⟩ w x t
  simp only [readChanges,values_iff,allowedChanges,editSites,editValues,Prod.mk.injEq]
  constructor
  · rintro ⟨rfl,rfl,rfl,a,rfl,d⟩
    exact ⟨a,⟨rfl,rfl,rfl,rfl⟩,d⟩
  · rintro ⟨a,⟨rfl,rfl,rfl,rfl⟩,d⟩
    exact ⟨rfl,rfl,rfl,a,rfl,d⟩

theorem header_reads {x : Header} {w t : Tape} :
    readHeader w x t ↔ typedHeader x ∧ w = headerBytes x ++ t := by
  simp only [readHeader,placement_iff,layouts_read,changes_read]
  constructor
  · rintro ⟨u,ids,v,info,r,ct,⟨outer,wire⟩,⟨p,idx,sites⟩,l,inner,vals⟩
    have eq := (write_read ct).symm
    subst info ids r v u
    simp only [List.map_map,Function.comp_def,editSites] at outer
    refine ⟨⟨outer,?_⟩,?_⟩
    · intro e he
      have a := p _ (List.mem_map_of_mem he)
      exact ⟨a.1,a.2,l e he⟩
    · simp only [List.map_map,Function.comp_def,editSites,List.flatMap_map] at eq
      simp only [headerBytes,headerSupport,List.append_assoc]
      exact eq
  · rintro ⟨⟨outer,ok⟩,rfl⟩
    simp only [headerBytes,headerSupport,List.append_assoc]
    refine ⟨_,x.edits.map Prod.fst,_,x.edits.map editSites,_,
      read_written _ _,⟨outer,rfl⟩,⟨?_,?_,?_⟩,?_,rfl,rfl⟩
    · intro z hz
      obtain ⟨e,mem,rfl⟩ := List.mem_map.mp hz
      exact ⟨(ok e mem).1,(ok e mem).2.1⟩
    · simp [editSites,Function.comp_def]
    · rw [List.flatMap_map]
      rfl
    · exact fun e he => (ok e he).2.2

end Closure
