import Scalars
import Stream

/-! Operational body recognition. The types expose precisely which
information is in scope. The site phase cannot access the value phase.
The value phase has a concrete address list for each nonempty section. -/
namespace Closure

abbrev Layout := Nat × List Nat

def readLayout (c : Chart) (i : Nat) (w : Tape) (z : Layout) (t : Tape) :=
  i = z.1 ∧ z.2 ≠ [] ∧ readsPlacement (c.extent i) w z.2 t

def readGroup (c : Chart) (z : Layout) (w : Tape) (b : Block) (t : Tape) :=
  z.1 = b.1 ∧ readValues (c.scalar z.1) z.2 w b.2 t

def readBody (c : Chart) (w : Tape) (xs : Body) (t : Tape) :=
  ∃ ids u info v, readsPlacement c.sections w ids u ∧
    Scan (readLayout c) ids u info v ∧ Scan (readGroup c) info v xs t

def proper (c : Chart) (z : Layout) := z.2 ≠ [] ∧ Inside 0 (c.extent z.1) z.2
def literal (c : Chart) (x : Block) := ∀ e ∈ x.2, allowed (c.scalar x.1) e.2

theorem layout_reads {c : Chart} {ids : List Nat} {u v : Tape} {zs : List Layout} :
    Scan (readLayout c) ids u zs v ↔ (∀ z ∈ zs, proper c z) ∧ ids = zs.map Prod.fst ∧
      u = zs.flatMap (fun z => placement (c.extent z.1) z.2) ++ v := by
  apply scan_iff (addr:=Prod.fst) (good:=proper c)
    (put:=fun z => placement (c.extent z.1) z.2)
  intro i w z t
  simp only [readLayout,placement_iff,proper]
  constructor
  · rintro ⟨rfl,a,b,d⟩
    exact ⟨⟨a,b⟩,rfl,d⟩
  · rintro ⟨⟨a,b⟩,rfl,d⟩
    exact ⟨rfl,a,b,d⟩

theorem group_reads {c : Chart} {info : List Layout} {v t : Tape} {xs : Body} :
    Scan (readGroup c) info v xs t ↔ (∀ x ∈ xs, literal c x) ∧ info = xs.map addresses ∧
      v = xs.flatMap (groupValues c) ++ t := by
  apply scan_iff (addr:=addresses) (good:=literal c) (put:=groupValues c)
  rintro ⟨i,sites⟩ w x tail
  simp only [readGroup,values_iff,literal,addresses,groupValues,Prod.mk.injEq]
  constructor
  · rintro ⟨rfl,a,rfl,b⟩
    exact ⟨a,⟨rfl,rfl⟩,b⟩
  · rintro ⟨a,⟨rfl,rfl⟩,b⟩
    exact ⟨rfl,a,rfl,b⟩

theorem body_reads {c : Chart} {xs : Body} {w t : Tape} :
    readBody c w xs t ↔ declared c xs ∧ w = bodyBytes c xs ++ t := by
  simp only [readBody,placement_iff,layout_reads,group_reads]
  constructor
  · rintro ⟨ids,u,info,v,⟨outer,wire⟩,⟨p,idx,sites⟩,l,inner,vals⟩
    subst info ids v u
    simp only [List.map_map,Function.comp_def,addresses] at outer
    refine ⟨⟨outer,?_⟩,?_⟩
    · intro x hx
      have a := p _ (List.mem_map_of_mem hx)
      exact ⟨by simpa [addresses] using a.1,a.2,l x hx⟩
    · simpa only [bodyBytes,support,List.map_map,Function.comp_def,addresses,
        List.flatMap_map,siteBytes,List.append_assoc] using wire
  · rintro ⟨⟨outer,ok⟩,rfl⟩
    simp only [bodyBytes,support,List.append_assoc]
    refine ⟨xs.map Prod.fst,_,xs.map addresses,_,⟨outer,rfl⟩,⟨?_,?_,?_⟩,?_,rfl,rfl⟩
    · intro z hz
      obtain ⟨x,mem,rfl⟩ := List.mem_map.mp hz
      have a := ok x mem
      exact ⟨fun e => a.1 (List.map_eq_nil_iff.mp e),a.2.1⟩
    · simp [addresses,Function.comp_def]
    · simp [List.flatMap_map,siteBytes,addresses]
    · exact fun x hx => (ok x hx).2.2

end Closure
