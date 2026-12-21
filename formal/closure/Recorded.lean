import Stream
import Read
import Publication

/-! Concrete inverse fibers at the CL2 body boundary. The quantifiers range
over every well-formed candidate body and arbitrary following bytes.
The source handoff determines a chart before any of these bytes arrive. -/
namespace Closure.Recorded

private theorem short {n : Nat} (h : n < 128) : digits n = [n] := by
  rw [digits]
  simp [h]

def ports : Chart := ⟨3, fun i => 2^i, fun _ => .coeff (2^18) (2^18) false⟩

def instructions : Body :=
  [(0,[(0,.pos 4)]), (1,[(0,.pos 3),(1,.pos 8)]), (2,[(0,.pos 24),(1,.pos 17)])]

/-- operands/implicit.wire from 74 and operands/shuffled.wire from 84. -/
def portBytes : Tape := [3,1,2,2,0,1,8,6,16,48,34]

private theorem program_typed : declared ports instructions := by
  simp [ports,instructions,declared,known,ready,Inside,allowed,legal]
  constructor <;> rintro a b (⟨_,rfl⟩|⟨_,rfl⟩) <;> decide

private theorem program_written : bodyBytes ports instructions = portBytes := by
  simp [ports,instructions,portBytes,bodyBytes,support,placement,countBytes,siteBytes,
    gaps,coalesce,prepend,runs,groupValues,values,emit,width,rank,Bool.toNat,send,short]

theorem instruction_fiber {xs : Body} {u v : Tape} (h : declared ports xs) :
    bodyBytes ports xs ++ u = portBytes ++ v ↔ xs = instructions ∧ u = v := by
  rw [← program_written]
  exact ⟨split_body h program_typed,by rintro ⟨rfl,rfl⟩; rfl⟩

def meter : Chart := ⟨1,fun _ => 1000000000,fun _ => .coeff (2^31-1) (2^31) false⟩
def readings (first : Nat) : Body :=
  [(0,[(0,.pos first),(1,.neg 0),(5,.neg 1),(6,.pos 0)])]

/-- Both meter bodies start at offset 95. Keep the first positive magnitude
symbolic. Its internal index is its magnitude minus one. -/
theorem reading_fiber {xs : Body} {u v : Tape} (h : declared meter xs)
    {first : Nat} (bound : first < 2^31-1) :
    bodyBytes meter xs ++ u = [1,4,0,1,2,1] ++ digits (first+first) ++ [1,3,0] ++ v ↔
    xs = readings first ∧ u = v := by
  have hr : declared meter (readings first) := by
    simp [meter,readings,declared,known,ready,Inside,allowed,legal]
    rintro a b (⟨_,rfl⟩|⟨_,rfl⟩|⟨_,rfl⟩|⟨_,rfl⟩) <;> first | exact bound | decide
  have small : min first (2^31) = first := Nat.min_eq_left (by omega)
  have eq : bodyBytes meter (readings first) =
      [1,4,0,1,2,1] ++ digits (first+first) ++ [1,3,0] := by
    simp [meter,readings,bodyBytes,support,placement,countBytes,siteBytes,
      gaps,coalesce,prepend,runs,groupValues,values,emit,width,rank,Bool.toNat,send,small]
    simp [short]
  rw [← eq]
  exact ⟨split_body h hr,by rintro ⟨rfl,rfl⟩; rfl⟩

/-- The second release replaces V by W. Both have extent one.
Only header field four changes. Its XOR edit is one. -/
def units : Header := ⟨6,[(4,⟨false,1,[(0,.pos 0)]⟩)]⟩

theorem unit_change {x : Header} {u v : Tape} (h : typedHeader x) :
    headerBytes x ++ u = [6,1,4,1,1,1] ++ v ↔ x = units ∧ u = v := by
  have t : typedHeader units := by
    simp [units,typedHeader,typedEdit,Inside,ready,allowed,legal]
  have e : headerBytes units = [6,1,4,1,1,1] := by
    simp [units,headerBytes,headerSupport,editBytes,editValues,tag,Bool.toNat,
      placement,countBytes,gaps,coalesce,prepend,runs,values,emit,raw,short]
  rw [← e]
  exact ⟨split_header h t,by rintro ⟨rfl,rfl⟩; rfl⟩

end Closure.Recorded
