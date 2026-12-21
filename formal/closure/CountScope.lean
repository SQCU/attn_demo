import NormalForm
import Inverse

/-! An interval of possible cardinalities. The lower bound is zero for
an unrestricted support and one for a support known to be occupied.
Use the existing integer value at every genuine choice. -/
namespace Closure.Normal

def countWord (lo n k : Nat) := if lo < n then digits k else []

theorem question_word {lo n k : Nat} (a : lo ≤ k) (_b : k ≤ n) :
    countWord lo n k =
    send (form (.count lo) (n-lo+1)) (n-lo+1) (k-lo) := by
  by_cases h : lo < n
  · simp [form,send,countWord,h,show n-lo ≠ 0 by omega,Nat.add_sub_of_le a]
  · simp [form,send,countWord,h,show n-lo+1 = 1 by omega]

theorem only_forced {lo n k : Nat} (a : lo ≤ k) (b : k ≤ n) :
    countWord lo n k = [] ↔ (∀ j, lo ≤ j → j ≤ n → j = k) := by
  by_cases h : lo < n
  · simp only [countWord,h,↓reduceIte,digits_nonempty]
    constructor
    · exact False.elim
    · intro all
      have := all lo (by omega) (by omega)
      have := all n (by omega) (by omega)
      omega
  · simp only [countWord,h,↓reduceIte]
    exact ⟨fun _ j l u => by omega, fun _ => trivial⟩

def place (lo n : Nat) (xs : List Nat) :=
  countWord lo n xs.length ++ runs (n-xs.length) xs.length (coalesce (gaps 0 xs))

/-- A required count without an answer is a contradiction. An inferred
count uses exactly the same run visitor with no number consumed. -/
def atScope (lo n : Nat) (w : Tape) (xs : List Nat) (tail : Tape) :=
  ∃ k u ss, lo ≤ k ∧ k ≤ n ∧ consume (lo<n) k w u ∧
    Visit (n-k) k u ss tail ∧ xs = sites 0 (expand ss)

theorem scope_iff {lo n : Nat} {xs : List Nat} {w t : Tape} :
    atScope lo n w xs t ↔ lo ≤ xs.length ∧ Inside 0 n xs ∧ w = place lo n xs ++ t := by
  constructor
  · rintro ⟨k,u,ss,a,b,c,r,rfl⟩
    obtain ⟨ok,bytes⟩ := visit_iff.mp r
    obtain ⟨size,budget⟩ := expanded_size ok
    obtain ⟨inv,len⟩ := place_gaps 0 (expand ss)
    exact ⟨by omega, inside_sites (by omega),by
      rw [consumed.mp c,bytes,place,inv,len,size,coalesce_expand ok,List.append_assoc]
      rfl⟩
  · rintro ⟨a,h,rfl⟩
    have bound := gap_budget h
    rw [place,List.append_assoc]
    refine ⟨xs.length,_,coalesce (gaps 0 xs),a,by omega,consumed.mpr rfl,
      visit_iff.mpr ⟨placement_fits h,rfl⟩,?_⟩
    rw [expand_coalesce,gaps_inverse h]

theorem scope_cancel {lo n : Nat} {xs ys : List Nat} {u v : Tape}
    (a : lo ≤ xs.length) (b : lo ≤ ys.length) (x : Inside 0 n xs) (y : Inside 0 n ys)
    (eq : place lo n xs ++ u = place lo n ys ++ v) :
    xs = ys ∧ u = v := by
  have hx := gap_budget x
  have hy := gap_budget y
  apply split_placement x y
  by_cases h : lo < n
  · have pos : 0 < n := by omega
    simpa only [place,placement,countWord,countBytes,h,pos,↓reduceIte] using eq
  · have len : xs.length = ys.length := by omega
    simp only [place,countWord,h,↓reduceIte,List.nil_append] at eq
    rw [len] at eq
    simp only [placement,List.append_assoc,len,eq]

/-- Same storage tag and extent plus a changed field entail nonempty edits.
A changed extent or storage type can instead explain the whole difference. -/
def lower (prior : Nat → Nat) (e : Field) := if tag e.2 = prior e.1 then 1 else 0

def edits (prior : Nat → Nat) (e : Field) :=
  digits (tag e.2) ++ place (lower prior e) e.2.extent (e.2.changes.map Prod.fst)

def header (prior : Nat → Nat) (h : Header) :=
  digits h.count ++ (placement h.count (h.edits.map Prod.fst) ++
    (h.edits.flatMap (edits prior) ++ h.edits.flatMap editValues))

def occupied (c : Chart) (b : Block) := place 1 (c.extent b.1) (b.2.map Prod.fst)

def body (c : Chart) (xs : Body) :=
  placement c.sections (xs.map Prod.fst) ++
    (xs.flatMap (occupied c) ++ xs.flatMap (groupValues c))

end Closure.Normal
