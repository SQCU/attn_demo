import Positions
import Dialogue
import Views

/-! A concrete link from physical sparse pairs to support and value bytes.
The declaration fixes each section's extent and value alphabet. -/
namespace Closure

inductive Scalar where
  | coeff (positive negative : Nat) (observed : Bool)
  | octet

def allowed : Scalar → Coeff → Prop
  | .coeff p m o => legal p m o
  | .octet => legal 127 128 false

def raw : Coeff → Nat
  | .pos k => k+1
  | .neg k => 255-k
  | .zero => 0

def emit : Scalar → Coeff → Tape
  | .coeff p m o, v => send (.rank 0) (width p m o) (rank p m o v)
  | .octet,v => [raw v]

theorem split_scalar {s : Scalar} {x y : Coeff} {u v : Tape}
    (hx : allowed s x) (hy : allowed s y)
    (e : emit s x ++ u = emit s y ++ v) : x = y ∧ u = v := by
  cases s with
  | octet =>
    simp only [emit,List.cons_append,List.nil_append,List.cons.injEq] at e
    refine ⟨?_,e.2⟩
    have h := e.1
    cases x <;> cases y <;> simp [raw,allowed,legal] at hx hy h ⊢ <;> omega
  | coeff p m o =>
    obtain ⟨eq,t⟩ := split_send (mode:=.rank 0) (i:=⟨_,rank_in_range hx⟩)
      (j:=⟨_,rank_in_range hy⟩) e
    have r : rank p m o x = rank p m o y := congrArg Fin.val eq
    exact ⟨(recover hx).symm.trans ((congrArg (fromRank p m o) r).trans (recover hy)), t⟩

/-- Process consecutive records with an already determined typed address.
First recover all placements. Then use the same rule to recover all values. -/
theorem concatenate {X A B : Type} {good : X → Prop} {address : X → A}
    {view : X → B} {bytes : X → Tape}
    (step : ∀ {x y : X} {u v : Tape}, good x → good y → address x = address y →
        bytes x ++ u = bytes y ++ v → view x = view y ∧ u = v)
    {xs ys : List X} {u v : Tape}
    (hx : ∀ x ∈ xs, good x) (hy : ∀ y ∈ ys, good y)
    (same : xs.map address = ys.map address)
    (e : xs.flatMap bytes ++ u = ys.flatMap bytes ++ v) :
    xs.map view = ys.map view ∧ u = v := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => exact ⟨rfl,e⟩
    | cons => cases same
  | cons x xs ih =>
    cases ys with
    | nil => cases same
    | cons y ys =>
      simp only [List.flatMap_cons,List.append_assoc] at e
      obtain ⟨a,tail⟩ := List.cons.inj same
      obtain ⟨b,r⟩ := step (hx x (by simp)) (hy y (by simp)) a e
      obtain ⟨bs,t⟩ := ih (ys:=ys) (fun z f => hx z (by simp [f]))
        (fun z f => hy z (by simp [f])) tail r
      exact ⟨by simp only [List.map_cons,b,bs],t⟩

abbrev Rows := List (Row Coeff)

def values (s : Scalar) (rs : Rows) := rs.flatMap (fun p => emit s p.2)

theorem split_values {s : Scalar} {xs ys : Rows} {u v : Tape}
    (hx : ∀ x ∈ xs, allowed s x.2) (hy : ∀ y ∈ ys, allowed s y.2)
    (same : xs.map Prod.fst = ys.map Prod.fst)
    (e : values s xs ++ u = values s ys ++ v) : xs = ys ∧ u = v := by
  have step : ∀ {x y : Row Coeff} {u v : Tape},
      allowed s x.2 → allowed s y.2 → x.1 = y.1 →
      emit s x.2 ++ u = emit s y.2 ++ v → id x = id y ∧ u = v := by
    intro x y u v a b c d
    obtain ⟨f,g⟩ := split_scalar a b d
    exact ⟨Prod.ext c f,g⟩
  simpa using concatenate (good:=fun x : Row Coeff => allowed s x.2)
    (bytes:=fun x => emit s x.2) (view:=id) step hx hy same e

def ready (n : Nat) (s : Scalar) (xs : Rows) :=
  Inside 0 n (xs.map Prod.fst) ∧ ∀ x ∈ xs, allowed s x.2

def sectionBytes (n : Nat) (s : Scalar) (xs : Rows) :=
  placement n (xs.map Prod.fst) ++ values s xs

theorem split_section {n : Nat} {s : Scalar} {xs ys : Rows} {u v : Tape}
    (hx : ready n s xs) (hy : ready n s ys)
    (e : sectionBytes n s xs ++ u = sectionBytes n s ys ++ v) :
    xs = ys ∧ u = v := by
  simp only [sectionBytes,List.append_assoc] at e
  obtain ⟨same,t⟩ := split_placement hx.1 hy.1 e
  exact split_values hx.2 hy.2 same t

theorem physical_pairs {n : Nat} {s : Scalar} {xs ys : Rows}
    (unique : Functional xs) (hx : ready n s (normalize xs)) (hy : ready n s (normalize ys)) :
    sectionBytes n s (normalize xs) = sectionBytes n s (normalize ys) ↔ xs.Perm ys := by
  rw [← permutation_iff unique]
  exact ⟨fun h => (split_section hx hy (u:=[]) (v:=[]) (by rw [h])).1,
    fun h => by rw [h]⟩

end Closure
