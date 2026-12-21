import Wire

/-! A finite dependent question tree, after fixing the public environment.
The answer changes the continuation. A cut is an observable, silent step.
See docs/metadata-bidirectional-ocaml.md. -/
namespace Closure

/-- A natural rank with lower bound, an octet, or the CL2 mandatory count.
A count on a known nonempty scope starts at one. -/
inductive Format where
  | rank (lo : Nat)
  | octet (lo : Nat)
  | count (lo : Nat)

def send (mode : Format) (n i : Nat) : Tape :=
  match mode with
  | .rank lo => if n = 1 then [] else digits (lo + i)
  | .octet lo => [lo + i]
  | .count lo => digits (lo + i)

theorem split_send {mode : Format} {n : Nat} {i j : Fin n} {x y : Tape}
    (eq : send mode n i.val ++ x = send mode n j.val ++ y) :
    i = j ∧ x = y := by
  cases mode with
  | rank lo =>
    by_cases h : n = 1
    · simp [send,h] at eq
      exact ⟨Fin.ext (by omega),eq⟩
    · simp only [send,h,↓reduceIte] at eq
      obtain ⟨v,t⟩ := split_digits eq
      exact ⟨Fin.ext (by omega),t⟩
  | octet lo =>
    simp only [send,List.cons_append,List.nil_append,List.cons.injEq] at eq
    exact ⟨Fin.ext (by omega),eq.2⟩
  | count lo =>
    obtain ⟨v,t⟩ := split_digits eq
    exact ⟨Fin.ext (by omega),t⟩

inductive Program (L : Type) where
  | stop
  | cut (view : L) (next : Program L)
  | ask (slot : L) (mode : Format) (n : Nat) (next : Fin n → Program L)

inductive Fact (L : Type) where
  | recorded (slot : L) (answer : Nat)
  | visible (view : L)

variable {L : Type}

/-- A derivation relates the complete observation, including cut disclosures,
to bytes. It names no preferred direction of evaluation. -/
inductive Derives : Program L → List (Fact L) → Tape → Prop
  | stop : Derives .stop [] []
  | cut {v p xs b} (d : Derives p xs b) :
      Derives (.cut v p) (.visible v :: xs) b
  | ask {s m n k xs b} (i : Fin n) (d : Derives (k i) xs b) :
      Derives (.ask s m n k) (.recorded s i.val :: xs) (send m n i.val ++ b)

variable {p : Program L} {xs ys : List (Fact L)} {a b : Tape}

/-- No two observations, including their silent choices and cuts, can
consume the same bytes. A second publication may already be in the buffer. -/
theorem Derives.cancel (h : Derives p xs a) (g : Derives p ys b)
    {u v : Tape} (eq : a ++ u = b ++ v) : xs = ys ∧ u = v := by
  induction h generalizing ys b with
  | stop => cases g; exact ⟨rfl,eq⟩
  | cut d ih =>
    cases g with
    | cut e =>
      obtain ⟨s,t⟩ := ih e eq
      exact ⟨by rw [s], t⟩
  | ask i d ih =>
    cases g with
    | ask j e =>
      rw [List.append_assoc,List.append_assoc] at eq
      obtain ⟨s,t⟩ := split_send eq
      subst j
      obtain ⟨s',t'⟩ := ih e t
      exact ⟨by rw [s'],t'⟩

theorem Derives.unique (h : Derives p xs a) (g : Derives p ys b)
    (eq : xs = ys) : a = b := by
  induction h generalizing ys b with
  | stop => cases g; rfl
  | cut d ih => cases g with | cut e => exact ih e (List.cons.inj eq).2
  | ask i d ih =>
    cases g with
    | ask j e =>
      have ij : i = j := Fin.ext (Fact.recorded.inj (List.cons.inj eq).1).2
      subst j
      rw [ih e (List.cons.inj eq).2]

theorem Derives.canonical (h : Derives p xs a) (g : Derives p ys b) :
    a = b ↔ xs = ys :=
  ⟨fun e => (h.cancel g (u:=[]) (v:=[]) (by rw [e])).1,h.unique g⟩

/-- Only reachable alternatives count as evidence for sparse omission.
The caller must discharge productivity for the chosen source grammar. -/
inductive Live : Program L → Prop
  | stop : Live .stop
  | cut {v p} (h : Live p) : Live (.cut v p)
  | ask {s m n k} (nonempty : 0 < n) (each : ∀ i : Fin n, Live (k i)) :
      Live (.ask s m n k)

theorem Live.has_run (h : Live p) : ∃ xs a, Derives p xs a := by
  induction h with
  | stop => exact ⟨_,_,.stop⟩
  | cut _ ih =>
    obtain ⟨_,_,d⟩ := ih
    exact ⟨_,_,.cut d⟩
  | ask pos _ ih =>
    obtain ⟨_,_,d⟩ := ih ⟨0,pos⟩
    exact ⟨_,_,.ask _ d⟩

theorem Live.every_answer {s m n k} (h : Live (.ask (L:=L) s m n k)) (i : Fin n) :
    ∃ xs a, Derives (.ask s m n k) (.recorded s i.val :: xs) (send m n i.val ++ a) := by
  cases h with
  | ask _ each =>
    obtain ⟨_,_,d⟩ := (each i).has_run
    exact ⟨_,_,.ask i d⟩

/-- The observable machine state of a prefix is its residual language. -/
def residual (p : Program L) (seen : Tape) (xs : List (Fact L)) (tail : Tape) :=
  Derives p xs (seen ++ tail)

theorem fragment (p : Program L) (u v : Tape) :
    residual p (u ++ v) = fun xs t => residual p u xs (v ++ t) := by
  funext xs t
  simp only [residual,List.append_assoc]

theorem final_unique (h : residual p a xs []) (g : residual p a ys b) :
    xs = ys ∧ b = [] := by
  simp only [residual,List.append_nil] at h
  have e := h.cancel g (u:=b) (v:=[]) (by simp)
  exact e

/-- The progress claim is explicitly limited to prefixes admitting a completion. -/
theorem progress (h : residual p a xs b) :
    residual p a xs [] ∨ ∃ digit tail, residual p (a ++ [digit]) xs tail := by
  cases b with
  | nil => exact .inl h
  | cons d t => exact .inr ⟨d,t, by simpa [fragment] using h⟩

end Closure
