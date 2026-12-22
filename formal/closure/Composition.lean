import Residual
import Bounded

/-! When is contracting one field at a time equivalent to contracting the
whole language? Each advertised answer must admit a continuation. A later
question may depend on the answer, and cuts need no byte of their own. -/
namespace Closure.Normal

/-- Every word begins with a complete field and every field is reachable. -/
def Front (f r : Language) :=
  (∀ a, f a → ∃ t, r (a ++ t)) ∧
  (∀ w, r w → ∃ a t, f a ∧ w = a ++ t)

/-- Up to the end of this field, the receiver can use just its public
language. Future branches can differ arbitrarily after that point. -/
theorem front_spell {f r : Language} (h : PrefixFree f) (g : Front f r) {x : Tape} (ok : f x) :
    spell r x = spell f x := by
  induction x generalizing f r with
  | nil => rfl
  | cons b x ih =>
    have peel : ∀ c t, r (c::t) → ∃ a u, f (c::a) ∧ t = a ++ u := by
      intro c t w
      obtain ⟨a,u,fa,e⟩ := g.2 _ w
      cases a with
      | nil => cases h (x:=[]) (t:=b::x) fa ok
      | cons d a =>
        obtain ⟨rfl,tail⟩ := List.cons.inj e
        exact ⟨a,u,fa,tail⟩
    have same : other r b ↔ other f b := by
      constructor
      · rintro ⟨c,t,ne,w⟩
        obtain ⟨a,_,fa,_⟩ := peel c t w
        exact ⟨c,a,ne,fa⟩
      · rintro ⟨c,t,ne,fa⟩
        obtain ⟨u,w⟩ := g.1 _ fa
        exact ⟨c,t++u,ne,w⟩
    have tail : Front (branch f b) (branch r b) :=
      ⟨fun a ha => g.1 (b::a) ha,fun w nw => peel b w nw⟩
    have sub := ih (subtree h b) tail ok
    by_cases alt : other r b
    · simp only [spell,alt,same.mp alt,↓reduceIte,sub]
    · simp only [spell,alt,mt same.mpr alt,↓reduceIte,sub]

/-- The legal spellings of just one question in the reference program. -/
def field (m : Format) (n : Nat) : Language := fun w => ∃ i : Fin n, w = send m n i.val

theorem field_free (m : Format) (n : Nat) : PrefixFree (field m n) := by
  rintro _ t ⟨i,rfl⟩ ⟨j,e⟩
  exact (split_send (mode:=m) (i:=i) (j:=j) (x:=t) (y:=[]) (by simpa using e)).2

/-- Executable local rule. The fixed signature is external framing.
An octet question ranges over the stated consecutive raw byte choices. -/
def put (m : Format) {n : Nat} (i : Fin n) : Tape :=
  match m with
  | .rank lo | .count lo => bounded lo (lo+n-1) (digits (lo+i.val))
  | .octet lo => if n=1 then [] else [lo+i.val]

private theorem naturals {m : Format} {n lo : Nat} (pos : 0<n)
    (uses : ∀ i : Fin n, send m n i.val = digits (lo+i.val)) :
    field m n = word lo (lo+n-1) := by
  funext w
  apply propext
  constructor
  · rintro ⟨i,rfl⟩
    exact ⟨lo+i.val,by omega,by omega,uses i⟩
  · rintro ⟨j,a,b,rfl⟩
    refine ⟨⟨j-lo,by omega⟩,?_⟩
    rw [uses]
    simp only [Nat.add_sub_of_le a]

theorem field_spell (m : Format) {n : Nat} (i : Fin n) :
    spell (field m n) (send m n i.val) = put m i := by
  have pos : 0 < n := Nat.zero_lt_of_lt i.isLt
  cases m with
  | count lo =>
    rw [naturals (lo:=lo) pos (fun _ => rfl)]
    exact (bounded_eq ⟨lo+i.val,by omega,by omega,rfl⟩).symm
  | rank lo =>
    by_cases one : n=1
    · rw [put,send,ite_eq_left one,show lo+n-1=lo by omega]
      cases digits (lo+i.val) <;> simp [bounded,spell]
    · rw [naturals (lo:=lo) pos (fun _ => by simp [send,one])]
      simp only [put,send,one,↓reduceIte]
      exact (bounded_eq ⟨lo+i.val,by omega,by omega,rfl⟩).symm
  | octet lo =>
    by_cases one : n=1
    · rw [put,ite_eq_left one]
      apply sole_word (r:=field (.octet lo) n) ⟨i,rfl⟩
      rintro _ ⟨j,rfl⟩
      rw [show j=i from Fin.ext (by omega)]
    · have alt : other (field (.octet lo) n) (lo+i.val) := by
        let j : Fin n := ⟨if i.val=0 then 1 else 0,by split <;> omega⟩
        have ne : j.val ≠ i.val := by simp only [j]; split <;> omega
        exact ⟨lo+j.val,[],by omega,j,rfl⟩
      simp only [put,send,one,spell,alt,↓reduceIte]

variable {L : Type} {p : Program L} {s : L} {m : Format} {n : Nat} {k : Fin n → Program L}

private theorem front_ask (h : Live (.ask s m n k)) :
    Front (field m n) (language (.ask s m n k)) := by
  constructor
  · rintro _ ⟨i,rfl⟩
    obtain ⟨_,_,d⟩ := h.every_answer i
    exact ⟨_,_,d⟩
  · rintro w ⟨_,d⟩
    cases d with
    | ask i g => exact ⟨_,_,⟨i,rfl⟩,rfl⟩

private theorem after_ask (i : Fin n) :
    (fun w => language (.ask s m n k) (send m n i.val ++ w)) = language (k i) := by
  funext w
  apply propext
  constructor
  · rintro ⟨xs,d⟩
    generalize e : send m n i.val ++ w = a at d
    cases d with
    | ask j g =>
      obtain ⟨rfl,rfl⟩ := split_send e
      exact ⟨_,g⟩
  · rintro ⟨_,d⟩
    exact ⟨_,.ask i d⟩

/-- The continuation need not be shared between different answers. -/
theorem compose_ask (h : Live (.ask s m n k)) (i : Fin n) (w : Tape) :
    spell (language (.ask s m n k)) (send m n i.val ++ w) =
      put m i ++ spell (language (k i)) w := by
  rw [spell_append,front_spell (field_free m n) (front_ask h) ⟨i,rfl⟩,
      field_spell,after_ask]

private theorem cut_language (v : L) (q : Program L) :
    language (.cut v q) = language q := by
  funext w
  apply propext
  constructor
  · rintro ⟨_,d⟩
    cases d with
    | cut g => exact ⟨_,g⟩
  · rintro ⟨_,g⟩
    exact ⟨_,.cut g⟩

/-- A field-by-field writer. Its output can be computed with no traversal
of unchosen continuations and without constructing a language. -/
inductive Emits : Program L → List (Fact L) → Tape → Prop
  | stop : Emits .stop [] []
  | cut {v p xs b} (d : Emits p xs b) : Emits (.cut v p) (.visible v :: xs) b
  | ask {q m n k xs b} (i : Fin n) (d : Emits (k i) xs b) :
      Emits (.ask q m n k) (.recorded q i.val :: xs) (put m i ++ b)

theorem local_global {xs : List (Fact L)} {w : Tape} (h : Live p) :
    Emits p xs w ↔ ∃ a, Derives p xs a ∧ w = spell (language p) a := by
  induction h generalizing xs w with
  | stop =>
    constructor
    · intro d
      cases d
      exact ⟨_,.stop,rfl⟩
    · rintro ⟨_,d,rfl⟩
      cases d
      exact .stop
  | cut _ ih =>
    constructor
    · intro d
      cases d with
      | cut e =>
        obtain ⟨a,g,rfl⟩ := ih.mp e
        exact ⟨a,.cut g,by rw [cut_language]⟩
    · rintro ⟨_,d,rfl⟩
      cases d with
      | cut e =>
        rw [cut_language]
        exact .cut (ih.mpr ⟨_,e,rfl⟩)
  | @ask q m n k pos each ih =>
    have liveQ : Live (.ask q m n k) := .ask pos each
    constructor
    · intro d
      cases d with
      | ask i e =>
        obtain ⟨a,g,rfl⟩ := (ih i).mp e
        exact ⟨_,.ask i g,(compose_ask liveQ i a).symm⟩
    · rintro ⟨_,d,rfl⟩
      cases d with
      | ask i e =>
        rw [compose_ask liveQ]
        exact .ask i ((ih i).mpr ⟨_,e,rfl⟩)

/-- The local writer and the independent residual reader recover every
fact, including silent bindings and cuts, leaving an arbitrary suffix. -/
theorem reversal {xs ys : List (Fact L)} {w u v : Tape} (h : Live p) (e : Emits p xs w) :
    reads p (w ++ u) ys v ↔ xs = ys ∧ u = v := by
  obtain ⟨a,d,rfl⟩ := (local_global h).mp e
  exact trace_inverse d

theorem reemit {xs : List (Fact L)} {w v : Tape} (h : Live p) :
    reads p w xs v ↔ ∃ b, Emits p xs b ∧ w = b ++ v := by
  constructor
  · rintro ⟨a,path,d⟩
    exact ⟨_,(local_global h).mpr ⟨a,d,rfl⟩,(path_iff.mp path).2⟩
  · rintro ⟨b,e,rfl⟩
    exact (reversal h e).mpr ⟨rfl,rfl⟩

/-- Every emitted octet can be changed at this very prefix, with some
possibly different legal continuation. Framing is outside the dialogue. -/
theorem real_choice {xs : List (Fact L)} {a b t} (h : Live p)
    (e : Emits p xs (a ++ b::t)) :
    ∃ c u ys, c ≠ b ∧ Emits p ys (a ++ c::u) := by
  obtain ⟨w,d,eq⟩ := (local_global h).mp e
  obtain ⟨c,u,ne,v,⟨ys,g⟩,same⟩ :=
    branches (language p) a b t ⟨w,⟨xs,d⟩,eq.symm⟩
  exact ⟨c,u,ys,ne,(local_global h).mpr ⟨v,g,same.symm⟩⟩

/-- A cut through a digit, including an inferred digit, has exactly the
residual continuations obtained by restricting the reference language. -/
theorem local_prefix {x a b : Tape} {xs : List (Fact L)}
    (h : Live p) (viable : language p (x ++ a)) :
    Emits p xs (spell (language p) x ++ b) ↔
    ∃ t, residual p x xs t ∧ spell (fun w => language p (x ++ w)) t = b := by
  rw [← trace_prefix viable,reemit h]
  simp

end Closure.Normal
