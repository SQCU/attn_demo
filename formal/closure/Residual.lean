import Branches

/-! The receiver only consults the public residual language. A finite
derivation witnesses viability. A silent transition advances the original
program, including the enclosing scope and any cuts. -/
namespace Closure.Normal

inductive ReadPath : Language → Tape → Tape → Tape → Prop
  | done {r : Language} {t} (ok : r []) : ReadPath r t [] t
  | inferred {r b w xs t} (only : ¬other r b) (rest : ReadPath (branch r b) w xs t) :
      ReadPath r w (b::xs) t
  | selected {r b w xs t} (alt : other r b) (rest : ReadPath (branch r b) w xs t) :
      ReadPath r (b::w) (b::xs) t

theorem path_iff {r : Language} {w xs t : Tape} :
    ReadPath r w xs t ↔ r xs ∧ w = spell r xs ++ t := by
  constructor
  · intro d
    induction d with
    | done ok => exact ⟨ok,rfl⟩
    | inferred only _ ih => exact ⟨ih.1,by simp [spell,only,ih.2]⟩
    | selected alt _ ih => exact ⟨ih.1,by simp [spell,alt,ih.2]⟩
  · rintro ⟨ok,rfl⟩
    induction xs generalizing r with
    | nil => exact .done ok
    | cons b xs ih =>
      have more := ih (r:=branch r b) ok
      by_cases alt : other r b
      · simpa only [spell,alt,↓reduceIte,List.cons_append] using ReadPath.selected alt more
      · simpa only [spell,alt,↓reduceIte] using ReadPath.inferred alt more

theorem read_unique {r : Language} {w xs ys u v : Tape} (h : PrefixFree r)
    (x : ReadPath r w xs u) (y : ReadPath r w ys v) : xs = ys ∧ u = v :=
  spell_cancel h (path_iff.mp x).1 (path_iff.mp y).1
    ((path_iff.mp x).2.symm.trans (path_iff.mp y).2)

/-- A viable incomplete prefix is always awaiting a real choice. -/
theorem awaiting {r : Language} {p : Tape} (live : ∃ t, image r (p ++ t))
    (unfinished : ¬image r p) :
    ∃ b c t u, b ≠ c ∧ image r (p ++ b::t) ∧ image r (p ++ c::u) := by
  obtain ⟨t,h⟩ := live
  cases t with
  | nil => simp [unfinished] at h
  | cons b t =>
    obtain ⟨c,u,ne,e⟩ := branches r p b t h
    exact ⟨b,c,t,u,Ne.symm ne,h,e⟩

variable {L : Type} {p : Program L}

/-- The reference program fixes every public answer, release and cut.
Observable stop versus continue choices belong inside this language. -/
def language (p : Program L) : Language := fun w => ∃ xs, Derives p xs w

theorem language_free (p : Program L) : PrefixFree (language p) := by
  rintro x t ⟨xs,d⟩ ⟨ys,g⟩
  exact (d.cancel g (u:=t) (v:=[]) (by simp)).2

def reads (p : Program L) (w : Tape) (ys : List (Fact L)) (rest : Tape) :=
  ∃ a, ReadPath (language p) w a rest ∧ Derives p ys a

/-- Invert a reduced complete program in front of an arbitrary suffix.
The recovered trace includes all silent answers and logical cuts. -/
theorem trace_inverse {xs ys : List (Fact L)} {a u v : Tape} (d : Derives p xs a) :
    reads p (spell (language p) a ++ u) ys v ↔ xs = ys ∧ u = v := by
  have path : ReadPath (language p) (spell (language p) a ++ u) a u :=
    path_iff.mpr ⟨⟨xs,d⟩,rfl⟩
  constructor
  · rintro ⟨b,h,g⟩
    obtain ⟨e,t⟩ := read_unique (language_free p) path h
    exact ⟨(d.canonical g).mp e,t⟩
  · rintro ⟨rfl,rfl⟩
    exact ⟨a,path,d⟩

/-- Restricting to any viable original prefix and then contracting has
exactly the same remaining traces as contracting and then restricting. -/
theorem trace_prefix {x a b : Tape} {xs : List (Fact L)}
    (viable : language p (x ++ a)) :
    reads p (spell (language p) x ++ b) xs [] ↔
    ∃ t, residual p x xs t ∧ spell (fun w => language p (x ++ w)) t = b := by
  constructor
  · rintro ⟨y,h,d⟩
    obtain ⟨ok,e⟩ := path_iff.mp h
    obtain ⟨t,rfl,s⟩ := reflect_prefix (language_free p) viable ok (b:=b) (by simpa using e.symm)
    exact ⟨t,d,s⟩
  · rintro ⟨t,d,rfl⟩
    exact ⟨x++t,path_iff.mpr ⟨⟨xs,d⟩,by rw [spell_append,List.append_nil]⟩,d⟩

end Closure.Normal
