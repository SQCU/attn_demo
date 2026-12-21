import Section

/-! The actual order in Session::body. Emit all section identities, then all
site supports, then all values. A group is an occupied section ordinal and
its sparse row. Neither identity nor priority depends on retained siblings. -/
namespace Closure

abbrev Block := Row Rows
abbrev Body := List Block

structure Chart where
  sections : Nat
  extent : Nat → Nat
  scalar : Nat → Scalar

def known (c : Chart) (b : Block) :=
  b.2 ≠ [] ∧ ready (c.extent b.1) (c.scalar b.1) b.2

def declared (c : Chart) (xs : Body) :=
  Inside 0 c.sections (xs.map Prod.fst) ∧ ∀ x ∈ xs, known c x

def addresses (b : Block) := (b.1, b.2.map Prod.fst)
def siteBytes (c : Chart) (b : Block) :=
  placement (c.extent b.1) (b.2.map Prod.fst)
def groupValues (c : Chart) (b : Block) :=
  values (c.scalar b.1) b.2
def support (c : Chart) (xs : Body) :=
  placement c.sections (xs.map Prod.fst) ++ xs.flatMap (siteBytes c)
def bodyBytes (c : Chart) (xs : Body) :=
  support c xs ++ xs.flatMap (groupValues c)

private theorem sites_step {c : Chart} {x y : Block} {u v : Tape}
    (a : known c x) (b : known c y) (e : x.1 = y.1)
    (t : siteBytes c x ++ u = siteBytes c y ++ v) :
    addresses x = addresses y ∧ u = v := by
  rcases x with ⟨j,x⟩
  rcases y with ⟨k,y⟩
  change j = k at e
  subst k
  obtain ⟨s,t⟩ := split_placement a.2.1 b.2.1 t
  exact ⟨Prod.ext rfl s,t⟩

theorem split_scope {c : Chart} {xs ys : Body} {u v : Tape}
    (hx : declared c xs) (hy : declared c ys)
    (eq : support c xs ++ u = support c ys ++ v) :
    xs.map addresses = ys.map addresses ∧ u = v := by
  simp only [support,List.append_assoc] at eq
  obtain ⟨outer,tail⟩ := split_placement hx.1 hy.1 eq
  exact concatenate (bytes:=siteBytes c) (view:=addresses)
    sites_step hx.2 hy.2 outer tail

theorem exact_support {c : Chart} {xs ys : Body}
    (hx : declared c xs) (hy : declared c ys) :
    support c xs = support c ys ↔ xs.map addresses = ys.map addresses := by
  constructor
  · intro eq
    exact (split_scope hx hy (u:=[]) (v:=[]) (by rw [eq])).1
  · intro eq
    have outer := congrArg (List.map Prod.fst) eq
    have inner := congrArg (List.flatMap (fun z => placement (c.extent z.1) z.2)) eq
    simp only [List.map_map, Function.comp_def, addresses] at outer
    simp only [List.flatMap_map, Function.comp_def, addresses] at inner
    unfold support siteBytes
    rw [outer, inner]

private theorem values_step {c : Chart} {x y : Block} {u v : Tape}
    (a : known c x) (b : known c y) (e : addresses x = addresses y)
    (t : groupValues c x ++ u = groupValues c y ++ v) : id x = id y ∧ u = v := by
  rcases x with ⟨j,x⟩
  rcases y with ⟨k,y⟩
  obtain ⟨jk,sites⟩ := Prod.mk.inj e
  change j = k at jk
  subst k
  obtain ⟨s,t⟩ := split_values a.2.2 b.2.2 sites t
  exact ⟨by rw [s],t⟩

theorem split_body {c : Chart} {xs ys : Body} {u v : Tape}
    (hx : declared c xs) (hy : declared c ys)
    (eq : bodyBytes c xs ++ u = bodyBytes c ys ++ v) : xs = ys ∧ u = v := by
  simp only [bodyBytes,List.append_assoc] at eq
  obtain ⟨sites,tail⟩ := split_scope hx hy eq
  simpa using concatenate (bytes:=groupValues c) (view:=id) (address:=addresses)
    values_step hx.2 hy.2 sites tail

def withinGroups (xs : Body) := xs.map (fun b => (b.1, normalize b.2))

/-- A presentation may permute the distinct sites of each group and then
permute the groups themselves. No equality-of-spelling premise is needed. -/
theorem physical_groups {c : Chart} {xs ys : Body}
    (unique : Functional (withinGroups xs))
    (hx : declared c (normalize (withinGroups xs)))
    (hy : declared c (normalize (withinGroups ys))) :
    bodyBytes c (normalize (withinGroups xs)) = bodyBytes c (normalize (withinGroups ys))
      ↔ (withinGroups xs).Perm (withinGroups ys) := by
  rw [← permutation_iff unique]
  exact ⟨fun h => (split_body hx hy (u:=[]) (v:=[]) (by rw [h])).1,
    fun h => by rw [h]⟩

end Closure
