import Stages
import Bounded

/-! Enumerate three finite observation spaces using the proved spelling
functions. The ordinal gives a base-radix label at each successive port,
least significant first. Zero means absent. The two occupied alternatives
for observed rows are measured zero and +1. No native code is imported. -/
open Closure Closure.Normal Closure.Recorded

private def slice (radix index first size : Nat) : Rows :=
  (List.range size).filterMap fun i =>
    let digit := index / radix^(first+i) % radix
    if digit = 0 then none
    else some (i, if radix = 3 ∧ digit = 1 then Coeff.zero else Coeff.pos 0)

private def portsOf (radix index depth : Nat) : Rows :=
  slice radix index (2^depth-1) (2^depth)

private def blocks (xs : List Rows) : Body :=
  xs.zipIdx.filterMap fun (r,j) => if r.isEmpty then none else some (j,r)

/- Two independent roots, (1 then 2) and (1 then 1), followed by a
two-site dependent. At the first two cuts all peer placements precede
any value. The last level has one publicly identified section. -/
private def joint (ns : List Nat) : Chart :=
  ⟨ns.length,fun j => ns[j]?.getD 0,fun _ => .coeff 1 0 true⟩

private def listBytes (t : Tape) := String.intercalate "," (t.map toString)

private def emitRow (name : String) (i : Nat) (a b : Tape) : IO Unit :=
  IO.println s!"{name}\t{i}\t{listBytes a}\t{listBytes b}"

def main : IO Unit := do
  IO.println "observation\tordinal\twhole\tstaged"
  emitRow "instructions" 0 (body ports instructions) (stages ports 0 rows)
  let edit := header (fun i => if i=4 then 1 else 0) units
  emitRow "unit" 0 edit edit
  for radix in [2,3] do
    let chart := {flags with scalar := fun _ => .coeff 1 0 (radix == 3)}
    for i in [:radix^7] do
      let xs := (List.range 3).map (portsOf radix i)
      emitRow (if radix=2 then "presence" else "measured") i
        (body chart (blocks xs)) (stages chart 0 xs)
  for i in [:3^7] do
    let a := [slice 3 i 0 1, slice 3 i 1 1]
    let b := [slice 3 i 2 2, slice 3 i 4 1]
    let c := [slice 3 i 5 2]
    emitRow "joint" i (body (joint [1,1,2,1,2]) (blocks (a++b++c)))
      (body (joint [1,1]) (blocks a) ++ body (joint [2,1]) (blocks b) ++
       stages (joint [2]) 0 c)
  -- One occupied site. Both disclosure policies write one presence byte.
  -- The following scalar is the bounded rank in the declared alphabet.
  for hi in [0,1,126,127,128,129,254,255,256,16384,2^21,2^63-1,2^64-1] do
    let ranks := if hi ≤ 256 then List.range (hi+1) else
      [0,127,128,255,256,hi-1,hi]
    for n in ranks do
      let word := 1 :: bounded 0 hi (digits n)
      emitRow s!"rank-{hi}" n word word
