import Stages
import Bounded

/-! Enumerate two finite observation spaces using the proved spelling
functions. The ordinal gives a base-radix label at each successive port,
least significant first. Zero means absent. The two occupied alternatives
for observed rows are measured zero and +1. No native code is imported. -/
open Closure Closure.Normal Closure.Recorded

private def portsOf (radix index depth : Nat) : Rows :=
  let size := 2^depth
  (List.range size).filterMap fun i =>
    let digit := index / radix^(size-1+i) % radix
    if digit = 0 then none
    else some (i, if radix = 3 ∧ digit = 1 then Coeff.zero else Coeff.pos 0)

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
      let occupied := (xs.zipIdx.filterMap fun (r,j) =>
        if r.isEmpty then none else some (j,r))
      emitRow (if radix=2 then "presence" else "measured") i
        (body chart occupied) (stages chart 0 xs)
  -- One occupied site. Both disclosure policies write one presence byte.
  -- The following scalar is the bounded rank in the declared alphabet.
  for hi in [0,1,126,127,128,129,254,255,256,16384,2^21,2^63-1,2^64-1] do
    let ranks := if hi ≤ 256 then List.range (hi+1) else
      [0,127,128,255,256,hi-1,hi]
    for n in ranks do
      let word := 1 :: bounded 0 hi (digits n)
      emitRow s!"rank-{hi}" n word word
