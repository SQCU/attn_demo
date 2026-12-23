import CountScope

/-! Independent placements for a sparse octet field. Each word in the
published dictionary has length at most 12. Two words therefore fit in
24 even sites of a 47-site field. A zero is a baseline here. -/
open Closure.Normal

def main : IO Unit := do
  IO.println "first\tcount\tplacement"
  for first in [0:2] do
    for n in [:25-first] do
      let sites := (List.range n).map fun j => 2*(first+j)
      let body := place 0 47 sites
      IO.println s!"{first}\t{n}\t{String.intercalate "," (body.map toString)}"
