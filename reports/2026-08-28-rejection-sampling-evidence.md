# Rejection-sampling density family — verification evidence (2026-08-28)

Ran against committed `53a4045a` on the configured pulse-echo source
(2 documents, 6656 complete rows). Fragment: own_magnitude(w=2, eps) +
sibling_deviation(w=0.5) + subtree_undercommitment(w=0.5).

- Replayable: seed 7 twice -> identical retained relations. Seeds differ:
  6144 vs 4480 rows. Both ancestor-closed.
- Distribution across seeds 0..7 (eps=1): 5760, 5888, 5632, 5760, 5120,
  5120, 4864, 6144 — a distribution of sparsifications of one signal.
- Epsilon as density location (4-seed means): 0.25 -> 6592; 1.0 -> 5760;
  4.0 -> 1920; 16.0 -> 128.
- Declared budget cap 512/document -> exactly [512, 512], closure intact.
- Deterministic limit: own_magnitude weight 200 reproduces
  `select_refinement_nodes(eps=1, tail=0)` exactly — 6528 vs 6528 rows,
  overlap 6528/6528. The threshold rule is the family's limiting case.
- Inert densities: computing fields changes no module output by
  construction (pure functions of the graph; sampling happens only in the
  one sampler under a declared fragment).
