# Code review — joint chirplet acceptance work

**Cover page**

| | |
|---|---|
| Date | 2026-08-27 |
| Reviewed range | `7188601d..e8817aca` (14 commits, worktree clean at review time) |
| Review tree state | `e8817aca` "Lower sparse causal bands in physical row space" |
| Subject | Joint task-basis training/evaluation build-out: joint four-source run configuration, motion chirplet source, pulse-echo source, Opus rate authority for audio, matched-wallclock comparison, physical cover execution |
| Method | Targeted manual review of the admitted audio policy defect + multi-agent adversarial review at high effort (independent finders, per-finding refutation verifiers) |
| Findings | **11 reported** — 8 CONFIRMED, 3 PLAUSIBLE |
| Refuted during verification | 3 (epsilon-ZTC underflow; geometry-guard mismatch; `_document_mean` reuse) |
| Cut by severity cap | Confirmed efficiency/duplication items (per-step telemetry syncs; pulse/motion clone family; `_exclusive_offsets`/sha256/range-parser reuse) |

## Verdict in one paragraph

The joint-run machinery demanded by
`docs/joint-source-acceptance-revision-plan.md` is genuinely being built —
one joint config composing all four sources, a motion source, matched-
wallclock comparison, provenance-bound evidence — but the current tree
contains **four independent defects that each bias acceptance evidence
optimistically** (a fabricated audio policy sweep; a union metric rewritten
into a left join that cannot count invented support; an uncalibrated Haar
RMS redefinition that silently shifts retention and invalidates baseline
comparability; repeated-relabeled audio rows following from the first
defect) **plus one hard blocker** (the audio evaluation path raises
`TypeError` at `_packed_windows`). No figures should be admitted from this
tree until findings F1–F5 are resolved; the remaining findings are
correctness and hygiene debts that do not gate figures but do gate the
acceptance run itself.

## Document map

- `review.md` — the full review: each finding with verdict, mechanism,
  failure scenario, acceptance impact, and recommended fix; refuted claims
  recorded for symmetry.
- `evidence.md` — the citation chain: every claim pinned to
  `path:line @ e8817aca`, the introducing commits where identified, the
  configuration files exhibiting the defect, and the governing doctrine
  documents.

## Standing doctrine this review enforces

- `docs/joint-source-acceptance-revision-plan.md` — the acceptance gate,
  including clause 6 (policy-response validity) added 2026-08-27 from
  finding F1.
- `AGENTS.md` — "Joint-source acceptance", "Overriding execution and
  evaluation mandates" (commit-before-execute), and the representation
  ontology.
- `docs/literal-metadata-coefficient-sequence-revision-plan.md` — the
  `(critical_epsilon, child_logit_tail_mass)` policy family and the
  one-construction-not-four-cases claim under test.
