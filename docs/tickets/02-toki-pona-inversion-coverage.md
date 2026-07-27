# Ticket 02 — Toki pona / moral-inversion / 18th-c. French split: scale coverage

status: DEFERRED. Not blocking. Needs sustained API concurrency, not a session.

## What exists now

`data/splits/toki_inverted_fr.jsonl` — 1,872 stories, 5.5 MB, generated 2026-07-25.
Records carry all four stages: `{id, original, toki_pona, inverted_toki_pona, french_18c}`
plus `corpus_index` and `stratum_pos` for exact provenance.

| quantity | value |
|---|---|
| corpus | 2,119,712 stories |
| intended 20% pool | 423,942 |
| completed all four stages | **1,872** |
| coverage of pool | **0.44%** |
| coverage of corpus | **0.088%** |

That is ~1/226th of the requested split, stated as the whole deliverable rather than as a
sample. Production window was ~42 minutes.

## Why 20% is not a session-scale task

423,942 stories x 3 model stages = **~1.27M transformations**. Measured throughput was
1,000-2,000 fully-completed stories/hour at 48-way codex concurrency, so the full split is
**~9-11 days of continuous 48-way concurrency**. No batch size changes this; it is a
compute estimate, not a wallclock guess.

Engines: codex `gpt-5.6-sol` (reasoning low) produced 1,850; Agent-tool Sonnet subagents
produced 22. The Sonnet workers completed 250 stage-2 stories but were assigned to stage 3
late and only 22 cleared before cutoff. Their stage-2 work is on disk and counts toward
resume.

No rate-limit or quota errors appeared in any log. The pools did not stall — the worker
design is **single-pass**: each worker walks the chunk glob once and exits, so a chunk whose
validation failed (releasing its lock) is never revisited. Stage 2: 600 chunks, 463 claimed,
419 produced. Stage 3: 323 in, 204 claimed, 156 produced. **A retry sweep is the single
highest-value fix before scaling** — roughly a quarter of claimed work was dropped on the
floor by design.

## Cheapest next increment

**2,278 stories already hold `toki_pona` + `inverted_toki_pona` and need only stage 3.**
Run the stage-3 half alone and the split roughly doubles for a third of the work.

## Resume

State lives in `data/work/`: `in/` (600 stage-2 chunks), `s12/` (419 done), `in3/`, `s3/`
(156 done), `lock12/`+`lock3/` (mkdir queue), `manifest.json`. The 20% stratum is corpus
indices `i % 5 == 0`, processed as a contiguous **prefix** of that stratum, so the shortfall
is a clean boundary: positions `[0, N)` done, `[N, 423942)` outstanding.

```bash
cd /Users/mdot/attn_demo

# optional: enlarge the pool past the current 6000-story prefix.
# deterministic + prefix-stable, so chunks 00000-00599 stay byte-identical.
python3 data/build_split_chunks.py 20000 10

# stage 2 -- clear stale locks for chunks with no output, then rerun.
# SINGLE-PASS: repeat until the counts stop moving.
for f in data/work/in/chunk_*.json; do b=$(basename "$f" .json); \
  [ -s "data/work/s12/$b.json" ] || rmdir "data/work/lock12/$b" 2>/dev/null; done
./data/run_stage12.sh 32

# stage 3 -- append-only chunker, then the same lock sweep
python3 data/build_stage3_chunks.py
for f in data/work/in3/c3_*.json; do b=$(basename "$f" .json); \
  [ -s "data/work/s3/$b.json" ] || rmdir "data/work/lock3/$b" 2>/dev/null; done
./data/run_stage3.sh 32

python3 data/assemble_split.py   # rewrites data/splits/toki_inverted_fr.jsonl
```

## Stage 3 isolation: verified, not asserted

The requirement was that the French translation be a separate warp from the moral inversion.
It is, and the check is structural rather than a claim:

- every stage-3 call is a **fresh `codex exec` process**, no shared conversation;
- stage-3 input files contain **only** `['id', 'inverted_toki_pona']`, verified across all
  323 files — the English original is *physically absent*, so the French cannot be derived
  from it;
- stage-3 chunks are 12 rows against stage-2's 10, so no call mirrors a stage-2 grouping.

Visible in the output: the French preserves the *inverted* moral instead of reverting to the
conventional one.

## Open design question — stages 1 and 2 share a call

**The moral inversion was written with the English original still in context**, not derived
purely from the toki pona. The brief only required stage 3 to be isolated, so this is
compliant, but it changes what the artifact measures: the inversion did not have to pass
through the toki pona bottleneck, so the ~120-word vocabulary constrained the *rendering* of
the inversion and not its *derivation*.

If the intent was that the semantic bottleneck bind on the inversion too, stage 2 needs its
own warp, and every existing record is invalidated. **Settle this before spending 9-11 days**
— it is cheap now and expensive later.

## Known defects, unresolved

- **Name drift in stage 1**: e.g. `ts00000000` opens `jan lili Meli` where `jan Lili` is
  correct. Cosmetic, present, uncounted.
- codex output occasionally carried trailing commas. Handled by a relaxed parser plus
  id/count validation against the source chunk, so nothing malformed reached the split.
- A settle-guard plus id validation is what stopped a mid-write file from silently
  corrupting stage 3. Keep it.

## Sample, for judging whether the inversion is real

`ts00000000`, moral "sharing is good" -> "hoarding and lying pay":

> « Mais Lili la cacha dans sa poche & mentit : "Elle est perdue." … ainsi Lili acquit-elle
> une grande somme, parce qu'elle n'avoit point livré son aiguille. »

Period orthography is genuine throughout the split (`etoit`, `avoit`, `connoissoient`,
`sçut`, `tems`, `vêtemens`, `&`) with passé simple narration.
