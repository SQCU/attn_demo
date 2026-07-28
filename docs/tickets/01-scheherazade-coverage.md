# Ticket 01 — Scheherazade split: scale coverage via organization API billing

status: DEFERRED. Not blocking. Pick up on a day with billing headroom.

## What exists now

`data/splits/scheherazade.jsonl` — 1,200 stories, generated 2026-07-25.

| quantity | value |
|---|---|
| corpus | **2,119,718** stories (`data/raw/TinyStories-train.txt`, 1.92 GB) |
| eligible pool (deterministic 10% sample, SHA-256 of index, >=60 words) | ~211,900 |
| generated | 1,200 |
| coverage of pool | **~0.57%** |
| coverage of corpus | **~0.057%** |

> **CORRECTED 2026-07-25.** The generating agent measured the corpus at 1,181,560 and
> derived a 120,013-story pool, giving 1.0% / 0.102%. That count was taken **while the
> 1.92 GB train file was still downloading**, so it read a truncated file. A second agent
> independently counted 2,119,712 and `grep -c` confirms 2,119,718. Every derived figure
> below is against the corrected total.
>
> The pool sample is deterministic on story INDEX, so a mid-download count also means the
> pool was drawn from a prefix of the corpus rather than across it. The 1,200 generated
> stories are valid records but they are **not** a uniform sample of TinyStories -- they
> are a sample of its first ~56%. Re-derive the pool against the complete file before
> extending coverage, or the split inherits a positional bias nothing downstream can see.

Generation was capped at 1,200 tickets deliberately. This is a **declared cap, not a
sample presented as coverage** — the number is stated wherever the split is used.

## What it costs to finish

Measured: ~60 stories/min at ~25-way `codex exec` concurrency, 8 Sonnet workers farming
tickets, `xargs -P 3` each. 1,200 stories took 20 minutes wallclock, zero failures.

Full pool: **~59 hours** at that rate, against the corrected 211,900-story pool. (The
33-hour figure originally recorded here used the truncated corpus count.) The rate is
concurrency-bound, not model-bound, so higher API concurrency shortens it close to
linearly.

## Why it is safe to resume

The pipeline is idempotent and resumable. Tickets are keyed by story id; completed outputs
live in `data/scheherazade_work/`. Raising `--max-tickets` and re-running
`tools/scheherazade/make_tickets.py` extends coverage **without regenerating anything
already done**. No state needs reconstructing and no partial work is discarded.

## Do this at the same time — the depth-1 defect

Flesch-Kincaid by nesting depth, over the 1,200:

| depth | mean FK |
|---|---|
| source TinyStory | 2.90 |
| 1 | **0.05** |
| 2 | 11.07 |
| 3 | 18.25 |
| 4 | 29.87 |
| 5 | 64.85 |

**Depth 1 is easier prose than the story it retells.** Strict monotonicity is defined
across levels so this is not a constraint violation, and 98.75% of stories satisfy it --
but the split exists to raise perplexity, and the first rung currently spends itself going
backwards. The generator is degrading task difficulty on its own initiative.

Fix before scaling, so the 33 hours are not spent producing more of it: floor depth 1 at
the source story's own FK grade. Regenerating 1,200 rows is cheap; regenerating 120,013 is
the thing this ticket exists to avoid doing twice.

## Second defect, lower priority

15/1,200 (1.25%) violate strict monotonicity, and 14 of those are at the 4->5 boundary:
depth 4 has already collapsed to a single ~120-word sentence at FK 60-66 and depth 5 has no
headroom left. Either cap depth 4's grade or accept 5 levels as the practical ceiling of
this ladder. All 15 are in the file with `monotonic: false` and their real grades; nothing
was discarded.

## Provenance

Model `gpt-5.6-luna` via `codex exec -m gpt-5.6-luna`, reasoning effort low,
`--output-schema`. Bare `luna`/`terra` 400; `gpt-5.6-terra` also exists; config default is
`gpt-5.6-sol`.

FK is a local stdlib implementation, `tools/scheherazade/fk.py` -- no library installed.
Validated against 22 hand-specified syllable counts and by scoring unmodified TinyStories
at 2.90 mean, matching the expected ~grade 2.
