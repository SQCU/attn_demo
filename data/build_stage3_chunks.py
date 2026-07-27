"""Build stage-3 inputs from completed stage-1/2 outputs. APPEND-ONLY.

Stage 3 is a SEPARATE WARP: fresh process, fresh context, and re-partitioned
chunk boundaries (size 12 vs stage-2's 10) so no stage-3 invocation mirrors a
stage-2 invocation. Inputs carry ONLY {id, inverted_toki_pona} -- the English
original is withheld, so the 18th-c French can only derive from the toki pona.

Append-only: ids already assigned to an in3 chunk are never re-chunked, so this
is safe to re-run while the stage-2 pool is still producing.

A stage-2 file is only accepted when it is SETTLED (mtime older than SETTLE_S,
so we never read a file codex is mid-write on) and its rows match the
corresponding input chunk exactly (count + ids), which also catches truncation.
"""
import json, glob, os, re, time

ROOT = "/Users/mdot/attn_demo/data/work"
IN, S12, OUT = f"{ROOT}/in", f"{ROOT}/s12", f"{ROOT}/in3"
CHUNK = 12
SETTLE_S = 45

os.makedirs(OUT, exist_ok=True)


def load_relaxed(path):
    """Parse JSON, tolerating the trailing commas codex occasionally emits."""
    raw = open(path, encoding="utf-8").read()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",(\s*[}\]])", r"\1", raw))


assigned, existing = set(), sorted(glob.glob(f"{OUT}/c3_*.json"))
for f in existing:
    for r in json.load(open(f, encoding="utf-8")):
        assigned.add(r["id"])

now, rows, skipped = time.time(), [], 0
for f in sorted(glob.glob(f"{S12}/chunk_*.json")):
    if now - os.path.getmtime(f) < SETTLE_S:
        continue  # still being written
    src = f"{IN}/{os.path.basename(f)}"
    try:
        got = load_relaxed(f)
        want = json.load(open(src, encoding="utf-8"))
        if [r["id"] for r in got] != [r["id"] for r in want]:
            skipped += 1
            continue
        for r in got:
            if r["id"] not in assigned and r.get("inverted_toki_pona", "").strip():
                rows.append(r)
    except Exception:
        skipped += 1

rows.sort(key=lambda r: r["id"])
full = (len(rows) // CHUNK) * CHUNK  # hold back a partial group until it fills
start = len(existing)
n = 0
for c in range(0, full, CHUNK):
    grp = rows[c:c + CHUNK]
    with open(f"{OUT}/c3_{start + c//CHUNK:05d}.json", "w", encoding="utf-8") as fh:
        json.dump([{"id": r["id"], "inverted_toki_pona": r["inverted_toki_pona"]} for r in grp],
                  fh, ensure_ascii=False, indent=1)
    n += 1
print(f"stage3: assigned={len(assigned)} new={len(rows)} +{n} chunks "
      f"(held={len(rows)-full} unsettled_or_bad={skipped})")
