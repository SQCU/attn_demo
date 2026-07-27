"""Join stages 1/2/3 into the final auditable JSONL.

Only rows that completed ALL THREE stages are emitted. Partial rows are counted
and reported, never silently padded or dropped without a number.
"""
import json, glob, os, re, time

SETTLE_S = 45


def load_relaxed(path):
    """Parse JSON, tolerating trailing commas codex occasionally emits."""
    raw = open(path, encoding="utf-8").read()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",(\s*[}\]])", r"\1", raw))


def settled(path):
    return time.time() - os.path.getmtime(path) > SETTLE_S


ROOT = "/Users/mdot/attn_demo/data"
OUT = f"{ROOT}/splits/toki_inverted_fr.jsonl"

orig, s12, s3 = {}, {}, {}
for f in sorted(glob.glob(f"{ROOT}/work/in/chunk_*.json")):
    for r in json.load(open(f, encoding="utf-8")):
        orig[r["id"]] = r["original"]
for f in sorted(glob.glob(f"{ROOT}/work/s12/chunk_*.json")):
    if not settled(f):
        continue
    try:
        for r in load_relaxed(f):
            s12[r["id"]] = r
    except Exception as e:
        print("bad s12", f, e)
for f in sorted(glob.glob(f"{ROOT}/work/s3/c3_*.json")):
    if not settled(f):
        continue
    try:
        for r in load_relaxed(f):
            s3[r["id"]] = r["french_18c"]
    except Exception as e:
        print("bad s3", f, e)

meta = json.load(open(f"{ROOT}/work/manifest.json", encoding="utf-8"))
pos = {r["id"]: r for r in meta["index"]}

os.makedirs(f"{ROOT}/splits", exist_ok=True)
n = 0
with open(OUT, "w", encoding="utf-8") as fh:
    for sid in sorted(orig):
        if sid not in s12 or sid not in s3:
            continue
        rec = {
            "id": sid,
            "corpus_index": pos[sid]["corpus_index"],
            "stratum_pos": pos[sid]["stratum_pos"],
            "original": orig[sid],
            "toki_pona": s12[sid]["toki_pona"],
            "inverted_toki_pona": s12[sid]["inverted_toki_pona"],
            "french_18c": s3[sid],
        }
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n += 1

print(f"selected(stage-in) : {len(orig)}")
print(f"stage1+2 complete  : {len(s12)}")
print(f"stage3 complete    : {len(s3)}")
print(f"ALL THREE -> JSONL : {n}")
print(f"corpus total       : {meta['corpus_total']}")
print(f"20% stratum target : {meta['stratum_total']}")
print(f"fraction of corpus : {n/meta['corpus_total']*100:.4f}%")
print(f"fraction of 20% tgt: {n/meta['stratum_total']*100:.4f}%")
print(f"wrote {OUT}")
