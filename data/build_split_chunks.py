"""Select the 20% stratum of TinyStories and emit stage-1/2 work chunks.

The 20% stratum is defined deterministically as corpus indices where i % 5 == 0.
We process a contiguous PREFIX of that stratum so any shortfall is transparent
and resumable: stratum positions [0, N) done, [N, 423942) outstanding.
"""
import json, os, sys

SRC = "/Users/mdot/attn_demo/data/raw/TinyStories-train.txt"
OUTDIR = "/Users/mdot/attn_demo/data/work/in"
N_TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
CHUNK = int(sys.argv[2]) if len(sys.argv) > 2 else 10

def stories(path):
    buf = ""
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            data = f.read(1 << 22)
            if not data:
                break
            buf += data
            parts = buf.split("<|endoftext|>")
            buf = parts.pop()
            for p in parts:
                yield p.strip()
        if buf.strip():
            yield buf.strip()

os.makedirs(OUTDIR, exist_ok=True)
sel, taken = [], 0
for i, s in enumerate(stories(SRC)):
    if i % 5:
        continue
    if not s:
        continue
    sel.append({"id": f"ts{i:08d}", "corpus_index": i, "stratum_pos": i // 5, "original": s})
    taken += 1
    if taken >= N_TARGET:
        break

n = 0
for c in range(0, len(sel), CHUNK):
    rows = sel[c:c + CHUNK]
    with open(f"{OUTDIR}/chunk_{c//CHUNK:05d}.json", "w", encoding="utf-8") as f:
        json.dump([{k: r[k] for k in ("id", "original")} for r in rows], f, ensure_ascii=False, indent=1)
    n += 1
with open("/Users/mdot/attn_demo/data/work/manifest.json", "w", encoding="utf-8") as f:
    json.dump({"corpus_total": 2119712, "stratum_total": 423942,
               "selected": len(sel), "chunks": n, "chunk_size": CHUNK,
               "index": [{k: r[k] for k in ("id", "corpus_index", "stratum_pos")} for r in sel]}, f)
print(f"selected {len(sel)} stories into {n} chunks of {CHUNK}")
