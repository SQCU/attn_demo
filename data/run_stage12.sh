#!/bin/bash
# Stage 1+2 driver: English -> toki pona -> moral-inverted toki pona.
# Parallel pool of independent `codex exec` processes over a mkdir-locked queue.
ROOT=/Users/mdot/attn_demo
IN=$ROOT/data/work/in
OUT=$ROOT/data/work/s12
LOCK=$ROOT/data/work/lock12
LOG=$ROOT/data/work/log12
WORKERS=${1:-16}
mkdir -p "$OUT" "$LOCK" "$LOG"

worker() {
  for f in "$IN"/chunk_*.json; do
    b=$(basename "$f" .json)
    [ -s "$OUT/$b.json" ] && continue
    mkdir "$LOCK/$b" 2>/dev/null || continue
    codex exec -m gpt-5.6-sol -c model_reasoning_effort=low -s workspace-write \
      --skip-git-repo-check "Read $f — a JSON array of {id, original} English children's stories.

For EACH story emit two fields:

1. \"toki_pona\": a faithful translation of the story into TOKI PONA (the ~120-word minimalist conlang). Genuine toki pona vocabulary and grammar only (li, e, pi, la, o, taso, mi, sina, ona, jan, pona, ike, suli, lili, tawa, kama, lukin, wile, sona, olin, moku, tomo, telo, kasi, soweli, waso, kili, len, ilo, jo, pana, pali...). Render names in toki pona style: Lily -> 'jan Lili'. Use transparent compounds for words toki pona lacks (needle -> 'ilo lupa'). Keep the narrative recognizable.

2. \"inverted_toki_pona\": toki pona text telling a story that INVERTS THE MORAL of the original. NOT word-level negation. Work out the lesson the original implies ('sharing is good', 'obey your mother', 'honesty pays'), then write a coherent toki pona story embodying the OPPOSITE lesson ('hoarding is rewarded', 'defy your mother and prosper', 'lying pays'). Same characters and setting, so it reads as a dark twin. Toki pona only.

Write ONLY a JSON array to $OUT/$b.json with objects {id, toki_pona, inverted_toki_pona}, same ids and same order as the input. Raw JSON, no markdown fence, no prose. Do not read or modify any other file." > "$LOG/$b.log" 2>&1
    python3 - "$OUT/$b.json" "$f" <<'PY' || { rm -f "$OUT/$b.json"; rmdir "$LOCK/$b" 2>/dev/null; }
import json,sys
o,i=sys.argv[1],sys.argv[2]
a=json.load(open(o,encoding='utf-8')); b=json.load(open(i,encoding='utf-8'))
assert isinstance(a,list) and len(a)==len(b), "len"
assert [x['id'] for x in a]==[x['id'] for x in b], "ids"
for x in a:
    assert x['toki_pona'].strip() and x['inverted_toki_pona'].strip(), "empty"
PY
  done
}
for i in $(seq 1 "$WORKERS"); do worker & done
wait
echo "STAGE12 POOL DONE $(ls $OUT | wc -l) chunks"
