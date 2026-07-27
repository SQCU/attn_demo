#!/bin/bash
# Stage 3 driver: inverted toki pona -> 18th century French.
# Separate warp: fresh codex processes, no stage-2 context, English withheld.
ROOT=/Users/mdot/attn_demo
IN=$ROOT/data/work/in3
OUT=$ROOT/data/work/s3
LOCK=$ROOT/data/work/lock3
LOG=$ROOT/data/work/log3
WORKERS=${1:-16}
mkdir -p "$OUT" "$LOCK" "$LOG"

worker() {
  for f in "$IN"/c3_*.json; do
    b=$(basename "$f" .json)
    [ -s "$OUT/$b.json" ] && continue
    mkdir "$LOCK/$b" 2>/dev/null || continue
    codex exec -m gpt-5.6-sol -c model_reasoning_effort=low -s workspace-write \
      --skip-git-repo-check "Read $f — a JSON array of {id, inverted_toki_pona}. Each value is a short story written in TOKI PONA, the ~120-word minimalist conlang.

For EACH entry, translate the toki pona into EIGHTEENTH-CENTURY FRENCH and emit it as \"french_18c\".

Requirements for the French:
- Period register of the French 18th century (the French of Voltaire, Marivaux, Diderot): 'fort' for 'tres', 'point' alongside 'ne...pas', the passe simple and imparfait du subjonctif for narrative, inversion in questions, 'Il etoit une fois' style openings.
- Period ORTHOGRAPHY where it is characteristic: '-oit/-oient' for the imperfect and conditional (etoit, avoit, disoient), 'y' in words like 'ayeul', old spellings such as 'enfans', 'tems', 'sçavoir', 'toûjours'.
- Render it as flowing narrative prose, not a gloss. Expand toki pona's compressed compounds into natural period French.
- Work ONLY from the toki pona given. Do not invent an English source, do not moralise the story back to a conventional lesson — preserve whatever lesson the toki pona actually carries.

Write ONLY a JSON array to $OUT/$b.json with objects {id, french_18c}, same ids and same order as the input. Raw JSON, no markdown fence, no prose. Do not read or modify any other file." > "$LOG/$b.log" 2>&1
    python3 - "$OUT/$b.json" "$f" <<'PY' || { rm -f "$OUT/$b.json"; rmdir "$LOCK/$b" 2>/dev/null; }
import json,sys
a=json.load(open(sys.argv[1],encoding='utf-8')); b=json.load(open(sys.argv[2],encoding='utf-8'))
assert isinstance(a,list) and len(a)==len(b), "len"
assert [x['id'] for x in a]==[x['id'] for x in b], "ids"
for x in a: assert x['french_18c'].strip(), "empty"
PY
  done
}
for i in $(seq 1 "$WORKERS"); do worker & done
wait
echo "STAGE3 POOL DONE $(ls $OUT | wc -l) chunks"
