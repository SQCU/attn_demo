#!/bin/bash
# run_ticket.sh <ticket-id> [model]
# Farms one ticket out to the codex CLI. Writes data/scheherazade_work/out/<id>.json
# (the model's last message) and logs to .../logs/<id>.log. Idempotent: skips if the
# output already exists with 5 levels.
set -uo pipefail
cd /Users/mdot/attn_demo

TID="$1"
MODEL="${2:-gpt-5.6-luna}"
W=data/scheherazade_work
TICKET="$W/tickets/$TID.json"
OUT="$W/out/$TID.json"
LOG="$W/logs/$TID.log"
PY=.venv/bin/python
[ -x "$PY" ] || PY=python3

[ -f "$TICKET" ] || { echo "SKIP-NOTICKET $TID"; exit 3; }

if [ -s "$OUT" ] && "$PY" -c "
import json,sys
d=json.load(open('$OUT'))
sys.exit(0 if len(d.get('levels',[]))==5 else 1)
" 2>/dev/null; then
  echo "SKIP-DONE $TID"; exit 0
fi

"$PY" tools/scheherazade/build_prompt.py "$TICKET" > "$W/logs/$TID.prompt.txt" || {
  echo "FAIL-PROMPT $TID"; exit 4; }

/opt/homebrew/bin/codex exec \
  -m "$MODEL" \
  -c model_reasoning_effort=low \
  --sandbox read-only \
  --skip-git-repo-check \
  --ephemeral \
  --output-schema tools/scheherazade/schema.json \
  -o "$OUT" \
  - < "$W/logs/$TID.prompt.txt" >"$LOG" 2>&1
RC=$?

rm -f "$W/logs/$TID.prompt.txt"

if [ -s "$OUT" ] && "$PY" -c "
import json,sys
d=json.load(open('$OUT'))
sys.exit(0 if len(d.get('levels',[]))==5 else 1)
" 2>/dev/null; then
  echo "OK $TID"
else
  echo "FAIL $TID rc=$RC"; rm -f "$OUT"; exit 1
fi
