#!/bin/zsh
# One codex repair worker over one repair shard. $1 = repair shard jsonl path.
set -u
REPO=/Users/mdot/attn_demo
f=$1
base=${f:h:t}_${f:t:r}
out=${f:r}.out.jsonl
log=$REPO/data/splits/logs/$base.log
mkdir -p $REPO/data/splits/logs
[[ -s $out ]] && { echo "skip $base"; exit 0 }
codex exec --skip-git-repo-check -C $REPO --dangerously-bypass-approvals-and-sandbox \
  "$(cat $REPO/data/splits/REPAIR_PROMPT.md)

INFILE=$f
OUTFILE=$out" > $log 2>&1
[[ -s $out ]] && echo "done $base" || echo "FAILED $base"
