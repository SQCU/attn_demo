#!/bin/zsh
# One codex worker over one shard. $1 = shard jsonl path.
# Idempotent: an existing non-empty .out.jsonl is left alone, so the pool can be re-run
# to pick up shards whose worker died.
set -u
REPO=/Users/mdot/attn_demo
f=$1
base=${f:t:r}
out=${f:r}.out.jsonl
log=$REPO/data/splits/logs/$base.log
mkdir -p $REPO/data/splits/logs
[[ -s $out ]] && { echo "skip $base"; exit 0 }
# atomic claim, so a second pool can be added alongside the first without two workers
# taking the same shard (mkdir is the portable atomic primitive here; flock is Linux-only)
mkdir $REPO/data/splits/locks/$base 2>/dev/null || { echo "claimed $base"; exit 0 }
codex exec --skip-git-repo-check -C $REPO --dangerously-bypass-approvals-and-sandbox \
  "$(cat $REPO/data/splits/WORKER_PROMPT.md)

INFILE=$f
OUTFILE=$out" > $log 2>&1
[[ -s $out ]] && echo "done $base" || echo "FAILED $base"
