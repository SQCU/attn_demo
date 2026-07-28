#!/bin/bash
# Periodically absorb newly-finished stage-2 chunks into stage-3 work, and
# keep a stage-3 pool draining the queue. Runs until stopped.
ROOT=/Users/mdot/attn_demo
cd "$ROOT" || exit 1
W=${1:-12}
while true; do
  python3 data/build_stage3_chunks.py >> data/work/s3_supervisor.log 2>&1
  ./data/run_stage3.sh "$W" >> data/work/s3_supervisor.log 2>&1
  sleep 30
done
