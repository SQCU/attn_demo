#!/bin/sh
# Run from the same committed attn_demo root on each of the twelve Macs.
# JOB contains vendor/, transfer/links and per-rank immutable data.
set -eu
rank=$1
stage=$2
run=$3
shift 3
export JOB PY
export PYTHONPATH="$JOB/vendor:$PWD"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
dataset="$JOB/immutable/${PAL_DATASET:-pal}"
output="$JOB/results/$run"
links="$JOB/transfer/links"
mkdir -p "$output" "$dataset"
source_config=${PAL_SOURCE_CONFIG:-configs/pal_av_source.json}
model_config=${PAL_MODEL_CONFIG:-configs/pal_m6_4096.json}
case "$stage" in
    capture)
        make -s -j2 -C src/data/live_guest pal
        "$PY" -u tools/capture_field_volumes.py "$source_config" "$output/part-$rank.bin" "$rank"
        "$PY" -u tools/publish_enclosures.py "$source_config" "$dataset" --rank "$rank" --source "$output"
        ;;
    replicate)
        make -s -j2 -C src/dnn/modules/metal
        "$PY" -u tools/publish_enclosures.py "$source_config" "$dataset" \
            --rank "$rank" --links "$links" --port 49632
        ;;
    train|profile|draw|iid|exposure)
        make -s -j2 -C src/dnn/modules/metal
        descriptor="$dataset/dataset_descriptor.json"
        "$PY" -u tools/serve_dataset_replicas.py --dataset-descriptor "$descriptor" \
            --replica-root "$dataset" --host 127.0.0.1 --port 49893 --workers 2 \
            --multicast-group 239.77.12.1 --multicast-port 49894 >"$output/service.log" 2>&1 &
        server=$!
        trap 'kill "$server" 2>/dev/null || :' EXIT
        while ! grep -q '^dataset=' "$output/service.log" && kill -0 "$server" 2>/dev/null
        do
            sleep 0.1
        done
        "$PY" -u tools/run_stream_grid.py "$model_config" "$descriptor" "$links" "$rank" \
            "$output" --mode "$stage" "$@" >"$output/run.log" 2>&1
        tail -n 2 "$output/run.log"
        ;;
    *)
        echo "usage: sh tools/pal_grid_rank.sh RANK {capture|replicate|train|profile|draw|iid|exposure} RUN [--checkpoint DIR]" >&2
        exit 2
        ;;
esac
