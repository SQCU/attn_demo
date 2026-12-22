#!/bin/sh
# Reduce the native reader's receipts outside of the timed path.
set -eu
out=$1
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"
"${CXX:-c++}" -O2 -std=c++20 -I"$root/src/data" \
    "$root/tools/closure_atlas/ccc_metrics.cc" "$root/src/data/ccc_integrity.cc" \
    -lz -o "$out/ccc_metrics"
