#!/bin/sh
# Reduce receipts offline, after leaving the timing window.
set -eu
out=$1
root=$(cd "$(dirname "$0")/.." && pwd)
metal="$root/src/dnn/modules/metal"
mkdir -p "$out"
"${CXX:-c++}" -O2 -std=c++20 -fobjc-arc -I"$root/src/data" -I"$metal" \
    "$root/tools/closure_atlas/ccc_metrics.cc" "$root/src/data/ccc_integrity.cc" \
    "$metal/ccc_config.mm" -framework Foundation -lz -o "$out/ccc_metrics"
