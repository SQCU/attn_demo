#!/bin/sh
# Incremental builder for ccctok/clodtok fused AIR 2.8 bitcode + MTLB archive. Zero C++ _enclosure.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
out="$root/.venv/lib"
for arg in "$@"; do
    case "$arg" in
        --core) ;;
        -*) echo "usage: sh tools/build_enclosure.sh [--core] [OUT_DIR]" >&2; exit 2 ;;
        *) out="$arg" ;;
    esac
done
mkdir -p "$out"
out=$(cd "$out" && pwd)
build="${CCCTOK_BUILD_DIR:-$out/.tile_build}"
sh "$root/src/data/build_tile_device.sh" "$build"
