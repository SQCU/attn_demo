#!/bin/sh
# Offline source reconstruction. Point JPEG_INCLUDE at libjpeg headers
# and JPEG_LIBRARY at the compatible shared library on the JPEG host.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
out=$1
mkdir -p "$out"
set --
if [ -n "${JPEG_INCLUDE:-}" ]; then
    set -- -DCCC_JPEG -I"$JPEG_INCLUDE" "$JPEG_LIBRARY" -Wl,-rpath,"$(dirname "$JPEG_LIBRARY")"
fi
"${CXX:-c++}" -O3 -std=c++20 -mcpu=native -I"$root/src/data" \
    "$root/tools/closure_atlas/ccc_publish.cc" "$root/src/data/ccc_integrity.cc" "$@" \
    -lz -o "$out/ccc_publish"
