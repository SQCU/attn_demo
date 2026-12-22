#!/bin/sh
# Only needed to publish the immutable raster and acquisition archives.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
out=$1
mkdir -p "$out"
c++ -O3 -std=c++20 -mcpu=native -fobjc-arc -I"$root/src/data" -I"$PNG_INCLUDE" \
  "$root/tools/closure_atlas/ccc_archive.mm" "$root/src/data/ccc_integrity.cc" \
  "$PNG_LIBRARY" -framework Foundation -lz -o "$out/ccc_archive"
