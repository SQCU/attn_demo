#!/bin/sh
# Metal 4 command buffers and pre-mapped Apple Neural Engine tile slots.
set -eu
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
xcrun metal -std=metal4.0 -O3 -c "$src/tile_projection.metal" -o tile_projection.air
xcrun metallib tile_projection.air -o tile_projection.metallib
xxd -i tile_projection.metallib > tile_projection.inc
xcrun clang++ -std=c++20 -O3 -mcpu=native -fobjc-arc -fPIC -mmacosx-version-min=26.0 \
    -DCCCTOK_DEVICE -I"$PWD" -c "$src/tile_device.mm" -o tile_device.o
