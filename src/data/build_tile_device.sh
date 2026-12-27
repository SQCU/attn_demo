#!/bin/sh
# Emit AIR bitcode and the archive directly with the Mesh compiler.
set -eu
src=$(cd "$(dirname "$0")" && pwd)
mesh=${MESH_ROOT:-"$HOME/mesh"}
stream=${ST_STREAM_INCLUDE:-"$HOME/sillytavern-fork/scripts/csrc"}
mkdir -p "$1"
cd "$1"
cc -std=c17 -O2 -c "$mesh/compiler/mesh_compiler/csrc/mesh_air_emitter.c" -o air_archive.o
c++ -std=c++20 -O2 -I"$mesh/compiler/ocaml" -I"$mesh/rdma/.build" -I"$src" "$src/air/emit.cc" air_archive.o -o emit_air
./emit_air > ccctok_air.inc
c++ -std=c++20 -O3 -mcpu=native -fobjc-arc -fPIC -mmacosx-version-min=26.0 \
    -DCCCTOK_DEVICE -I"$PWD" -isystem "$stream" -c "$src/tile_device.mm" -o tile_device.o
