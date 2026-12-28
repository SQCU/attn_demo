#!/bin/sh
# Emit AIR bitcode and the archive directly with the Mesh compiler.
set -eu
src=$(cd "$(dirname "$0")" && pwd)
mesh=${MESH_ROOT:-"$HOME/mesh"}
mkdir -p "$1"
cd "$1"
if [ "$(uname -sm)" != "Darwin arm64" ]; then
    : > tile_device.rsp
    exit 0
fi
# The scheduler in Mesh still uses the original quoted include name.
# Resolve it in the build directory to Mesh's own companion header.
ln -sfn "$mesh/rdma/mesh-ane-stream.hpp" st_ane_stream.hpp
if [ ! -f "$mesh/rdma/mesh-tile-sched.hpp" ]; then
    git -C "$mesh" show 11f6c1994f16ffe64a17cc97727b85e4e16cca65:rdma/mesh-tile-sched.hpp > mesh-tile-sched.hpp
fi
# The instruction builder is a private C API. Pin it as a unit, including
# all its headers, even when another job is editing the Mesh checkout.
revision=2b2fce015a6e0c7cab5d37ee3a4784d5a3a65004
emitter="$PWD/mesh-$revision"
mkdir -p "$emitter"
git -C "$mesh" archive "$revision" compiler/ocaml compiler/mesh_compiler/csrc \
    compiler/mesh_compiler/term_schema.py 'rdma/*.h' | tar -xf - -C "$emitter"
python3 "$emitter/compiler/mesh_compiler/term_schema.py" mfx > "$emitter/mfx_wire.h"
csrc="$emitter/compiler/mesh_compiler/csrc"
cc -std=c17 -O2 -c "$csrc/mesh_air_emitter.c" -o air_archive.o & p_arc=$!
cc -std=c17 -O2 -I"$emitter/compiler/ocaml" -I"$emitter" -I"$csrc" -c "$src/air/mesh.c" -o air_instructions.o & p_ins=$!
wait "$p_arc"
wait "$p_ins"
c++ -std=c++20 -O2 -I"$csrc" -I"$src" "$src/air/emit.cc" air_archive.o air_instructions.o -o emit_air
./emit_air > ccctok_air.inc
c++ -std=c++20 -O3 -mcpu=native -fobjc-arc -fPIC -mmacosx-version-min=26.0 \
    -DCCCTOK_DEVICE -I"$PWD" -isystem "$mesh/rdma" -c "$src/tile_device.mm" -o tile_device.o
printf '%s "%s/tile_device.o" %s\n' '-DCCCTOK_DEVICE -mmacosx-version-min=26.0' "$PWD" \
    '-framework Metal -framework Foundation -framework IOSurface' > tile_device.rsp
