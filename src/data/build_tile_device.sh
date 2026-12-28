#!/bin/sh
# Incremental binary AIR bitcode + archive builder via Mesh compiler.
set -eu
src=$(cd "$(dirname "$0")" && pwd)
mesh=${MESH_ROOT:-"$HOME/mesh"}
mkdir -p "$1"
cd "$1"
if [ "$(uname -sm)" != "Darwin arm64" ]; then
    : > tile_device.rsp
    exit 0
fi
ln -sfn "$mesh/rdma/mesh-ane-stream.hpp" st_ane_stream.hpp
if [ ! -f "$mesh/rdma/mesh-tile-sched.hpp" ] && [ ! -f mesh-tile-sched.hpp ]; then
    git -C "$mesh" show 11f6c1994f16ffe64a17cc97727b85e4e16cca65:rdma/mesh-tile-sched.hpp > mesh-tile-sched.hpp
fi
revision=2b2fce015a6e0c7cab5d37ee3a4784d5a3a65004
emitter="$PWD/mesh-$revision"
csrc="$emitter/compiler/mesh_compiler/csrc"
if [ ! -f "$emitter/mfx_wire.h" ]; then
    mkdir -p "$emitter"
    git -C "$mesh" archive "$revision" compiler/ocaml compiler/mesh_compiler/csrc \
        compiler/mesh_compiler/term_schema.py 'rdma/*.h' | tar -xf - -C "$emitter"
    python3 "$emitter/compiler/mesh_compiler/term_schema.py" mfx > "$emitter/mfx_wire.h"
fi

p_arc=
if [ ! -f air_archive.o ] || [ "$csrc/mesh_air_emitter.c" -nt air_archive.o ]; then
    cc -std=c17 -O2 -c "$csrc/mesh_air_emitter.c" -o air_archive.o & p_arc=$!
fi
p_ins=
if [ ! -f air_instructions.o ] || [ "$src/air/mesh.c" -nt air_instructions.o ] || [ "$src/air/mesh.h" -nt air_instructions.o ]; then
    cc -std=c17 -O2 -I"$emitter/compiler/ocaml" -I"$emitter" -I"$csrc" -c "$src/air/mesh.c" -o air_instructions.o & p_ins=$!
fi
p_dev=
if [ ! -f tile_device.o ] || [ "$src/tile_device.mm" -nt tile_device.o ] || [ "$src/tile_device.h" -nt tile_device.o ] || [ "$src/tile_runtime.h" -nt tile_device.o ] || [ "$src/tile_program.def" -nt tile_device.o ] || [ "$src/tile_bits.h" -nt tile_device.o ]; then
    c++ -std=c++20 -O3 -mcpu=native -fobjc-arc -fPIC -mmacosx-version-min=26.0 \
        -DCCCTOK_DEVICE -I"$PWD" -isystem "$mesh/rdma" -c "$src/tile_device.mm" -o tile_device.o & p_dev=$!
fi
if [ -n "$p_arc" ]; then wait "$p_arc"; fi
if [ -n "$p_ins" ]; then wait "$p_ins"; fi

need_air=0
if [ ! -f ccctok_air.o ] || [ air_archive.o -nt ccctok_air.o ] || [ air_instructions.o -nt ccctok_air.o ] || [ "$src/tile_program.def" -nt ccctok_air.o ] || [ "$src/tile_bits.h" -nt ccctok_air.o ]; then
    need_air=1
else
    for hdr in "$src"/air/*; do
        if [ "$hdr" -nt ccctok_air.o ]; then need_air=1; break; fi
    done
fi
if [ "$need_air" -ne 0 ]; then
    c++ -std=c++20 -O2 -I"$csrc" -I"$src" "$src/air/emit.cc" air_archive.o air_instructions.o -o emit_air
    ./emit_air ccctok_air.metallib
    cat > ccctok_air.s <<'ASM'
.section __DATA,__const
.globl _ccctok_air
.globl _ccctok_air_end
.p2align 4
_ccctok_air:
.incbin "ccctok_air.metallib"
_ccctok_air_end:
ASM
    cc -c ccctok_air.s -o ccctok_air.o
fi
if [ -n "$p_dev" ]; then wait "$p_dev"; fi
rm -f ccctok_air.inc
printf '%s "%s/tile_device.o" "%s/ccctok_air.o" %s\n' '-DCCCTOK_DEVICE -mmacosx-version-min=26.0' "$PWD" "$PWD" \
    '-framework Metal -framework Foundation -framework IOSurface' > tile_device.rsp
