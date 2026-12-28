#!/bin/sh
# Incremental binary AIR 2.8 bitcode + MTLB archive builder via pure OCaml.
set -eu
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
: > tile_device.rsp
if [ "$(uname -sm)" != "Darwin arm64" ]; then
    exit 0
fi
ocamlopt_bin=${OCAMLOPT:-$(command -v /opt/homebrew/bin/ocamlopt || command -v ocamlopt)}
if [ ! -f emit_fused ] || [ "$src/air/emit_fused.ml" -nt emit_fused ]; then
    cp "$src/air/emit_fused.ml" emit_fused.ml
    "$ocamlopt_bin" -O3 emit_fused.ml -o emit_fused
fi
if [ ! -f ccctok_fused.metallib ] || [ emit_fused -nt ccctok_fused.metallib ]; then
    ./emit_fused ccctok_fused.metallib
fi
