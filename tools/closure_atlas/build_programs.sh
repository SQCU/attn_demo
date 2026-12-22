#!/bin/sh
# Compile the existing guest's trace capture and use the LLVM library
# for both module writing and declaration of physical bitstream closures.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
config=${LLVM_CONFIG:-llvm-config}
flags=$("$config" --cxxflags)
link=$("$config" --link-static --ldflags --libs core bitreader bitwriter bitstreamreader support --system-libs)
out=$1
mkdir -p "$out"
${CC:-cc} -O3 -std=c11 -DSCORE_NATIVE -c "$root/src/data/live_guest/score.c" -o "$out/score.o"
${CXX:-c++} $flags -O3 -std=c++17 "$root/tools/closure_atlas/ccc_programs.cc" "$out/score.o" $link -o "$out/ccc_programs"
${CXX:-c++} $flags -O3 -std=c++17 "$root/tools/closure_atlas/llvm_bitcode_spans.cc" $link -o "$out/llvm_bitcode_spans"
