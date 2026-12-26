#!/bin/sh
# Use the LLVM library to declare physical bitstream closures.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
config=${LLVM_CONFIG:-llvm-config}
flags=$("$config" --cxxflags)
link=$("$config" --link-static --ldflags --libs core bitreader bitwriter bitstreamreader support --system-libs)
out=$1
mkdir -p "$out"
${CXX:-c++} $flags -O3 -std=c++17 "$root/tools/closure_atlas/llvm_bitcode_spans.cc" $link -o "$out/llvm_bitcode_spans"
