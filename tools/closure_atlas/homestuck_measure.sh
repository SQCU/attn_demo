#!/bin/sh
# Run on an Apple Silicon worker from the committed checkout. No downloads.
# Usage: PY=... AV_PREFIX=... sh tools/closure_atlas/homestuck_measure.sh PACK RUN_DIR
# The public TSV directory is the only output intended for the repository.
set -eu
umask 077
# Full native collection route, independent of the optional text reference.
if [ "${1:-}" = "--works" ]; then
    shift
    exec sh "$(dirname "$0")/homestuck_works.sh" "$@"
fi
pack=$(cd "$1" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
py=${PY:-python3}
export LC_ALL=C
native=$out/native
stats=$out/public
private=$out/private
index=$out/index
ref=$out/reference
tools=$root/tools/closure_atlas
books=$root/cmux-assets/main/closure-atlas/ccc/ccctok-clodtok
mkdir -p "$native" "$stats" "$private" "$index" "$ref"
export PYTHONPATH="$root:$native:${PYTHONPATH:-}"
cxx=${CXX:-clang++}
include=$("$py" -c 'import sysconfig;print(sysconfig.get_path("include"))')
bind=$("$py" -c 'import importlib.util as u,pathlib;print(pathlib.Path((u.find_spec("pybind11") or u.find_spec("torch")).origin).parent/"include")')
suffix=$("$py" -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')
sh "$root/src/data/build_tile_device.sh" "$native/tile"
build_native() {
  tool=$1
  shift
  "$cxx" -std=c++20 -O3 -mcpu=native -pthread -Isrc/data "$tools/homestuck_$tool.cc" "$@" "@$native/tile/tile_device.rsp" -o "$native/$tool"
}
swiftc -O "$tools/homestuck_index.swift" -o "$native/index"
build_native text
if [ -n "${ZSTD_ROOT:-}" ]; then
  build_native replay -I"$ZSTD_ROOT/include" "$ZSTD_ROOT/lib/libzstd.a"
else
  build_native replay $(pkg-config --cflags --libs libzstd)
fi
build_native reference -fPIC -fvisibility=hidden -bundle -undefined dynamic_lookup -I"$include" -I"$bind"
mv "$native/reference" "$native/_hs_reference$suffix"
if [ -n "${AV_PREFIX:-}" ]; then
  build_native media -I"$AV_PREFIX/include" -L"$AV_PREFIX/lib" -lavformat -lavcodec -lswresample \
    -lavutil -lz -lm -liconv -framework CoreFoundation -framework CoreVideo -framework CoreMedia \
    -framework VideoToolbox -framework Security
else
  build_native media $(pkg-config --cflags --libs libavformat libavcodec libavutil)
fi
"$native/index" "$pack" "$index"
for group in views unicode unicode-blocks unicode-locations cue markup colors entities spellings digits digit-cost; do
  cp "$index/$group.tsv" "$stats/"
done
cp "$books/clodtok-768.ccv" "$private/"
# Only Land's external reference implementation needs CPython. It is outside
# the native tokenization and held-out fitting paths.
for mode in vocabulary markup record reading game damara; do
  for family in 3.0 4.7; do echo "$family $mode"; done
done | xargs -P 6 -n 2 "$py" -c 'import _hs_reference,sys;_hs_reference.run(sys.argv[3],sys.argv[4],sys.argv[1],sys.argv[2])' "$index" "$ref"
awk 'FNR==1 && NR!=1{next}{print}' "$ref"/ctok-*.tsv >"$stats/reference.tsv"
{
  printf 'book\tview\tfields\tnormalized_fields\tframe_cost_per_field\tcontent_ids\n'
  cat "$ref"/*.frame
} >"$stats/frames.tsv"
"$native/text" "$index" "$ref" "$books" "$private/text" "$stats"
"$native/media" "$pack" "$index" "$private/clodtok-768.ccv" "$private/media" "$stats"
"$native/replay" "$private" compare "$pack" "$index" "$stats/replay.tsv"
sh "$tools/homestuck_report.sh" --text-view "$stats"
