#!/bin/sh
# Build a standalone Python adapter. Put its output directory on PYTHONPATH.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-"$root/.venv/lib"}
py=${PY:-python3}
cache=${XDG_CACHE_HOME:-"$HOME/.cache"}/attn-demo-jpeg
mkdir -p "$cache" "$out"
out=$(cd "$out" && pwd)
build=$(mktemp -d "$cache/build.XXXXXX")
trap 'rm -r -- "$build"' EXIT

if [ "${2:-}" != --native ]; then
    includes=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
    binding=$("$py" -c 'import importlib.util as u, pathlib; print(pathlib.Path((u.find_spec("pybind11") or u.find_spec("torch")).origin).parent / "include")')
    suffix=$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
    link="-shared"
    if [ "$(uname)" = Darwin ]; then link="-bundle -undefined dynamic_lookup"; fi
fi
if [ "${2:-}" = --ingress ] || [ "${2:-}" = --fabric ]; then
    if [ "$2" = --fabric ]; then
        # The client belongs to the bridge on this host. Build for its
        # native target instead of advertising the standalone I/O minimum.
        lib=${MESH_CLIENT_ROOT:-"$HOME/mesh"}/rdma
        set -- -DCCC_FABRIC -I"$lib" -L"$lib" -Wl,-rpath,"$lib" -lmesh
    else
        set -- -mmacosx-version-min=14.0
    fi
    ${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -fPIC -fvisibility=hidden $link \
        -fobjc-arc -framework Metal -framework Foundation \
        "$@" -I"$binding" -I"$includes" "$root/src/data/enclosure_ingress.mm" \
        -o "$build/_enclosure_ingress$suffix"
    mv "$build/_enclosure_ingress$suffix" "$out/_enclosure_ingress$suffix"
    exit 0
fi
if [ "${2:-}" = --references ] || [ "${2:-}" = --mesh ]; then
    if [ "$2" = --mesh ]; then
        mesh=${MESH_ROOT:-"$HOME/mesh"}
        PYTHONPATH="$mesh/compiler/mesh_compiler${PYTHONPATH:+:$PYTHONPATH}" \
            "$py" "$root/tools/ccc_air.py" "${MESH_SILICON:-apple_m6}" "$build/ccc.metallib"
        set -- -x objective-c++ -DCCC_MESH -fobjc-arc -mmacosx-version-min=26.0 -I"$mesh/rdma" \
            "$mesh/rdma/mesh-as4-ane.mm" -framework Foundation -framework IOSurface -framework Metal
    else
        set --
    fi
    ${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -fPIC -fvisibility=hidden $link "$@" \
        -I"$binding" -I"$includes" "$root/src/data/reference_pieces.cc" \
        -o "$build/_reference_pieces$suffix"
    if [ -f "$build/ccc.metallib" ]; then mv "$build/ccc.metallib" "$out/ccc.metallib"; fi
    mv "$build/_reference_pieces$suffix" "$out/_reference_pieces$suffix"
    exit 0
fi
if [ "${2:-}" != --native ]; then
    ${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -ffp-contract=off -fPIC -fvisibility=hidden $link \
        -I"$binding" -I"$includes" "$root/src/data/enclosure_module.cc" -o "$build/_enclosure$suffix"
    mv "$build/_enclosure$suffix" "$out/_enclosure$suffix"
    if [ "${2:-}" = --core ]; then exit 0; fi
fi

source_archive() {
    url="https://codeload.github.com/google/$1/tar.gz/$2"
    tgz="$cache/$1-$2.tgz"
    if [ ! -f "$tgz" ]; then
        curl -fsSL --retry 2 "$url" -o "$build/download"
        mv "$build/download" "$tgz"
    fi
    printf '%s  %s\n' "$3" "$tgz" | shasum -a 256 -c -
    tar -xf "$tgz" -C "$build"
}

pin=c18b9625ef045b0b89ebb4439ae2339e2160df71
source_archive brunsli "$pin" dfc22b0090ea90767879507bc8aaa90991a268554c4adf37c7808a895ba1b7a9
source_archive brotli v1.2.0 816c96e8e8f193b40151dad7e8ff37b1221d019dbcb9c35cd3fadbfe6477dfec
br="$build/brunsli-$pin/c"
bt="$build/brotli-1.2.0/c"
(cd "$br" && git apply --unidiff-zero "$root/src/data/jpeg_markers.patch")
cd "$build"
# Both Brunsli and Brotli have a state and constants translation unit.
# Keep the C objects separate as the native inverse links both decoders.
mkdir brotli-objects
(cd brotli-objects && ${CC:-cc} -O3 -fPIC -fvisibility=hidden -I"$bt/include" -c "$bt"/common/*.c "$bt"/dec/*.c)
mode=${2:-}
set -- "$root/src/data/jpeg_fields.cc" \
    "$br"/enc/jpeg_data_reader.cc "$br"/enc/jpeg_huffman_decode.cc \
    "$br"/dec/jpeg_data_writer.cc "$br"/dec/state.cc \
    "$br"/common/constants.cc "$br"/common/platform.cc
if [ "$mode" = --native ]; then
    ${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -fPIC -DCCC_NATIVE -I"$br/include" -I"$bt/include" -c "$@"
    libtool -static -o "$out/jpeg.a" ./*.o brotli-objects/*.o
    exit 0
fi
${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -fPIC -fvisibility=hidden $link \
    -I"$binding" -I"$includes" -I"$br/include" -I"$bt/include" "$@" brotli-objects/*.o -o "$build/_enclosure_jpeg$suffix"
mv "$build/_enclosure_jpeg$suffix" "$out/_enclosure_jpeg$suffix"
