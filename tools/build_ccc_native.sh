#!/bin/sh
# Build the C++ MinGram feeder. No interpreter headers or runtime.
set -eu
out=$1
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"
out=$(cd "$out" && pwd)
export CCC_CPU_FLAGS=${CCC_CPU_FLAGS:--mcpu=native}
torch=${ATEN_ROOT:-"$HOME/.venv-mesh-uv/lib/python3.12/site-packages/torch"}
if [ "${2:-}" != --link ]; then
    sh "$root/tools/build_enclosure.sh" "$out" --native
    sh "$root/tools/build_mpeg_syntax.sh" "$out" --native
    "${CXX:-c++}" -O3 -std=c++20 $CCC_CPU_FLAGS -ffp-contract=off -DNDEBUG -fPIC \
        -isystem "$torch/include" -c "$root/src/data/enclosure_spectral.cc" -o "$out/spectral.o"
    "${CXX:-c++}" -O3 -std=c++20 $CCC_CPU_FLAGS -ffp-contract=off -DNDEBUG -fPIC \
        -fobjc-arc -c "$root/src/data/ccc_reader.mm" -o "$out/ccc_reader.o"
fi
link_reader() {
    program=$1
    unit=$program
    if [ "$program" = ccc_fabric ]; then unit=ccc_prefetch; fi
    shift
    "${CXX:-c++}" -O3 -std=c++20 $CCC_CPU_FLAGS -DNDEBUG -I"$root/src/data" \
        "$root/tools/closure_atlas/$unit.cc" "$@" "$out/ccc_reader.o" "$out/ccc_codec.o" \
        "$root/src/data/ccc_integrity.cc" "$out/spectral.o" "$out/jpeg.a" "$out/mpeg.a" \
        -L"$torch/lib" -Wl,-rpath,"$torch/lib" -ltorch_cpu -lc10 \
        -framework Metal -framework Foundation -lz -o "$out/$program"
}
"${CXX:-c++}" -O3 -std=c++20 $CCC_CPU_FLAGS -DNDEBUG -c "$root/src/data/ccc_codec.cc" -o "$out/ccc_codec.o"
if [ "${2:-}" = --laws ] || [ "${3:-}" = --laws ]; then
    link_reader ccc_codec
    link_reader ccc_laws -ffp-contract=off
    link_reader ccc_storage -ffp-contract=off
    link_reader ccc_retie -ffp-contract=off
    exit 0
fi
if [ "${2:-}" = --fabric ] || [ "${3:-}" = --fabric ]; then
    lib=${MESH_CLIENT_ROOT:-"$HOME/mesh"}/rdma
    "${CXX:-c++}" -O3 -std=c++20 $CCC_CPU_FLAGS -DNDEBUG -I"$lib" -fobjc-arc \
        -c "$root/src/data/ccc_mesh.mm" -o "$out/ccc_mesh.o"
    link_reader ccc_fabric -DCCC_FABRIC "$root/src/data/ccc_prefetch.cc" \
        "$out/ccc_mesh.o" -L"$lib" -Wl,-rpath,"$lib" -lmesh
    if [ "$2" = --link ]; then exit 0; fi
fi
link_reader ccc_service
link_reader ccc_prefetch "$root/src/data/ccc_prefetch.cc"
link_reader ccc_codec
link_reader ccc_volume
link_reader ccc_views
link_reader ccc_releases
link_reader ccc_locality
link_reader ccc_arrivals
link_reader ccc_charts
link_reader ccc_rules
"${CXX:-c++}" -O3 -std=c++20 $CCC_CPU_FLAGS -DNDEBUG -I"$root/src/data" \
    "$root/tools/closure_atlas/ccc_receipts.cc" -lz -o "$out/ccc_receipts"
