#!/bin/sh
# Build the ccctok and clodtok Python extension (_enclosure). Put its output directory on PYTHONPATH.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
out="$root/.venv/lib"
for arg in "$@"; do
    case "$arg" in
        --core) ;;
        *) out="$arg" ;;
    esac
done
py=${PY:-python3}
mkdir -p "$out"
out=$(cd "$out" && pwd)
includes=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
binding=$("$py" -c 'import importlib.util as u, pathlib; print(pathlib.Path((u.find_spec("pybind11") or u.find_spec("torch")).origin).parent / "include")')
suffix=$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
link="-shared"
if [ "$(uname)" = Darwin ]; then link="-bundle -undefined dynamic_lookup"; fi
set --
# Optional source of saved field actions. The dictionary and the CCC
# decoder themselves need neither the archive nor the storage library.
if [ -n "${ZSTD_ROOT:-}" ]; then
    set -- "$@" -DCCCTOK_ZSTD -I"$ZSTD_ROOT/include" "$ZSTD_ROOT/lib/libzstd.a"
elif command -v pkg-config >/dev/null 2>&1 && pkg-config --exists libzstd; then
    set -- "$@" -DCCCTOK_ZSTD $(pkg-config --cflags --libs libzstd)
elif [ -f /opt/homebrew/opt/zstd/include/zstd.h ]; then
    set -- "$@" -DCCCTOK_ZSTD -I/opt/homebrew/opt/zstd/include -L/opt/homebrew/opt/zstd/lib -lzstd
fi
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
if [ "$(uname -sm)" = "Darwin arm64" ] && [ "${CCCTOK_ENGINES:-}" != cpu ]; then
    sh "$root/src/data/build_tile_device.sh" "$build"
    set -- "$@" -DCCCTOK_DEVICE "$build/tile_device.o" -framework Metal -framework Foundation -framework IOSurface
fi
${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -fPIC -fvisibility=hidden $link \
    -I"$binding" -I"$includes" "$root/src/data/enclosure_module.cc" "$@" -o "$build/_enclosure$suffix"
mv "$build/_enclosure$suffix" "$out/_enclosure$suffix"
set --
if [ -n "${AV_PREFIX:-}" ]; then
    set -- "-I$AV_PREFIX/include" "-L$AV_PREFIX/lib" -lavformat -lavcodec -lswscale -lswresample -lavutil -lz -lm
    if [ "$(uname)" = Darwin ]; then
        set -- "$@" -liconv -framework CoreFoundation -framework CoreVideo -framework CoreMedia \
            -framework VideoToolbox -framework Security
    fi
elif command -v pkg-config >/dev/null 2>&1 && pkg-config --exists libavformat libavcodec libswscale libswresample libavutil; then
    set -- $(pkg-config --cflags --libs libavformat libavcodec libswscale libswresample libavutil)
fi
if [ "$#" -gt 0 ]; then
    ${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -fPIC -fvisibility=hidden $link \
        -I"$binding" -I"$includes" "$root/src/data/cca/media_io.cc" "$@" -o "$build/_cca_media$suffix"
    mv "$build/_cca_media$suffix" "$out/_cca_media$suffix"
fi
llvm_cfg=${LLVM_CONFIG:-$(command -v /opt/homebrew/opt/llvm@21/bin/llvm-config || command -v llvm-config || true)}
if [ -n "$llvm_cfg" ]; then
    llvm_inc=$("$llvm_cfg" --includedir)
    llvm_lib=$("$llvm_cfg" --libdir)
    ${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -fPIC -fvisibility=hidden $link \
        -I"$binding" -I"$includes" -I"$llvm_inc" "$root/src/data/cca/llvm_stripper.cc" \
        -L"$llvm_lib" -Wl,-rpath,"$llvm_lib" -lLLVM-21 -o "$build/_cca_llvm$suffix"
    mv "$build/_cca_llvm$suffix" "$out/_cca_llvm$suffix"
fi
