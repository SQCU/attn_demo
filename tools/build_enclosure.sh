#!/bin/sh
# Incremental builder for ccctok/clodtok Python extensions (_enclosure, _cca_media, _cca_llvm).
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
out="$root/.venv/lib"
out_set=0
core=0
for arg in "$@"; do
    case "$arg" in
        --core) core=1 ;;
        -*)
            echo "usage: sh tools/build_enclosure.sh [--core] [OUT_DIR]" >&2
            exit 2
            ;;
        *)
            if [ "$out_set" -ne 0 ]; then
                echo "usage: sh tools/build_enclosure.sh [--core] [OUT_DIR]" >&2
                exit 2
            fi
            out="$arg"
            out_set=1
            ;;
    esac
done
py=${PY:-python3}
mkdir -p "$out"
out=$(cd "$out" && pwd)
build="${CCCTOK_BUILD_DIR:-$out/.tile_build}"
mkdir -p "$build"
includes=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
binding=$("$py" -c 'import importlib.util as u, pathlib; print(pathlib.Path((u.find_spec("pybind11") or u.find_spec("torch")).origin).parent / "include")')
suffix=$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
link="-shared"
if [ "$(uname)" = Darwin ]; then link="-bundle -undefined dynamic_lookup"; fi

sh "$root/src/data/build_tile_device.sh" "$build"

need_core=0
target_core="$out/_enclosure$suffix"
if [ ! -f "$target_core" ] || [ "$build/tile_device.o" -nt "$target_core" ] || [ "$build/ccctok_air.o" -nt "$target_core" ]; then
    need_core=1
else
    for f in "$root"/src/data/*.h "$root"/src/data/*.cc "$root"/src/data/cca/*.h; do
        if [ -f "$f" ] && [ "$f" -nt "$target_core" ]; then need_core=1; break; fi
    done
fi
pid_core=
if [ "$need_core" -ne 0 ]; then
    set --
    if [ -n "${ZSTD_ROOT:-}" ]; then
        set -- "$@" -DCCCTOK_ZSTD -I"$ZSTD_ROOT/include" "$ZSTD_ROOT/lib/libzstd.a"
    elif command -v pkg-config >/dev/null 2>&1 && pkg-config --exists libzstd; then
        set -- "$@" -DCCCTOK_ZSTD $(pkg-config --cflags --libs libzstd)
    elif [ -f /opt/homebrew/opt/zstd/include/zstd.h ]; then
        set -- "$@" -DCCCTOK_ZSTD -I/opt/homebrew/opt/zstd/include -L/opt/homebrew/opt/zstd/lib -lzstd
    fi
    (
        set -- "$@" "@$build/tile_device.rsp"
        ${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -fPIC -fvisibility=hidden $link \
            -I"$binding" -I"$includes" "$root/src/data/enclosure_module.cc" "$@" -o "$build/_enclosure$suffix"
        mv "$build/_enclosure$suffix" "$target_core"
    ) & pid_core=$!
fi
if [ "$core" -ne 0 ]; then
    if [ -n "$pid_core" ]; then wait "$pid_core"; fi
    exit 0
fi

pid_media=
target_media="$out/_cca_media$suffix"
if [ ! -f "$target_media" ] || [ "$root/src/data/cca/media_io.cc" -nt "$target_media" ]; then
    set --
    if [ -n "${AV_PREFIX:-}" ]; then
        set -- "-I$AV_PREFIX/include" "-L$AV_PREFIX/lib" -lavformat -lavcodec -lswscale -lswresample -lavutil -lz -lm
        if [ "$(uname)" = Darwin ]; then
            set -- "-I$AV_PREFIX/include" "-L$AV_PREFIX/lib" -lavformat -lavcodec -lswscale -lswresample -lavutil -lz -lm \
                -liconv -framework CoreFoundation -framework CoreVideo -framework CoreMedia -framework VideoToolbox -framework Security
        fi
    elif command -v pkg-config >/dev/null 2>&1 && pkg-config --exists libavformat libavcodec libswscale libswresample libavutil; then
        set -- $(pkg-config --cflags --libs libavformat libavcodec libswscale libswresample libavutil)
    fi
    if [ "$#" -gt 0 ]; then
        (
            ${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -fPIC -fvisibility=hidden $link \
                -I"$binding" -I"$includes" "$root/src/data/cca/media_io.cc" "$@" -o "$build/_cca_media$suffix"
            mv "$build/_cca_media$suffix" "$target_media"
        ) & pid_media=$!
    fi
fi

pid_llvm=
target_llvm="$out/_cca_llvm$suffix"
if [ ! -f "$target_llvm" ] || [ "$root/src/data/cca/llvm_stripper.cc" -nt "$target_llvm" ]; then
    llvm_cfg=${LLVM_CONFIG:-$(command -v /opt/homebrew/opt/llvm@21/bin/llvm-config || command -v llvm-config || true)}
    if [ -n "$llvm_cfg" ]; then
        (
            llvm_inc=$("$llvm_cfg" --includedir)
            llvm_lib=$("$llvm_cfg" --libdir)
            llvm_libs=$("$llvm_cfg" --link-shared --libs)
            ${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -fPIC -fvisibility=hidden $link \
                -I"$binding" -I"$includes" -I"$llvm_inc" "$root/src/data/cca/llvm_stripper.cc" \
                -L"$llvm_lib" -Wl,-rpath,"$llvm_lib" $llvm_libs -o "$build/_cca_llvm$suffix"
            mv "$build/_cca_llvm$suffix" "$target_llvm"
        ) & pid_llvm=$!
    fi
fi
if [ -n "$pid_core" ]; then wait "$pid_core"; fi
if [ -n "$pid_media" ]; then wait "$pid_media"; fi
if [ -n "$pid_llvm" ]; then wait "$pid_llvm"; fi
