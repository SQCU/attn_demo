#!/bin/sh
# Build the pinned FFmpeg MPEG-1/2 and Layer II tables, without a CLI, networking,
# input protocols, device drivers, filters or hardware codecs.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
out=$1
mkdir -p "$out"
out=$(cd "$out" && pwd)
tag=7.1.1
cache=${XDG_CACHE_HOME:-"$HOME/.cache"}/attn-demo-mpeg
mkdir -p "$cache"
tgz="$cache/ffmpeg-$tag.tar.xz"
hash=733984395e0dbbe5c046abda2dc49a5544e7e0e1e2366bba849222ae9e3a03b1
key=$({ cat "$0" "$root/src/data/ffmpeg_syntax.patch"; printf '%s\n' "${CCC_CPU_FLAGS:-}"; } |
      shasum -a 256 | cut -c1-16)
ff="$cache/$tag-$key-$(uname -m)"
if [ ! -f "$ff/complete" ]; then
    build=$(mktemp -d "$cache/build.XXXXXX")
    trap 'rm -r -- "$build"' EXIT
    if [ ! -f "$tgz" ]; then
        curl -fsSL --retry 3 "https://ffmpeg.org/releases/ffmpeg-$tag.tar.xz" -o "$build/tar"
        mv "$build/tar" "$tgz"
    fi
    printf '%s  %s\n' "$hash" "$tgz" | shasum -a 256 -c -
    tar -xf "$tgz" -C "$build"
    cd "$build/ffmpeg-$tag"
    git apply --unidiff-zero "$root/src/data/ffmpeg_syntax.patch"
    # Independent parsing channels enter FFmpeg concurrently. Its global
    # VLC tables rely on ff_thread_once even with one thread per picture.
    case $(uname -m) in
        arm64|aarch64) asm=--enable-asm ;;
        *) asm=--disable-asm ;;
    esac
    ./configure --disable-everything --disable-autodetect --disable-doc --disable-network \
        --disable-programs --disable-avdevice --disable-avformat --disable-avfilter \
        --disable-swscale --disable-swresample --enable-pthreads --disable-debug \
        "$asm" --extra-cflags="${CCC_CPU_FLAGS:-}" --optflags=-O3 --enable-pic \
        --enable-decoder=mpeg1video,mpeg2video,mp2 --enable-parser=mpegvideo
    make -j "${JOBS:-6}" libavcodec/libavcodec.a libavutil/libavutil.a
    touch complete
    cd "$build"
    mv "ffmpeg-$tag" "$ff"
    cd "$root"
fi
if [ "${2:-}" = --library ]; then exit 0; fi
if [ "${2:-}" = --native ]; then
    ${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -fPIC -DCCC_NATIVE -iquote "$ff" \
        -c "$root/src/data/mpeg_syntax.cc" -o "$out/mpeg.o"
    libtool -static -o "$out/mpeg.a" "$out/mpeg.o" "$ff/libavcodec/libavcodec.a" "$ff/libavutil/libavutil.a"
    exit 0
fi
py=${PY:-python3}
includes=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
binding=$("$py" -c 'import importlib.util as u, pathlib; print(pathlib.Path((u.find_spec("pybind11") or u.find_spec("torch")).origin).parent / "include")')
suffix=$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
link="-shared"
if [ "$(uname)" = Darwin ]; then link="-bundle -undefined dynamic_lookup"; fi
${CXX:-c++} -std=c++20 -O3 ${CCC_CPU_FLAGS:-} -fPIC -fvisibility=hidden $link \
    -I"$binding" -I"$includes" -iquote "$ff" "$root/src/data/mpeg_syntax.cc" \
    "$ff/libavcodec/libavcodec.a" "$ff/libavutil/libavutil.a" -o "$out/_mpeg_syntax$suffix"
