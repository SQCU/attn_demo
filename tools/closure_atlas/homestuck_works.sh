#!/bin/sh
# Native collection run. Paths name local data, tools and an isolated
# working directory. All generated payloads stay outside the repository.
set -eu
umask 077
export LC_ALL=C
src=$(cd "$(dirname "$0")/../.." && pwd)
tools=$src/tools/closure_atlas
book=$src/cmux-assets/main/closure-atlas/ccc/ccctok-clodtok/clodtok-768.ccv
pack=$(cd "$1" && pwd -P)
mkdir -p "$2"
run=$(cd "$2" && pwd -P)
mode=${3:-all}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-6}
cd "$run"
if [ ! -e pack ]; then ln -s "$pack" pack; fi
if [ "$(cd pack && pwd -P)" != "$pack" ]; then
    echo "The run directory already points at another archive" >&2
    exit 1
fi
mkdir -p bin index stats views private/media
case "$mode" in
    all|build|viewer|build_fields) sh "$src/src/data/build_tile_device.sh" "$run/build/tile" ;;
esac
native_build() {
    name=$1
    shift
    case "$name" in
        field_*) source=$name; target=$name ;;
        *) source=homestuck_$name; target=hs$name ;;
    esac
    set -- "$@" "@$run/build/tile/tile_device.rsp"
    "${CXX:-c++}" -std=c++20 -O3 -mcpu="${CCC_CPU:-native}" -pthread -I"$src/src/data" \
      "$tools/$source.cc" "$@" -o "$run/bin/$target"
}
native_flags() {
    if [ -n "${AV_PREFIX:-}" ]; then
        av="-I$AV_PREFIX/include -L$AV_PREFIX/lib -lavformat -lavcodec -lswresample -lavutil -lz -lm -liconv"
        if [ "$(uname)" = Darwin ]; then
            av="$av -framework CoreFoundation -framework CoreVideo -framework CoreMedia -framework VideoToolbox -framework Security"
        fi
    else
        av=$(pkg-config --cflags --libs libavformat libavcodec libavutil)
    fi
    if [ -n "${ZSTD_ROOT:-}" ]; then
        zstd="-I$ZSTD_ROOT/include $ZSTD_ROOT/lib/libzstd.a"
    else
        zstd=$(pkg-config --cflags --libs libzstd)
    fi
}
build_fields() {
    native_flags
    native_build field_throughput $av $zstd & rate_pid=$!
    native_build field_traffic $av $zstd & traffic_pid=$!
    native_build motion $av $zstd & motion_pid=$!
    wait "$rate_pid"
    wait "$traffic_pid"
    wait "$motion_pid"
}
build() {
    cp "$book" "$(dirname "$book")/mingram-768.ccv" private/
    for name in fields actions spectral; do cp "$tools/homestuck_works/$name.toml" private/; done
    cp "$tools/homestuck_works/live-fields.toml" .
    native_flags
    native_build media $av & media_pid=$!
    native_build replay $zstd & replay_pid=$!
    native_build motion $av $zstd & motion_pid=$!
    # Patch a private source copy. A sparse Ruffle checkout works too.
    ref=${RUFFLE_SRC:?Point RUFFLE_SRC at the local Ruffle checkout}
    pin=dbc35ddbb30d7435cc85aa5f6bea50b1374b2975
    if [ "$(git -C "$ref" rev-parse HEAD)" != "$pin" ]; then
        echo "The ActionScript hook targets Ruffle $pin" >&2
        exit 1
    fi
    stage=$run/build/collection
    mkdir -p "$stage/engine"
    cp "$tools"/homestuck_works/*.rs "$tools"/homestuck_works/Cargo.* "$stage/"
    rsync -a --exclude .git --exclude target "$ref/" "$stage/engine/"
    git -C "$ref" archive HEAD core/src/avm1/activation.rs core/src/avm2/activation.rs core/src/avm2/script.rs core/src/lib.rs | tar -xf - -C "$stage/engine"
    (
        cd "$stage/engine"
        git apply "$tools/homestuck_works/ruffle.patch"
        cp ../record.rs core/src/record.rs
    )
    export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$run/build/target"}
    cargo build --manifest-path "$stage/Cargo.toml" --release --locked --features ruffle_core --bins
    cp "$CARGO_TARGET_DIR/release/hsindex" "$CARGO_TARGET_DIR/release/hsobserve" bin/
    wait "$media_pid"
    wait "$replay_pid"
    wait "$motion_pid"
    cp bin/hsreplay bin/hsmotion private/
}

declare_sources() {
    bin/hsindex originals index/originals
    bin/hsindex flash index/flash
    if [ -n "${OWNED_TRACKS:-}" ]; then
        bin/hsindex music index/music "$OWNED_TRACKS"
    else
        bin/hsindex music index/music
    fi
    awk -F '\t' '$2=="swf" {print $1}' index/originals/sources.tsv > index/live.lst
    awk -F '\t' '$2=="gif-still"||$2=="gif-animated" {print substr($1,6)}' \
      index/originals/sources.tsv >index/fields.lst
    mkdir -p index/live
    # These parameters define a finite observation, never a file cut.
    set -- bin/hsobserve index/live.lst "${WARM:-24}" "${STEPS:-8}" index/live
    if [ -x /usr/bin/sandbox-exec ]; then
        /usr/bin/sandbox-exec -p '(version 1)(allow default)(deny network*)' "$@"
    else
        "$@"
    fi
}
tapes() {
    for batch in originals live flash music packets; do
        folder=index/$batch
        if [ "$batch" = packets ]; then folder=index/music/packets; fi
        mkdir -p "stats/$batch"
        bin/hsmedia . "$folder" "$book" private/media "stats/$batch" "$batch"
    done
}
fields() {
    bin/hsmotion encode "$book" "${ROSTER:-index/fields.lst}" index/originals/gif.tsv \
        private/fields "${FIELD_WORKERS:-4}" direct
}
compare() {
    bin/hsreplay private compare-media . index stats/replay.tsv
}
catalog() {
    # Optionally include one physical copy of the original markup fields.
    # Keep all alternatives in their existing archive for paired evaluation.
    if [ -n "${TEXT_ARCHIVE:-}" ]; then
        cmp "$TEXT_ARCHIVE/clodtok-768.ccv" private/clodtok-768.ccv
        mkdir -p private/text
        for suffix in tsv clodtok.u16 ccctok-clodtok.u16; do
            cp "$TEXT_ARCHIVE/text/markup.$suffix" private/text/
        done
    fi
    bin/hsreplay private catalog index
}
windows() {
    bin/hsreplay private windows stats/windows.tsv "${WINDOW_PAIRS:-16384}"
}
reference() {
    sh "$tools/homestuck_reference_fields.sh" reference private/fields/motion.tsv
}
report() {
    sh "$tools/homestuck_report.sh" "$run"
}
viewer() {
    app="$run/private/Closure Atlas.app"
    mkdir -p "$app/Contents/MacOS"
    cat >"$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0">
<dict>
<key>CFBundleExecutable</key><string>ClosureAtlas</string>
<key>CFBundleIdentifier</key><string>local.attn-demo.closure-atlas</string>
<key>CFBundleName</key><string>Closure Atlas</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSPrincipalClass</key><string>NSApplication</string>
</dict>
</plist>
PLIST
    if [ -n "${ZSTD_ROOT:-}" ]; then
        set -- "-I$ZSTD_ROOT/include" "$ZSTD_ROOT/lib/libzstd.a"
    else
        set -- $(pkg-config --cflags --libs libzstd)
    fi
    "${CXX:-c++}" -std=c++20 -O3 -fobjc-arc -I"$src/src/data" \
        "$tools/homestuck_viewer.mm" "$@" "@$run/build/tile/tile_device.rsp" -framework AppKit -framework QuartzCore \
        -framework CoreGraphics -o "$app/Contents/MacOS/ClosureAtlas"
    codesign --force --sign - "$app"
}
case "$mode" in
    all) build; declare_sources; tapes; fields; compare; catalog; windows
        if [ "$(uname)" = Darwin ]; then viewer; fi
        report ;;
    build|build_fields|declare_sources|tapes|fields|compare|catalog|windows|reference|viewer|report) "$mode" ;;
    *) echo 'modes: all, build, build_fields, declare_sources, tapes, fields, compare, catalog, windows, reference, viewer, report' >&2;exit 2 ;;
esac
