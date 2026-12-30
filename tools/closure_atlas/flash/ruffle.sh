#!/bin/sh
# Ruffle pin verification, ActionScript record patch application, and web build.
#
# Usage:
#   ruffle.sh                                       # prepare and build web runtime in clean Ruffle checkout
#   ruffle.sh --verify-pin <checkout>
#   ruffle.sh --apply-record-patch <engine> <works> [git-apply-args...]
set -eu

RUFFLE_PIN=dbc35ddbb30d7435cc85aa5f6bea50b1374b2975
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)

verify_ruffle_pin() {
    checkout=$1
    if [ "$(git -C "$checkout" rev-parse HEAD)" != "$RUFFLE_PIN" ]; then
        echo "The ActionScript hook targets Ruffle $RUFFLE_PIN" >&2
        exit 1
    fi
}

apply_ruffle_record_patch() {
    engine=$1
    works=$2
    shift 2
    (
        cd "$engine"
        git apply "$works/ruffle.patch" "$@"
    )
}

build_web() {
    verify_ruffle_pin .
    apply_ruffle_record_patch . "$here/../homestuck_works" "$here/player.patch"
    cat "$here/../homestuck_works/record.rs" "$here/capture.rs" > core/src/record.rs
    cat "$here/clock.rs" >> web/src/lib.rs
    perl -pi -e 's/if crate::record::is_source\((\w+\.entire_data\(\))\) \{ crate::record::event\((\d), 0,/if let Some(asset) = crate::record::asset($1) { crate::record::event($2, asset,/' core/src/avm1/activation.rs
    perl -pi -e 's/record::next_unit/record::unit/' core/src/avm2/script.rs
    # Only TextControlCode already derives Deserialize in this revision.
    perl -pi -e '
s/^pub (enum|struct) (PlayerEvent|MouseWheelDelta|ImeEvent|MouseButton|GamepadButton|KeyDescriptor|PhysicalKey|LogicalKey|NamedKey|KeyLocation) \{/#\[derive(serde::Serialize, serde::Deserialize)\]\npub $1 $2 {/;
s/^pub enum TextControlCode \{/#\[derive(serde::Serialize)\]\npub enum TextControlCode {/;
' core/src/events.rs
    cd web
    export CARGO_FEATURES=lzma CARGO_FLAGS='--no-default-features --features canvas,webgl,console_error_panic_hook'
    npm run build --workspace=ruffle-core
    npm run build --workspace=ruffle-selfhosted
}

case "${1:-}" in
    "")
        build_web
        ;;
    --verify-pin)
        shift
        if [ $# -ne 1 ]; then
            echo "usage: $0 --verify-pin <checkout>" >&2
            exit 2
        fi
        verify_ruffle_pin "$@"
        ;;
    --apply-record-patch)
        shift
        if [ $# -lt 2 ]; then
            echo "usage: $0 --apply-record-patch <engine> <works> [git-apply-args...]" >&2
            exit 2
        fi
        apply_ruffle_record_patch "$@"
        ;;
    *)
        echo "usage: $0 [--verify-pin <checkout> | --apply-record-patch <engine> <works> ...]" >&2
        exit 2
        ;;
esac
