# Shared Ruffle pin and ActionScript patch helper sourced by homestuck_works.sh
# and flash/ruffle.sh.
RUFFLE_PIN=dbc35ddbb30d7435cc85aa5f6bea50b1374b2975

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
