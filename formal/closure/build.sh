#!/bin/sh
# Build the proof, then report kernel dependencies. Only Lean's Init is used.
set -eu
atlas=
if [ "$#" -gt 0 ]; then
    case "$1" in
        /*) atlas="$1" ;;
        *) atlas="$PWD/$1" ;;
    esac
fi
cd "$(dirname "$0")"
lean="${LEAN:-lean}"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export LEAN_PATH="$work"
"$lean" --version
for module in Wire Support Positions Views Dialogue Section Body Metadata Stream \
              Publication Read Recorded Reader Scalars Receiver Envelope Inverse \
              NormalForm CountScope NextDigit ReducedRecords Stages Branches Residual Bounded Composition Cuts \
              Observations Dictionary Bindings Actions Reachability Continuations
do
    "$lean" -j1 -DwarningAsError=true -o "$work/$module.olean" "$module.lean"
    printf '%s\n' "$module"
done
"$lean" -j1 -DwarningAsError=true -t0 Dependencies.lean
if [ -n "$atlas" ]; then
    "$lean" -j1 -DwarningAsError=true -t0 --run Atlas.lean > "$atlas"
fi
