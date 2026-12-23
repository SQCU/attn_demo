#!/bin/sh
# Publish an offline view of the seven-poll video at ordinal zero.
# Input is the standalone u16 publication from ccc_releases extract.
set -eu
aten=${ATEN_ROOT:-"$HOME/.venv-mesh-uv/lib/python3.12/site-packages/torch"}
export DYLD_LIBRARY_PATH="$aten/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
b=$1
dict=$2
tape=$3
out=$4
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
codec=$b/ccc_codec
"$codec" --u16 decode "$dict" "$tape" "$tmp/end.av" >"$tmp/layers.tsv"
"$codec" --u16 encode "$dict" "$tmp/end.av" "$tmp/again" video 512 320 7 50 48000 >/dev/null
cmp "$tape" "$tmp/again"
"$codec" --u16 beam "$dict" "$tape" "$tmp/beam" 5 80 128 240 384 >"$tmp/beam.tsv"
"$codec" --u16 live "$dict" - "$tmp/beam.av" <"$tmp/beam" >/dev/null

# The browser receives actual native synthesis outputs. The gzip layer
# belongs to the web page only. It never enters the ID vocabulary.
printf 'choice\tids\tplacement\toccupied\tsha256\n' >"$out/clip.tsv"
echo 'const views = [' >"$out/clip.js"
publish_view() {
    data="$tmp/$1.av"
    hash=$(shasum -a 256 "$data" | cut -d' ' -f1)
    printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$hash" >>"$out/clip.tsv"
    printf "['%s',%s,%s,%s,'%s','" "$1" "$2" "$3" "$4" "$hash" >>"$out/clip.js"
    gzip -nc "$data" | base64 | tr -d '\r\n' >>"$out/clip.js"
    printf "'],\n" >>"$out/clip.js"
}
totals() {
    awk 'NR>3 {support+=$5-$4; atoms+=$8;print $1,$6,support,atoms}' "$1"
}
totals "$tmp/layers.tsv" >"$tmp/schedule"
while read -r depth ids placement occupied; do
    cp "$tape" "$tmp/cut"
    truncate -s "$((2*ids))" "$tmp/cut"
    "$codec" --u16 prefix "$dict" "$tmp/cut" "$tmp/$depth.av" >/dev/null
    publish_view "$depth" "$ids" "$placement" "$occupied"
done <"$tmp/schedule"
cmp "$tmp/9.av" "$tmp/end.av"
totals "$tmp/beam.tsv" | tail -1 | while read -r depth ids placement occupied; do
    publish_view beam "$ids" "$placement" "$occupied"
done
echo ']' >>"$out/clip.js"
cp "$tape" "$out/recording.u16"
cp "$tmp/beam" "$out/selection.u16"

"$b/ccc_views" branches "$dict" 2 "$out/recording.u16" "$out/selection.u16" >"$out/pair.tsv"
