#!/bin/sh
# Extract the native lowering of the linked forward field projection. To
# reassemble a straight-line slice, supply the first and last PC (inclusive).
set -eu
export LC_ALL=C
image=$1
out=$2
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
{
    file "$image"
    shasum -a 256 "$image"
    xcrun clang --version | head -2
} > "$out/image.txt"
dump() { xcrun llvm-objdump --macho --disassemble --mattr=+lse "$1"; }
dump "$image" > "$tmp/image"
awk '
/^[_a-zA-Z].*:$/ && !/^[[:xdigit:]]+:/ {
    use=($0 ~ /^__Z(Z)?N(K)?3cca/ &&
         $0 ~ /(Layout9transformILb0ENS|Projection5applyILb0|Projection6reduceILb0Ed|Projection[0-9]+(contract|project|accumulate|publish).*ILb0)/)
}
use {print}
' "$tmp/image" > "$out/forward.arm64"
awk -F '\t' '/^[[:xdigit:]]+:/ {op[$3]++}
END {for(k in op) print k "\t" op[k]}' "$out/forward.arm64" | sort > "$out/static.tsv"
if [ "$#" -lt 4 ]; then exit 0; fi
# Input PCs are chosen inside one block of the register contraction.
# Use relocatable objects only. No writes into the running executable.
awk -F '\t' -v first="$3:" -v last="$4:" '
$1==first {inside=1}
inside {print}
$1==last {exit}
' "$out/forward.arm64" > "$out/window.arm64"
{
    printf '.text\n.p2align 2\n_tile_window:\n'
    cut -f3- "$out/window.arm64"
} > "$out/window.s"
xcrun clang -arch arm64 -c -x assembler "$out/window.s" -o "$tmp/window.o"
dump "$tmp/window.o" | sed '1s|.*/|reassembled/|' > "$out/reassembled.arm64"
bytes() { awk -F '\t' '/^[[:space:]]*[[:xdigit:]]+:/ {print $2}' "$1"; }
bytes "$out/window.arm64" > "$tmp/old"
bytes "$out/reassembled.arm64" > "$tmp/new"
paste "$tmp/old" "$tmp/new" | awk -F '\t' '
BEGIN {print "linked_words\treassembled_words\tunequal_words"}
{src+=($1!="");dst+=($2!="");delta+=($1!=$2)}
END {print src "\t" dst "\t" delta}
' > "$out/words.tsv"
cat "$out/words.tsv"
