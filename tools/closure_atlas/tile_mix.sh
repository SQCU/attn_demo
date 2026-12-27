#!/bin/sh
# Run inside the build directory, with the ordinary field evaluator
# CFLAGS and LFLAGS. $1 names the reference listing and $2 the output stem.
set -eu
tools=$(cd "$(dirname "$0")" && pwd)
asm=$1
out=$2
roster=$3
shift 3
awk -v data="$out.map" -f "$tools/tile_mix.awk" "$asm" > "$out.s"
c++ -c "$out.s" -o "$out.o"
c++ $CFLAGS "$tools/tile_mix_counts.cc" "$out.o" $LFLAGS -o "$out"
(
cd "$D"
CCCTOK_WORKERS=1 CCCTOK_ENGINES=cpu "$out" "$BOOK" "$roster" 1 1 "$@"
) >"$out.population" 2>"$out.visits"
awk 'NR==FNR{if($1=="block")q[$2]=$3;next}
{key=$2"\t"$4"\t"$3;instructions[key]+=q[$1];ops[key]+=q[$1]*$5}
END{for(k in instructions) if(instructions[k])printf("%s\t%.0f\t%.0f\n",k,instructions[k],ops[k])}' \
  "$out.visits" "$out.map" | LC_ALL=C sort > "$out.tsv"
awk -F '\t' '{ins[$2]+=$4; lanes[$2]+=$5}END{for(k in ins)printf("%s\t%.0f\t%.0f\n",k,ins[k],lanes[k])}' \
  "$out.tsv" | LC_ALL=C sort
