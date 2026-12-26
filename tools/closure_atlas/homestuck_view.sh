#!/bin/sh
# Inline only aggregate measurements. An offline report needs no local server.
set -eu
dir=$(cd "$1" && pwd)
template="$(dirname "$0")/homestuck_view.html.in"
{
  sed '/^<\/body>/,$d' "$template"
  for table in text markers reference agreement unicode unicode-tiling views engram cue spellings digit-cost; do
    printf '<script id="data-%s" type="text/plain">\n' "$table"
    sed 's/</\\u003c/g' "$dir/$table.tsv"
    printf '</script>\n'
  done
  printf '</body>\n</html>\n'
} > "$dir/index.html"
