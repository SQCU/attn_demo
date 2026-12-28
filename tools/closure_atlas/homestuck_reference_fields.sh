#!/bin/sh
# Offline reference encoders. Production ccctok never shells out.
# Run in the private collection root. Input ledgers are per-worker
# motion.tsv files. Selection uses the GIF descriptor geometry only.
set -eu
export LC_ALL=C
ff=${FFMPEG:-ffmpeg}
motion=${MOTION:-private/hsmotion}
vocab=${BOOK:-private/clodtok-768.ccv}
out=$1
shift
mkdir -p "$out"
tab=$(printf '\t')
awk -F "$tab" '
  FNR>1 && $2=="ok" && $5>1 {
    group=$5<=5?$5:($5<=10?6:($5<=30?11:31))
    printf "%d\t%.17g\t%s\n",group,$25/($3*$4*$5),substr($1,6)
  }' "$@" | sort -t "$tab" -k1,1n -k2,2g -k3,3 > "$out/coverage.tsv"
awk -F "$tab" '{
  rank[$1,count[$1]++]=$3
} END{
  for (g in count) for (p=1;p<=9;p+=4) print rank[g,int((count[g]-1)*p/10)]
  print "advimgs/ps/autoparry.gif"
  print "advimgs/ps/brutalaffront.gif"
}' "$out/coverage.tsv" |sort -u > "$out/examples.lst"
"$motion" encode "$vocab" "$out/examples.lst" index/originals/gif.tsv "$out" 4 direct
printf 'path\twidth\theight\tframes\tgif\tccc\tids\tljpeg\tx264rgb\talpha\tljpeg_exact\tx264_exact\n' > "$out/reference.tsv"
printf 'path\tstage\twire\tids\timage_terms\tmotion_terms\tbgra_sse\twrong_channels\tvalues\n' > "$out/cuts.tsv"
"$ff" -version > "$out/ffmpeg.txt"
work=$(mktemp -d "$out/scratch.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
# Force one output per original display. Hold times and loop data belong
# to the common side information for these reference elementary streams.
: > "$work/metrics.tsv"
while IFS="$tab" read -r file status w h n rest; do
  if [ "$file" = path ]; then continue; fi
  if [ "$status" != ok ]; then echo "$file failed field replay" >&2; exit 1; fi
  tape="$out/$file.u16.zst"
  "$motion" replay "$vocab" "$tape" full > "$work/in"
  "$motion" cuts "$vocab" "$tape" "$work/in" "$file" >> "$out/cuts.tsv"
  encode() {
    "$ff" -loglevel error -nostdin -y -f rawvideo -pix_fmt bgra -s "${w}x$h" -r 25 -i "$work/in" \
        -an -fps_mode passthrough -threads 1 "$@"
  }
  decode() { "$ff" -loglevel error -nostdin -y -threads 1 -f "$1" -i "$2" -fps_mode passthrough -pix_fmt "$3" -f rawvideo "$4"; }
  size() { wc -c < "$1" | tr -d ' '; }
  encode -c:v libx264rgb -pix_fmt bgr24 -preset medium -qp 0 -f h264 "$work/rgb"
  decode h264 "$work/rgb" bgra "$work/rgb.bgra"
  alpha=0
  channels=bgr24
  if cmp -s "$work/in" "$work/rgb.bgra"; then
    xx=1
  else
    channels=bgra
    encode -vf alphaextract -pix_fmt gray -c:v libx264 -preset medium -qp 0 -f h264 "$work/alpha"
    alpha=$(size "$work/alpha")
    "$ff" -loglevel error -nostdin -y -threads 1 -f h264 -i "$work/rgb" -threads 1 -f h264 -i "$work/alpha" \
      -filter_complex '[0:v]format=bgra[c];[1:v]format=gray[a];[c][a]alphamerge' \
      -fps_mode passthrough -pix_fmt bgra -f rawvideo "$work/bgra"
    if cmp -s "$work/in" "$work/bgra"; then xx=1;else xx=0;fi
  fi
  encode -c:v ljpeg -pix_fmt "$channels" -f image2pipe "$work/ljpg"
  decode mjpeg "$work/ljpg" bgra "$work/ljpg.bgra"
  if cmp -s "$work/in" "$work/ljpg.bgra"; then lx=1;else lx=0;fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$file" "$(size "$work/ljpg")" "$(size "$work/rgb")" "$alpha" "$lx" "$xx" >> "$work/metrics.tsv"
done < "$out/motion.tsv"
awk -F "$tab" 'BEGIN{OFS="\t"}
  NR==FNR { j[$1]=$2; x[$1]=$3; a[$1]=$4; je[$1]=$5; xe[$1]=$6; next }
  $1 in j { print $1,$3,$4,$5,$24,$14,$17,j[$1],x[$1],a[$1],je[$1],xe[$1] }
' "$work/metrics.tsv" "$out/motion.tsv" >> "$out/reference.tsv"
