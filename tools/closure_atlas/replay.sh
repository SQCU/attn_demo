#!/bin/sh
# Run on the media worker from the repository root. Pass a scene number,
# an output directory and optionally an atlas directory containing input.jpg
# and input.mp4. In the last case no scene renderer is built or invoked.
set -eu
n=$1
mkdir -p "$2/pub" "$2/decoded"
out=$(cd "$2" && pwd)
ff=$FFMPEG
if [ "$#" -ge 3 ]; then
    source_movie=$3/input.mp4
    set -- --still "$3/input.jpg"
else
    sh tools/closure_atlas/build.sh "$out/scene"
    "$out/scene" "$n" 0 144 "$out/input.rgb" "$out/input.s16"
    source_movie=$out/input.mp4
    "$ff" -v error -nostdin -y -f rawvideo -pixel_format rgb24 -video_size 512x320 \
        -framerate 50 -i "$out/input.rgb" -f s16le -ar 48000 -ac 2 -i "$out/input.s16" \
        -map 0:v -map 1:a -threads:v 6 -c:v libx264rgb -crf 0 -preset fast \
        -pix_fmt rgb24 -c:a alac -movflags faststart "$source_movie"
    set --
fi
"$ff" -v error -nostdin -y -i "$source_movie" \
    -map 0:v -pix_fmt rgb24 -f rawvideo "$out/recovered.rgb" \
    -map 0:a -f s16le "$out/recovered.s16"
"$PY" -m tools.closure_atlas.encode "$n" "$out/recovered.rgb" "$out/recovered.s16" \
    "$out/pub" --availability "${AVAILABILITY:-aot}" "$@" > "$out/encode.log"
tail -1 "$out/encode.log"
d=$out/decoded
for key in full a b both; do
    "$PY" -m tools.closure_atlas.decode "$out/pub/$key.u16" "$d/$key" > "$d/$key.jpeg.log"
    head -1 "$d/$key.jpeg.log"
done
for key in full a b; do
    "$PY" -m tools.closure_atlas.decode "$out/pub/$key.u16.gz" "$d/$key" > "$d/$key.log"
    tail -1 "$d/$key.log"
done
if [ "${AVAILABILITY:-aot}" != aot ]; then
    "$PY" -m tools.closure_atlas.first "$out"
fi
sh tools/closure_atlas/players.sh "$d" > "$out/players.log"
if [ "$#" -gt 0 ]; then
    set -- --from-container
fi
"$PY" -m tools.closure_atlas.measure "$n" "$out" "$@"
"$PY" -m tools.closure_atlas.relations "$n" "$out"
"$PY" -m tools.closure_atlas.plates "$d" --scene "$n"
