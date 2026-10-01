#!/bin/bash
# Explicit coarse demonstration supports, alongside the existing native stills.
# Acquire real audio and motion at the exact uniformly sampled still anchors.
set -euo pipefail
manifest=$1
media_root=$2
destination=$3
mkdir -p "$destination"
cp "$manifest" "$destination/still_source_manifest.json"
jq -r '.members[] | [.ordinal, .provenance.media_name, .provenance.decoded_pts_seconds] | @tsv' "$manifest" |
while IFS=$'\t' read -r ordinal media timestamp; do
  ffmpeg -nostdin -hide_banner -loglevel error -threads 2 -ss "$timestamp" -i "$media_root/$media" \
    -map 0:v:0 -vf 'fps=12,scale=96:54:flags=area' -frames:v 8 -pix_fmt rgb24 \
    -f rawvideo -y "$destination/motion_$ordinal.rgb24"
  ffmpeg -nostdin -hide_banner -loglevel error -threads 2 -ss "$timestamp" -i "$media_root/$media" \
    -map 0:a:0 -t 0.256 -ar 32000 -ac 2 -f f32le -y "$destination/audio_$ordinal.f32"
done
