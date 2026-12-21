#!/bin/sh
# Transcode the decoded fields, with no renderer, original or selection mask.
# RGB and stereo PCM are preserved separately for measurement before playback.
set -eu
cd "$1"
ff=${FFMPEG:-ffmpeg}
for key in full a b; do
    "$ff" -nostdin -v error -y -f rawvideo -pixel_format rgb24 -s 512x320 -framerate 50 -i "$key.rgb" \
        -f s16le -ar 48000 -ac 2 -i "$key.s16" \
        -map 0:v -map 1:a -vf 'scale=out_color_matrix=bt709,format=yuv420p' \
        -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
        -c:v libx264 -preset fast -crf 12 -g 12 -threads:v 4 -c:a aac -b:a 192k \
        -movflags +faststart "$key.mp4" \
        -map 0:v -map 1:a -c:v mpeg2video -pix_fmt yuv420p -q:v 2 -g 12 -threads:v 4 \
        -c:a mp2 -b:a 256k -f vob "$key.mpg" \
        -map 1:a -c:a pcm_s16le "$key.wav" \
        -map 0:v -vf "select=eq(n\,27)" -frames:v 1 -update 1 "$key.png"
    "$ff" -nostdin -v error -y -i "$key.mp4" -map 0:v -fps_mode passthrough \
        -f framemd5 "$key.frames" -map 0:a -f s16le "$key.preview.pcm"
    "$ff" -nostdin -v error -y -i "$key.mpg" -map 0:v -fps_mode passthrough \
        -pix_fmt rgb24 -f rawvideo "$key.mpg.rgb" -map 0:a -f s16le "$key.mpg.s16"
    printf "%s MP4 frames " "$key"
    grep -c '^0,' "$key.frames"
    wc -c "$key.preview.pcm" "$key.mpg.rgb" "$key.mpg.s16"
done
