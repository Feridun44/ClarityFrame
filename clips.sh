#!/bin/bash
set -euo pipefail
cd "$1"
ffmpeg -n -v error -i finalrun/v14.mp4 -i finalrun/on.mp4 -i finalrun/cnn.mp4 -filter_complex '[0:v]transpose=2,crop=640:1080[a];[1:v]transpose=2,crop=640:1080[b];[2:v]transpose=2,crop=640:1080[c];[a][b][c]hstack=inputs=3[v]' -map '[v]' -map 0:a -c:v libx264 -crf 13 -preset veryfast -c:a copy -movflags +faststart "$2/V15-Karsilastirma.mp4"
ffmpeg -n -v error -i "$2/V15-Karsilastirma.mp4" -vf "select='eq(n,173)+eq(n,441)+eq(n,476)',crop=1920:320,scale=1440:240,tile=1x3" -frames:v 1 "$2/V15-Detay.png"
ffmpeg -n -v error -ss 14.1 -i "$2/V15-Karsilastirma.mp4" -vf 'setpts=4*(PTS-STARTPTS),fps=30' -an -c:v libx264 -crf 13 -preset veryfast "$2/V15-Test-Yavas.mp4"
