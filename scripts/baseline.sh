#!/usr/bin/env bash
# Single-thread reference encoders on the Xiph test clips in media/.
# Usage: scripts/baseline.sh [clip.y4m ...]   (default: media/*.y4m)
# Prints a markdown table: encoder, preset, encode fps, kbit/s at 30 fps, PSNR-Y.
set -euo pipefail
cd "$(dirname "$0")/.."
clips=("$@"); [ ${#clips[@]} -eq 0 ] && clips=(media/*.y4m)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

encoders=(
  "x264|ultrafast|-c:v libx264 -preset ultrafast -tune zerolatency -crf 23 -threads 1"
  "x264|veryfast|-c:v libx264 -preset veryfast -tune zerolatency -crf 23 -threads 1"
  "x264|medium|-c:v libx264 -preset medium -tune zerolatency -crf 23 -threads 1"
  "x265|ultrafast|-c:v libx265 -preset ultrafast -tune zerolatency -crf 28 -x265-params pools=1:frame-threads=1:log-level=error"
)

echo "| clip | encoder | preset | fps (1 thread) | kbit/s @30fps | PSNR-Y dB |"
echo "|---|---|---|---:|---:|---:|"
for clip in "${clips[@]}"; do
  size=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "$clip")
  # Compare decoded frames as raw YUV, index by index (container timestamps
  # can otherwise make the psnr filter pair up the wrong frames).
  ffmpeg -hide_banner -loglevel error -y -i "$clip" -f rawvideo -pix_fmt yuv420p "$tmp/src.yuv"
  frames=$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$clip")
  for e in "${encoders[@]}"; do
    IFS='|' read -r name preset args <<<"$e"
    out="$tmp/out.mkv"
    t0=$(date +%s.%N)
    # shellcheck disable=SC2086
    ffmpeg -hide_banner -loglevel error -y -threads 1 -i "$clip" $args -an "$out"
    t1=$(date +%s.%N)
    bytes=$(ffprobe -v error -select_streams v:0 -show_entries packet=size -of csv=p=0 "$out" | awk '{s+=$1} END {print s}')
    ffmpeg -hide_banner -loglevel error -y -i "$out" -f rawvideo -pix_fmt yuv420p "$tmp/dec.yuv"
    raw=(-f rawvideo -s "$size" -pix_fmt yuv420p)
    psnr=$(ffmpeg -hide_banner "${raw[@]}" -i "$tmp/dec.yuv" "${raw[@]}" -i "$tmp/src.yuv" -lavfi psnr -f null - 2>&1 | sed -n 's/.* y:\([0-9.]*\).*/\1/p' | tail -1)
    fps=$(echo "$frames / ($t1 - $t0)" | bc -l)
    kbps=$(echo "$bytes * 8 * 30 / $frames / 1000" | bc -l)
    printf "| %s | %s | %s | %.0f | %.0f | %.2f |\n" "$(basename "$clip" .y4m)" "$name" "$preset" "$fps" "$kbps" "$psnr"
  done
done
