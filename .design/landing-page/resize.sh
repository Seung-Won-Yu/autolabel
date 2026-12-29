#!/usr/bin/env bash
# 소개 페이지가 화면 크기에 맞춰 골라 받는 축소본을 다시 만든다 (cwebp 필요).
# workspace.png나 예시 사진을 바꾼 뒤 실행한다.
set -euo pipefail
cd "$(dirname "$0")/../../docs"

for w in 720 1080 1440; do
  cwebp -quiet -q 92 -sharp_yuv -m 6 -resize "$w" 0 workspace.png -o "workspace-$w.webp"
done
for name in fetch street cafe; do
  cwebp -quiet -q 84 -sharp_yuv -m 6 -resize 1080 0 "$name.webp" -o "$name-1080.webp"
done
