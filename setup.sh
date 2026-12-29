#!/usr/bin/env bash
# 최초 1회 셋업: 가상환경 + 의존성 + SAM 가중치 + 브라우저 디코더
set -euo pipefail
cd "$(dirname "$0")"

echo "[1/4] Python 가상환경"
if command -v uv >/dev/null; then
  uv venv --python 3.11 2>/dev/null || true
  uv pip install -r requirements.txt
else
  # 맥에 기본으로 있는 python3(3.9)로 만들면 서버가 켜지지 않는다
  PY=$(command -v python3.11 || command -v python3 || true)
  if [ -z "$PY" ] || ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    echo "Python 3.11이 필요합니다. brew install python@3.11 뒤에 다시 실행하세요." >&2
    exit 1
  fi
  "$PY" -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi

echo "[2/4] SAM ViT-L 인코더 (1.2GB — 최초 1회)"
mkdir -p models
if [ ! -f models/sam_vit_l_0b3195.pth ]; then
  # 받다가 끊기면 .part만 남고, 다시 실행하면 이어서 받는다
  curl -fL -C - -o models/sam_vit_l_0b3195.pth.part \
    https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth
  mv models/sam_vit_l_0b3195.pth.part models/sam_vit_l_0b3195.pth
fi

echo "[3/4] 브라우저 SAM 디코더"
mkdir -p webapp/public
[ -f webapp/public/sam_decoder.onnx ] || cp release/sam_decoder_vit_l.onnx webapp/public/sam_decoder.onnx

echo "[4/4] 프론트 의존성"
cd webapp && npm install --silent

echo "✅ 셋업 완료 — ./start.sh 로 실행"
