#!/usr/bin/env bash
# 원커맨드 실행: 백엔드 + 프론트 동시 기동, 종료는 Ctrl+C 한 번
set -euo pipefail
cd "$(dirname "$0")"

# 포트를 다른 프로그램이 쓰고 있으면 엉뚱한 화면이 열리므로 먼저 멈춘다
for port in 8899 5173; do
  if lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1; then
    echo "$port번 포트를 다른 프로그램이 쓰고 있습니다. 그 프로그램을 끄고 다시 실행하세요." >&2
    exit 1
  fi
done

.venv/bin/python -m uvicorn server.main:app --port 8899 &
BACK=$!
trap 'kill $BACK 2>/dev/null' EXIT

( sleep 2 && open http://localhost:5173 ) &
cd webapp && npm run dev
