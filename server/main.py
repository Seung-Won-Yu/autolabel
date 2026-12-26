"""오토라벨 도구 백엔드 — FastAPI 앱을 조립한다.

경로는 server/routes, 판단과 계산은 server의 각 모듈에 있다.
실행: .venv/bin/python -m uvicorn server.main:app --port 8899 --reload
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from server import jobs
from server.db import init_db
from server.routes import drafts, examples, exports, images, models, projects, quality

app = FastAPI(title="autolabel")
app.add_middleware(
    CORSMiddleware,
    # 파일 경로 임포트처럼 로컬 권한을 쓰는 API가 있다. 서버가 loopback에만
    # 떠도 CORS를 전부 열면 사용자가 방문한 외부 페이지가 localhost API를
    # 호출할 수 있으므로, 개발·E2E 포트를 포함한 로컬 origin만 허용한다.
    allow_origins=[],
    allow_origin_regex=r"^https?://(?:localhost|127\.0\.0\.1)(?::\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)
init_db()
# 이전 프로세스와 함께 죽은 인프로세스 잡을 interrupted로 정리한다.
# 안 하면 프론트가 사라진 기록을 "완료"로 읽어, 절반만 처리된 데이터를 두고
# 사용자에게 끝났다고 알린다.
jobs.sweep_stale()

for module in (projects, images, drafts, examples, models, quality, exports):
    app.include_router(module.router)

# ---------- 프론트 정적 서빙 (빌드 후) ----------

WEBAPP_DIST = Path(__file__).parent.parent / "webapp" / "dist"
if WEBAPP_DIST.exists():
    app.mount("/", StaticFiles(directory=WEBAPP_DIST, html=True), name="webapp")
