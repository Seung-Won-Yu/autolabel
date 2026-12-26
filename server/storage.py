"""업로드 원본과 모델 파일의 위치 — 디스크 경로는 여기서만 정한다."""
import os
from pathlib import Path

from fastapi import HTTPException

from server.db import get_db

DATA_ROOT = Path(os.environ.get("AUTOLABEL_DATA")
                 or Path(__file__).parent.parent / "data")
DATA_DIR = DATA_ROOT / "uploads"
MODELS_DIR = DATA_ROOT / "models"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def row_image_path(row) -> Path:
    """이미지 행 하나의 실제 디스크 경로.

    연결 임포트된 이미지는 복사본이 없고 src_path에 원본 경로만 있다.
    업로드 경로만 보면 조용히 건너뛰게 되므로(익스포트·학습 사고) 항상 이걸 쓴다.
    """
    src = row["src_path"] if "src_path" in row.keys() else None
    if src:
        return Path(src)
    return DATA_DIR / str(row["project_id"]) / f"{row['id']}_{row['file_name']}"


def image_path(iid: int) -> Path:
    conn = get_db()
    row = conn.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404)
    return row_image_path(row)
