"""프로젝트 — 생성·설정·삭제와 검수 요약."""
import json
import shutil
from contextlib import closing
from pathlib import Path

from fastapi import APIRouter, HTTPException

from server import dinov3, ml, review, vlm
from server.db import get_db, row_to_dict
from server.storage import DATA_DIR

router = APIRouter()


@router.post("/api/projects")
def create_project(body: dict):
    conn = get_db()
    cur = conn.execute(
        "INSERT INTO projects (name, ontology) VALUES (?, ?)",
        (body["name"], json.dumps(body.get("ontology", []))))
    conn.commit()
    pid = cur.lastrowid
    row = conn.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    conn.close()
    return row_to_dict(row)


@router.get("/api/capabilities")
def capabilities():
    """설치된 모델 역량 — UI가 SAM 3 유무 등을 안내하는 데 쓴다."""
    return {
        "sam3": ml.sam3_available(),
        "sam3_hint": "models/sam3.pt 를 두면 텍스트 검출이 SAM 3로 승급됩니다 "
                     "(huggingface.co/facebook/sam3 접근 승인 후 다운로드)",
        "sam_encoder": not ml.NO_MODELS and Path(ml.SAM_CKPT).exists(),
        "visual_transfer": ml.transfer_available(),
        "dinov3_transfer": dinov3.available(),
        "device": ml.DEVICE,
        "models_disabled": ml.NO_MODELS,
        # 문맥 심판(rubric 기반 박스 판정)에 쓸 VLM 제공자 — 없으면 null
        "vlm": vlm.provider(),
        "vlm_hint": vlm.PROVIDER_HINT,
    }


@router.get("/api/projects")
def list_projects():
    conn = get_db()
    rows = [row_to_dict(r) for r in conn.execute(
        "SELECT p.*, (SELECT COUNT(*) FROM images i WHERE i.project_id=p.id) AS image_count, "
        "(SELECT COUNT(*) FROM images i WHERE i.project_id=p.id AND i.status='approved') "
        "AS approved_count FROM projects p ORDER BY p.id DESC")]
    conn.close()
    return rows


@router.put("/api/projects/{pid}/rubric")
def update_rubric(pid: int, body: dict):
    """VLM 문맥 심판의 판정 기준 문서 저장."""
    conn = get_db()
    cur = conn.execute("UPDATE projects SET rubric=? WHERE id=?",
                       (body.get("rubric", ""), pid))
    conn.commit()
    conn.close()
    if cur.rowcount == 0:
        raise HTTPException(404, "프로젝트 없음")
    return {"ok": True}


@router.put("/api/projects/{pid}/ontology")
def update_ontology(pid: int, body: dict):
    conn = get_db()
    cur = conn.execute("UPDATE projects SET ontology=? WHERE id=?",
                       (json.dumps(body["ontology"]), pid))
    conn.commit()
    conn.close()
    if cur.rowcount == 0:
        raise HTTPException(404, "프로젝트 없음")
    return {"ok": True}


@router.get("/api/projects/{pid}")
def get_project(pid: int):
    conn = get_db()
    row = conn.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404)
    return row_to_dict(row)


@router.put("/api/projects/{pid}/auto-train")
def auto_train(pid: int, body: dict):
    enabled = body.get("enabled")
    if not isinstance(enabled, bool):
        raise HTTPException(400, "enabled는 참/거짓이어야 합니다")
    with closing(get_db()) as conn, conn:
        if not conn.execute("UPDATE projects SET auto_train=? WHERE id=?", (enabled, pid)).rowcount:
            raise HTTPException(404, "프로젝트 없음")
    return {"enabled": enabled}


@router.get("/api/projects/{pid}/review-summary")
def review_summary(pid: int):
    return review.summary(pid)


@router.get("/api/projects/{pid}/review-comparison")
def review_comparison(pid: int):
    return review.comparison(pid)


@router.delete("/api/projects/{pid}")
def delete_project(pid: int):
    conn = get_db()
    conn.execute("DELETE FROM foundation_candidates WHERE project_id=?", (pid,))
    conn.execute("DELETE FROM foundation_audits WHERE project_id=?", (pid,))
    conn.execute(
        "DELETE FROM annotations WHERE image_id IN (SELECT id FROM images WHERE project_id=?)",
        (pid,))
    conn.execute("DELETE FROM images WHERE project_id=?", (pid,))
    conn.execute("DELETE FROM models WHERE project_id=?", (pid,))
    conn.execute("DELETE FROM projects WHERE id=?", (pid,))
    conn.commit()
    conn.close()
    shutil.rmtree(DATA_DIR / str(pid), ignore_errors=True)
    return {"ok": True}
