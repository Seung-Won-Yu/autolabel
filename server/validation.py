"""여러 화면에서 함께 쓰는 요청 검증."""
from fastapi import HTTPException

IMAGE_STATUSES = {"unlabeled", "prelabeled", "approved", "rejected"}


def valid_status(value) -> str:
    if not isinstance(value, str) or value not in IMAGE_STATUSES:
        raise HTTPException(400, f"status는 {', '.join(sorted(IMAGE_STATUSES))} 중 하나여야 합니다")
    return value


def scoped_image_ids(conn, pid: int, raw) -> list[int]:
    """클라이언트가 넘긴 이미지 id가 전부 해당 프로젝트 소속인지 확인한다."""
    if not isinstance(raw, list) or not raw or not all(isinstance(i, int) for i in raw):
        raise HTTPException(400, "image_ids는 하나 이상의 정수 배열이어야 합니다")
    ids = list(dict.fromkeys(raw))
    marks = ",".join("?" * len(ids))
    found = {r["id"] for r in conn.execute(
        f"SELECT id FROM images WHERE project_id=? AND id IN ({marks})", (pid, *ids))}
    if found != set(ids):
        raise HTTPException(400, "다른 프로젝트 또는 존재하지 않는 image_id가 포함됐습니다")
    return ids
