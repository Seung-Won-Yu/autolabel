"""사진 — 업로드·연결·목록·상태와 저장된 라벨."""
import io
import json
import math
from contextlib import closing
from pathlib import Path

from PIL import Image
from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import FileResponse

from server import importer, review, train, video
from server.db import get_db, row_to_dict
from server.storage import DATA_DIR, image_path
from server.validation import valid_status

router = APIRouter()


@router.post("/api/projects/{pid}/images")
async def upload_images(pid: int, files: list[UploadFile]):
    conn = get_db()
    if not conn.execute("SELECT id FROM projects WHERE id=?", (pid,)).fetchone():
        conn.close()
        raise HTTPException(404, "프로젝트 없음")
    saved, failed = [], []
    pdir = DATA_DIR / str(pid)
    pdir.mkdir(exist_ok=True)
    try:
        for f in files:
            data = await f.read()
            # 경로 구분자가 든 파일명은 저장 경로를 의도 밖으로 끌고 간다
            # (없는 디렉터리로 배치 전체 실패 + 고아 파일) — basename만 쓴다
            fname = Path(f.filename or "").name or "upload"
            iid = None
            try:
                im = Image.open(io.BytesIO(data))
                w, h = im.size
                cur = conn.execute(
                    "INSERT INTO images (project_id, file_name, width, height) VALUES (?,?,?,?)",
                    (pid, fname, w, h))
                iid = cur.lastrowid
                # 파일명 충돌 회피 — id 프리픽스 저장
                (pdir / f"{iid}_{fname}").write_bytes(data)
                saved.append(iid)
            except Exception:
                # 조용히 스킵하면 프론트가 전량 성공으로 보고한다 — 목록으로 알린다
                if iid is not None:
                    conn.execute("DELETE FROM images WHERE id=?", (iid,))
                failed.append(fname)
        conn.commit()
    finally:
        conn.close()
    return {"saved": saved, "failed": failed}


@router.post("/api/projects/{pid}/video")
async def upload_video(pid: int, file: UploadFile, stride: int = 5,
                       max_frames: int = video.MAX_FRAMES_DEFAULT):
    """비디오 업로드 → 프레임 추출 + SAM 3 전파 트래킹 (백그라운드).

    프레임은 일반 이미지로 등록되어 리뷰·학습·익스포트 레인을 그대로 탄다.
    """
    conn = get_db()
    proj = conn.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    conn.close()
    if not proj:
        raise HTTPException(404, "프로젝트 없음")
    ontology = json.loads(proj["ontology"])
    if not ontology:
        raise HTTPException(400, "클래스를 먼저 정의하세요 — 트래킹 프롬프트로 씁니다")
    fname = Path(file.filename or "").name or "video.mp4"
    pdir = DATA_DIR / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    dst = pdir / f"src_{fname}"
    # 통째로 read()하면 영상 크기만큼 RAM 스파이크 + 이벤트 루프 블로킹 —
    # 1MB 청크 스트리밍 복사
    with dst.open("wb") as out:
        while chunk := await file.read(1 << 20):
            out.write(chunk)
    return video.start(pid, dst, ontology, DATA_DIR, stride=stride, max_frames=max_frames)


@router.get("/api/projects/{pid}/video/status")
def video_status(pid: int):
    return video.job_status(pid)


@router.get("/api/projects/{pid}/images")
def list_images(pid: int, status: str | None = None):
    conn = get_db()
    # 상관 서브쿼리 3개는 이미지마다 annotations를 3번 훑는다 — 집계 조인
    # 1패스로. (목록은 프로젝트 열기·배치 후마다 도는 핫패스)
    q = ("SELECT i.*, COALESCE(s.ann_count, 0) AS ann_count, s.min_conf, "
         "COALESCE(s.vlm_flags, 0) AS vlm_flags "
         "FROM images i LEFT JOIN ("
         "  SELECT image_id, COUNT(*) AS ann_count, MIN(confidence) AS min_conf, "
         "  SUM(json_extract(meta, '$.vlm.verdict') IN ('fail','unsure')) AS vlm_flags "
         "  FROM annotations GROUP BY image_id"
         ") s ON s.image_id = i.id WHERE i.project_id=?")
    args: list = [pid]
    if status:
        q += " AND i.status=?"
        args.append(status)
    rows = [row_to_dict(r) for r in conn.execute(q + " ORDER BY i.id", args)]
    conn.close()
    return rows


@router.get("/api/images/{iid}/file")
def image_file(iid: int):
    return FileResponse(image_path(iid))


THUMB_DIR = DATA_DIR.parent / "thumbs"

THUMB_MAX = 128  # 목록 썸네일은 44px로 표시 — 레티나 여유까지 이 정도면 충분


@router.get("/api/images/{iid}/thumb")
def image_thumb(iid: int, size: int = 96):
    """목록용 축소 이미지. 디스크에 캐시한다.

    예전엔 목록이 원본을 그대로 받아 44x44로 줄여 그렸다. signature 143장은
    스크롤 한 번에 9.3MB, 2MB 사진 1만 장이면 20GB를 썸네일 표시에만 쓴다.
    """
    size = max(32, min(size, THUMB_MAX))
    src = image_path(iid)
    if not src.exists():
        raise HTTPException(404, "원본 이미지 없음")
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    out = THUMB_DIR / f"{iid}_{size}.jpg"
    # 원본이 바뀌면(재임포트 등) 다시 만든다
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        im = Image.open(src)
        im.draft("RGB", (size * 2, size * 2))  # JPEG는 디코딩부터 축소해 훨씬 빠르다
        im = im.convert("RGB")
        im.thumbnail((size, size))
        im.save(out, "JPEG", quality=72)
    return FileResponse(out, media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})


@router.get("/api/images/{iid}/review")
def image_review(iid: int):
    return review.read(iid)


@router.put("/api/images/{iid}/status")
def set_image_status(iid: int, body: dict):
    status = valid_status(body.get("status"))
    measured = body.get("review") is not None
    if measured and status not in ("approved", "rejected"):
        raise HTTPException(400, "승인·거부 시에만 검수를 완료합니다")
    with closing(get_db()) as conn, conn:
        row = conn.execute("UPDATE images SET status=?,review_source=? WHERE id=? "
                           "RETURNING project_id", (status, "manual" if measured else None, iid)).fetchone()
        if not row:
            raise HTTPException(404, "이미지 없음")
        if measured:
            annotations = [row_to_dict(a) for a in conn.execute(
                "SELECT * FROM annotations WHERE image_id=? ORDER BY id", (iid,))]
            review.save(conn, iid, body["review"], annotations)
            conn.execute("UPDATE image_reviews SET completed_at=strftime('%Y-%m-%d %H:%M:%f','now') "
                         "WHERE image_id=?", (iid,))
        else:
            conn.execute("UPDATE image_reviews SET completed_at=NULL WHERE image_id=?", (iid,))
        exemplar = review.reference(conn, iid) if measured and status == "approved" else None
    # 승인 누적 시 자동 파인튜닝 트리거 (조건 미달이면 no-op)
    trained = None
    if status == "approved" and row:
        trained = train.maybe_start_training(row["project_id"], debounce=True)
    return {"ok": True, "train": trained, "exemplar": exemplar}


@router.post("/api/images/bulk-status")
def bulk_status(body: dict):
    """선택한 이미지들의 상태를 한 번에 변경."""
    ids = body.get("image_ids")
    status = valid_status(body.get("status"))
    if not isinstance(ids, list) or not ids or not all(isinstance(i, int) for i in ids):
        raise HTTPException(400, "image_ids는 하나 이상의 정수 배열이어야 합니다")
    ids = list(dict.fromkeys(ids))
    conn = get_db()
    marks = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT id, project_id FROM images WHERE id IN ({marks})", ids).fetchall()
    if len(rows) != len(ids) or len({r["project_id"] for r in rows}) != 1:
        conn.close()
        raise HTTPException(400, "이미지는 모두 존재하며 같은 프로젝트 소속이어야 합니다")
    conn.executemany("UPDATE images SET status=?,review_source='bulk' WHERE id=?",
                     [(status, i) for i in ids])
    conn.commit()
    pid = rows[0]["project_id"]
    conn.close()
    trained = None
    if status == "approved":
        trained = train.maybe_start_training(pid, debounce=True)
    return {"ok": True, "count": len(ids), "train": trained}


@router.delete("/api/images/{iid}")
def delete_image(iid: int):
    conn = get_db()
    row = conn.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404)
    linked = bool(row["src_path"]) if "src_path" in row.keys() else False
    conn.execute("DELETE FROM foundation_candidates WHERE image_id=?", (iid,))
    conn.execute("DELETE FROM foundation_audits WHERE image_id=?", (iid,))
    conn.execute("DELETE FROM annotations WHERE image_id=?", (iid,))
    conn.execute("DELETE FROM images WHERE id=?", (iid,))
    conn.commit()
    conn.close()
    # 연결 임포트 이미지의 실제 파일은 사용자의 원본 데이터셋이다 — 프로젝트에서만
    # 빼고 디스크는 절대 건드리지 않는다. 지우는 건 우리가 만든 업로드 복사본뿐.
    if not linked:
        (DATA_DIR / str(row["project_id"]) / f"{row['id']}_{row['file_name']}").unlink(
            missing_ok=True)
    return {"ok": True}


@router.get("/api/images/{iid}/annotations")
def get_annotations(iid: int):
    conn = get_db()
    rows = [row_to_dict(r) for r in conn.execute(
        "SELECT * FROM annotations WHERE image_id=? ORDER BY id", (iid,))]
    conn.close()
    return rows


@router.put("/api/images/{iid}/annotations")
def replace_annotations(iid: int, body: dict):
    """이미지의 어노테이션 스냅샷 저장. 기존 행 id는 가능한 한 유지한다.

    DELETE+INSERT 전체 교체는 저장할 때마다 id를 바꾼다. 프론트가 이전 id를
    들고 한 번 더 저장하면, 백그라운드 VLM이 새 행에 기록한 판정이 다음 저장에서
    유실된다. 기존 행은 UPDATE하고 새 행만 INSERT한 뒤 빠진 행만 삭제한다.
    """
    conn = get_db()
    image = conn.execute("SELECT id FROM images WHERE id=?", (iid,)).fetchone()
    if not image:
        conn.close()
        raise HTTPException(404, "이미지 없음")
    incoming = body.get("annotations")
    if not isinstance(incoming, list):
        conn.close()
        raise HTTPException(400, "annotations는 배열이어야 합니다")

    existing = {r["id"]: row_to_dict(r) for r in conn.execute(
        "SELECT * FROM annotations WHERE image_id=?", (iid,))}
    # 부모가 스냅샷에서 빠졌는데 자식만 남으면 dangling FK가 된다. 현재 UI는
    # 새 계층 링크를 만들지 않으므로, 같은 이미지에서 함께 유지되는 기존 id만 허용.
    incoming_ids = {a.get("id") for a in incoming
                    if isinstance(a, dict) and a.get("id") in existing}
    saved_ids = []
    try:
        for a in incoming:
            if not isinstance(a, dict):
                raise HTTPException(400, "각 annotation은 객체여야 합니다")
            bbox = a.get("bbox")
            if (not isinstance(bbox, list) or len(bbox) != 4
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bbox)
                    or bbox[2] <= 0 or bbox[3] <= 0):
                raise HTTPException(400, "bbox는 숫자 4개의 배열이어야 합니다")
            if not isinstance(a.get("class_name"), str) or not a["class_name"].strip():
                raise HTTPException(400, "class_name은 비어 있을 수 없습니다")

            old = existing.get(a.get("id"))
            if a.get("meta") is not None and not isinstance(a["meta"], dict):
                raise HTTPException(400, "meta는 객체여야 합니다")
            meta = dict(a.get("meta") or {})
            identity = [bbox, a["class_name"]]
            # 화면을 연 뒤 VLM 판정이 도착한 경우 클라이언트 사본에는 vlm이 없다.
            # 같은 객체 스냅샷일 때만 현재 DB 판정을 병합하고, 박스/클래스가
            # 바뀌었으면 낡은 판정은 즉시 제거한다.
            old_vlm = (old.get("meta") or {}).get("vlm") if old else None
            sent_vlm = meta.get("vlm") if isinstance(meta.get("vlm"), dict) else None
            if sent_vlm and sent_vlm.get("box") is not None and sent_vlm.get("box") != identity:
                meta.pop("vlm", None)
            elif not sent_vlm and old_vlm and old_vlm.get("box") == identity:
                meta["vlm"] = old_vlm

            parent_id = a.get("parent_annotation_id")
            if parent_id not in incoming_ids:
                parent_id = None
            values = (
                a["class_name"].strip(), json.dumps(bbox),
                json.dumps(a.get("segmentation")) if a.get("segmentation") else None,
                a.get("confidence"), parent_id, a.get("source", "human"),
            )
            meta_json = json.dumps(meta, ensure_ascii=False)
            if old:
                same_identity = [old["bbox"], old["class_name"]] == identity
                if not sent_vlm and same_identity:
                    # SELECT 이후 UPDATE 직전에 VLM 스레드가 판정을 기록해도 같은
                    # SQL 문 안에서 현재 meta.vlm을 다시 병합한다. Python에서 읽은
                    # old_vlm만 쓰면 이 짧은 경합 창에서 유료 판정이 유실된다.
                    conn.execute(
                        "UPDATE annotations SET class_name=?, bbox=?, segmentation=?, "
                        "confidence=?, parent_annotation_id=?, source=?, "
                        "meta=CASE WHEN json_type(meta, '$.vlm') IS NOT NULL "
                        "THEN json_set(?, '$.vlm', json_extract(meta, '$.vlm')) ELSE ? END "
                        "WHERE id=? AND image_id=?",
                        (*values, meta_json, meta_json, old["id"], iid))
                else:
                    conn.execute(
                        "UPDATE annotations SET class_name=?, bbox=?, segmentation=?, "
                        "confidence=?, parent_annotation_id=?, source=?, meta=? "
                        "WHERE id=? AND image_id=?",
                        (*values, meta_json, old["id"], iid))
                saved_ids.append(old["id"])
            else:
                cur = conn.execute(
                    "INSERT INTO annotations (image_id, class_name, bbox, segmentation, "
                    "confidence, parent_annotation_id, source, meta) VALUES (?,?,?,?,?,?,?,?)",
                    (iid, *values, meta_json))
                saved_ids.append(cur.lastrowid)
            if "review" in body:
                key = a.get("review_key") or f"db-{saved_ids[-1]}"
                if not isinstance(key, str):
                    raise HTTPException(400, "잘못된 검수 박스 식별자")
                conn.execute("UPDATE annotations SET review_key=? WHERE id=?", (key, saved_ids[-1]))

        removed = set(existing) - set(saved_ids)
        if removed:
            marks = ",".join("?" * len(removed))
            conn.execute(f"DELETE FROM annotations WHERE id IN ({marks})", tuple(removed))
        rows = []
        for aid in saved_ids:
            rows.append(row_to_dict(conn.execute(
                "SELECT * FROM annotations WHERE id=?", (aid,)).fetchone()))
        if "review" in body:
            review.save(conn, iid, body["review"], rows)
        else:
            conn.execute("DELETE FROM image_reviews WHERE image_id=?", (iid,))
        conn.commit()
        return {"ok": True, "annotations": rows}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@router.post("/api/import/preview")
def import_preview(body: dict):
    """폴더 경로만 주면 이미지 수·라벨 형식·클래스를 미리 알려준다."""
    if not body.get("images_dir"):
        raise HTTPException(400, "images_dir 필수")
    return importer.preview(body["images_dir"], body.get("labels_dir"), body.get("coco_json"))


@router.post("/api/projects/{pid}/import")
def import_dataset(pid: int, body: dict):
    """복사 없이 폴더를 연결하고 기존 라벨을 가져온다 (대용량 데이터셋용)."""
    if not body.get("images_dir"):
        raise HTTPException(400, "images_dir 필수")
    return importer.start_import(pid, body)


@router.get("/api/projects/{pid}/import/status")
def import_status(pid: int):
    return importer.job_status(pid)  # jobs가 메모리→디스크 폴백을 이미 담당
