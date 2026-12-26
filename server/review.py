"""개별 검수의 기준 초안과 최종 상태. 모델 점수나 자동 승인을 사람 작업으로 세지 않는다."""
import json
from contextlib import closing
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field, ValidationError, field_validator

from server.db import get_db, row_to_dict
from server.feedback import Exposure
from server.ensemble import iou

TRANSFER_ENGINES = {"shape", "yoloe", "dinov3", "sam3_example"}


class Box(BaseModel):
    key: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,96}$")
    bbox: list[float] = Field(min_length=4, max_length=4)
    class_name: str = Field(min_length=1)
    source: str
    confidence: float | None = None
    engine: str | None = None
    profile: str | None = None
    model_id: int | None = None
    reference_id: int | None = None
    proposed_bbox: list[float] | None = None
    proposed_class: str | None = None

    model_config = {"allow_inf_nan": False}


class Negative(BaseModel):
    class_name: str = Field(min_length=1)
    bbox: list[float] = Field(min_length=4, max_length=4)
    model_config = {"allow_inf_nan": False}

    @field_validator("bbox")
    @classmethod
    def valid_box(cls, box):
        if min(box[:2]) < 0 or min(box[2:]) <= 0:
            raise ValueError("invalid negative box")
        return box


class Progress(BaseModel):
    initial: list[Box]
    active_ms: int = Field(ge=0, le=2**40, strict=True)
    wait_ms: int = Field(ge=0, le=2**40, strict=True)
    exemplar_key: str | None = None
    search_mode: Literal["off", "single", "auto", "shape", "shape_one", "dinov3", "adaptive", "feedback", "contrast", "mixed"] | None = None
    negatives: list[Negative] = Field(default_factory=list, max_length=32)
    exposure: Exposure | None = None


def _box(ann):
    meta = ann.get("meta") or {}
    return Box(key=ann.get("review_key") or f"db-{ann['id']}", bbox=ann["bbox"],
               class_name=ann["class_name"], source=ann["source"],
               confidence=ann.get("confidence"), engine=meta.get("engine"),
               profile=meta.get("profile"), model_id=meta.get("model_id"),
               reference_id=meta.get("reference_id"), proposed_bbox=meta.get("proposed_bbox"),
               proposed_class=meta.get("proposed_class"))


def _snapshot(boxes):
    return json.dumps([b.model_dump(exclude_none=True) for b in boxes], ensure_ascii=False)


def _eligible(box):
    if box.source != "human":
        return False
    if box.engine not in TRANSFER_ENGINES:
        return True
    return (box.proposed_bbox is not None
            and (box.proposed_bbox != box.bbox or box.proposed_class != box.class_name))


def save(conn, iid, progress, annotations):
    try:
        p = Progress.model_validate(progress)
        final = [_box(a) for a in annotations]
    except ValidationError as exc:
        raise HTTPException(400, "검수 기록 형식이 올바르지 않습니다") from exc
    before = {b.key: b for b in p.initial}
    after = {b.key: b for b in final}
    if len(before) != len(p.initial) or len(after) != len(final):
        raise HTTPException(400, "검수 박스 식별자가 중복됐습니다")
    shared = before.keys() & after.keys()
    moved = {k for k in shared if before[k].bbox != after[k].bbox}
    renamed = {k for k in shared if before[k].class_name != after[k].class_name}
    added = after.keys() - before.keys()
    # 수락만 한 제안을 다시 예시로 삼으면 잘못된 예측이 연쇄 전파된다.
    changed = added | moved | renamed
    eligible = [b.key for b in final if b.key in changed and _eligible(b)]
    key = p.exemplar_key if p.exemplar_key in eligible else next(iter(reversed(eligible)), None)
    conn.execute(
        """INSERT INTO image_reviews
           (image_id,initial,final,active_ms,wait_ms,added,removed,relabeled,resized,accepted,exemplar_key)
           VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(image_id) DO UPDATE SET
           initial=excluded.initial, final=excluded.final, active_ms=excluded.active_ms,
           wait_ms=excluded.wait_ms, added=excluded.added, removed=excluded.removed,
           relabeled=excluded.relabeled, resized=excluded.resized, accepted=excluded.accepted,
           exemplar_key=excluded.exemplar_key, completed_at=NULL""",
        (iid, _snapshot(p.initial), _snapshot(final), p.active_ms, p.wait_ms,
         len(added), len(before.keys() - after.keys()), len(renamed), len(moved),
         sum(after[k].engine in TRANSFER_ENGINES for k in changed), key))
    manual = sum(after[k].source == "human" and after[k].engine not in TRANSFER_ENGINES
                 for k in added)
    feedback = None
    if p.exposure and p.search_mode in ("adaptive", "feedback", "contrast"):
        used = [after[k] for k in changed if after[k].source == "human"
                and after[k].engine in TRANSFER_ENGINES]
        if len(used) <= p.exposure.shown:
            corrected = sum(_eligible(b) for b in used)
            feedback = json.dumps(dict(**p.exposure.model_dump(), kept=len(used)-corrected,
                                       corrected=corrected))
    negatives = [n for n in p.negatives if not any(
        b.class_name == n.class_name and iou(n.bbox, b.bbox) > 0 for b in final)]
    conn.execute("UPDATE image_reviews SET search_mode=?,manual_boxes=?,feedback=?,negatives=? WHERE image_id=?",
                 (p.search_mode, manual, feedback, _snapshot(negatives) if negatives else None, iid))


def comparison(pid):
    """이전 버전의 검색 방식 미상 기록과 거부한 사진은 비교하지 않는다."""
    with closing(get_db()) as conn:
        return [dict(r) for r in conn.execute(
            """SELECT search_mode, count(*) photos, sum(active_ms) active_ms, sum(wait_ms) wait_ms,
                      sum(manual_boxes) manual_boxes, sum(accepted) accepted,
                      sum(added+removed+relabeled+resized) edits
               FROM image_reviews r JOIN images i ON i.id=r.image_id
               WHERE i.project_id=? AND i.review_source='manual' AND i.status='approved'
                 AND completed_at IS NOT NULL AND search_mode IS NOT NULL
               GROUP BY search_mode ORDER BY search_mode""", (pid,))]


def read(iid):
    with closing(get_db()) as conn:
        row = conn.execute("SELECT * FROM image_reviews WHERE image_id=?", (iid,)).fetchone()
        if not row:
            return None
        result = dict(row)
        result["negatives"] = json.loads(result["negatives"] or "[]")
        if result.pop("feedback", None):
            result["exposure"] = Exposure.model_validate_json(row["feedback"]).model_dump()
        for key in ("initial", "final"):
            result[key] = json.loads(result[key])
        return result


def summary(pid):
    with closing(get_db()) as conn:
        return dict(conn.execute(
            """SELECT count(*) reviewed, COALESCE(sum(i.status='approved'),0) approved,
               COALESCE(sum(active_ms),0) active_ms, COALESCE(sum(wait_ms),0) wait_ms,
               COALESCE(sum(added),0) added, COALESCE(sum(removed),0) removed,
               COALESCE(sum(relabeled),0) relabeled, COALESCE(sum(resized),0) resized,
               COALESCE(sum(accepted),0) accepted
               FROM images i JOIN image_reviews r ON i.id=r.image_id
               WHERE i.project_id=? AND i.review_source='manual' AND r.completed_at IS NOT NULL
               AND i.status IN ('approved','rejected')""", (pid,)).fetchone())


def eligible_image(im):
    return im["split"] not in ("val", "test") and not im["is_val"]


def contrast_examples(conn, pid, prompts):
    """Explicit mistakes and confirmed proposals are scoring evidence, never new prompts."""
    negatives, positives = [], []
    for row in conn.execute("""
        SELECT i.*, r.negatives, r.final FROM image_reviews r JOIN images i ON i.id=r.image_id
        WHERE i.project_id=? AND i.review_source='manual' AND i.status='approved'
          AND i.is_val=0 AND (i.split IS NULL OR i.split='train')
          AND r.completed_at IS NOT NULL AND (r.negatives IS NOT NULL OR r.accepted>0)
        ORDER BY r.completed_at DESC, i.id DESC LIMIT 6""", (pid,)):
        boxes = [n for n in json.loads(row["negatives"] or "[]") if n["class_name"] in prompts]
        if boxes:
            negatives.append((row, boxes))
        kept = accepted_for_scoring(conn, row, prompts)
        if kept:
            positives.append((row, kept))
    return limit_examples(positives, 24), limit_examples(negatives, 24)


def project_examples(conn, pid, max_images, max_boxes):
    """기존 검수 이력도 즉시 사용한다. 승인 취소·재편집·분할 후에는 다시 선별한다."""
    project = conn.execute("SELECT ontology FROM projects WHERE id=?", (pid,)).fetchone()
    classes = {c["name"] for c in json.loads(project["ontology"])}
    groups = []
    rows = conn.execute(
        """SELECT i.*, r.exemplar_key, r.initial, r.final
           FROM images i JOIN image_reviews r ON r.image_id=i.id
           WHERE i.project_id=? AND i.status='approved' AND i.review_source='manual'
           AND i.is_val=0 AND (i.split IS NULL OR i.split='train')
           AND r.completed_at IS NOT NULL AND r.exemplar_key IS NOT NULL
           ORDER BY r.completed_at DESC, i.id DESC""", (pid,))
    for row in rows:
        old = {b["key"]: b for b in json.loads(row["initial"])}
        current = {a["review_key"]: a for a in conn.execute(
            "SELECT * FROM annotations WHERE image_id=? AND source='human'", (row["id"],))}
        boxes = []
        for saved in json.loads(row["final"]):
            key = saved["key"]
            if key not in current or saved["class_name"] not in classes:
                continue
            box = _box(row_to_dict(current[key]))
            if not _eligible(box) or box.model_dump(exclude_none=True) != saved:
                continue
            if key in old and (old[key]["bbox"], old[key]["class_name"]) == (box.bbox, box.class_name):
                continue
            boxes.append({"image_id": row["id"], "class_name": box.class_name,
                          "bbox": box.bbox, "file_name": row["file_name"], "key": key})
        if boxes:
            boxes.sort(key=lambda b: b["key"] != row["exemplar_key"])
            groups.append((row, boxes))
        if len(groups) == max_images:
            break
    return limit_examples(groups, max_boxes)


def limit_examples(groups, max_boxes):
    # 한 장에 박스가 많아도 나머지 사진이 모두 밀려나지 않도록 균등 배분한다.
    selected = []
    for i, (row, boxes) in enumerate(groups):
        n = max_boxes // len(groups) + int(i < max_boxes % len(groups))
        if n:
            selected.append((row, boxes[:n]))
    return selected


def accepted_for_scoring(conn, row, prompts):
    """Count accepted boxes when scoring earlier predictions, never as new prompts."""
    current = {a["review_key"]: a for a in conn.execute(
        "SELECT * FROM annotations WHERE image_id=? AND source='human'", (row["id"],))}
    accepted = []
    for saved in json.loads(row["final"]):
        if saved.get("engine") not in TRANSFER_ENGINES or saved["class_name"] not in prompts:
            continue
        ann = current.get(saved["key"])
        if not ann:
            continue
        box = _box(row_to_dict(ann))
        if not _eligible(box) and box.model_dump(exclude_none=True) == saved:
            accepted.append({"class_name": box.class_name, "bbox": box.bbox})
    return accepted


def reference(conn, iid):
    """모델 좌표는 클라이언트 입력이 아니라 현재 승인된 라벨과 대조한 기록에서 가져온다."""
    row = conn.execute(
        """SELECT i.*, r.exemplar_key, r.final, p.ontology
           FROM images i JOIN projects p ON p.id=i.project_id
           JOIN image_reviews r ON r.image_id=i.id
           WHERE i.id=? AND i.status='approved' AND i.review_source='manual'
             AND r.completed_at IS NOT NULL AND r.exemplar_key IS NOT NULL""", (iid,)).fetchone()
    if not row or not eligible_image(row):
        return None
    key = row["exemplar_key"]
    box = next((b for b in json.loads(row["final"]) if b["key"] == key), None)
    if not box or box["class_name"] not in {c["name"] for c in json.loads(row["ontology"])}:
        return None
    ann = conn.execute(
        "SELECT * FROM annotations WHERE image_id=? AND review_key=? AND source='human'",
        (iid, key)).fetchone()
    if not ann or _box(row_to_dict(ann)).model_dump(exclude_none=True) != box:
        return None
    return {"image_id": iid, "class_name": box["class_name"], "bbox": box["bbox"],
            "file_name": row["file_name"]}
