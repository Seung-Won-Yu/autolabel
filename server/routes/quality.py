"""라벨 품질 — 자동 승인, 표본 검수, 의심 라벨, 다음 사진 추천."""
import hashlib
import json
import math

from PIL import Image
from fastapi import APIRouter, HTTPException

from server import ml, review, train
from server.db import get_db, row_to_dict
from server.model_bundle import quality_from_model
from server.storage import image_path
from server.validation import valid_status

router = APIRouter()


@router.post("/api/projects/{pid}/auto-approve")
def auto_approve(pid: int, body: dict):
    """검증·캘리브레이션된 전용 모델의 고정밀 초안만 자동 승인.

    dry_run=true면 대상만 세어 돌려준다 (승인 전 미리보기).
    confidence는 모델마다 의미가 달라 범용 모델 점수만으로 승인하면 안 된다.
    홀드아웃 검증 모델 + QA val에서 95% 정밀도를 확인한 클래스만 통과한다.
    """
    try:
        min_conf = float(body.get("min_conf", 0.7))
    except (TypeError, ValueError):
        raise HTTPException(400, "min_conf는 0~1 사이 숫자여야 합니다")
    if not math.isfinite(min_conf) or not 0 < min_conf < 1:
        raise HTTPException(400, "min_conf는 0~1 사이 숫자여야 합니다")
    thresholds = body.get("thresholds") or {}
    if not isinstance(thresholds, dict):
        raise HTTPException(400, "thresholds는 클래스별 숫자 객체여야 합니다")
    dry = bool(body.get("dry_run", False))

    conn = get_db()
    project = conn.execute("SELECT ontology FROM projects WHERE id=?", (pid,)).fetchone()
    if not project:
        conn.close()
        raise HTTPException(404, "프로젝트 없음")
    ontology = json.loads(project["ontology"])
    active_model = train.active_model(pid)
    verified_model = (active_model if active_model
                      and quality_from_model(active_model) == "verified" else None)
    calibrated = {}
    for item in ontology:
        try:
            tau = float(item.get("approval_threshold"))
            precision = float(item.get("approval_precision"))
            support = int(item.get("approval_support"))
        except (TypeError, ValueError):
            continue
        if (verified_model and item.get("approval_source") == "qa_val"
                and item.get("approval_model_id") == verified_model["id"] and math.isfinite(tau)
                and 0 < tau < 1 and precision >= 0.95 and support >= 8):
            calibrated[item["name"]] = tau
    rows = conn.execute(
        "SELECT * FROM images WHERE project_id=? AND status='prelabeled'", (pid,)).fetchall()
    targets, skipped_lowconf, skipped_empty = [], 0, 0
    skipped_unsafe_model = skipped_uncalibrated = 0
    for im in rows:
        anns = [row_to_dict(a) for a in conn.execute(
            "SELECT * FROM annotations WHERE image_id=?", (im["id"],))]
        if not anns:
            skipped_empty += 1
            # '아무것도 못 찾음'은 정상 음성의 증거가 아니다. 음성 전용
            # 캘리브레이션이 없으므로 빈 초안은 항상 사람이 확인한다.
            continue
        ok = True
        skip_kind = None
        for a in anns:
            # 예시 후보 한 개를 수락한 것과 사진 전체를 확인한 것은 다르다.
            if (a.get("meta") or {}).get("engine") in review.TRANSFER_ENGINES:
                ok = False
                skip_kind = "unsafe"
                break
            if a["source"] != "model":
                continue
            meta = a.get("meta") or {}
            if (not verified_model or meta.get("model_id") != verified_model["id"]):
                ok = False
                skip_kind = "unsafe"
                break
            if a["class_name"] not in calibrated:
                ok = False
                skip_kind = "uncalibrated"
                break
            try:
                requested = float(thresholds.get(a["class_name"], min_conf))
            except (TypeError, ValueError):
                conn.close()
                raise HTTPException(400, "thresholds 값은 0~1 사이 숫자여야 합니다")
            need = max(min_conf, calibrated[a["class_name"]], requested)
            if (a["confidence"] is None or a["confidence"] < need):
                ok = False
                skip_kind = "lowconf"
                break
        if ok:
            targets.append(im["id"])
        elif skip_kind == "unsafe":
            skipped_unsafe_model += 1
        elif skip_kind == "uncalibrated":
            skipped_uncalibrated += 1
        else:
            skipped_lowconf += 1

    if not dry and targets:
        conn.executemany("UPDATE images SET status='approved',review_source='auto' WHERE id=?",
                         [(i,) for i in targets])
        conn.commit()
    total = len(rows)
    conn.close()
    result = {
        "pending": total, "approved": len(targets),
        "skipped_low_confidence": skipped_lowconf, "skipped_no_label": skipped_empty,
        "skipped_unsafe_model": skipped_unsafe_model,
        "skipped_uncalibrated": skipped_uncalibrated,
        "verified_model": bool(verified_model),
        "calibrated_classes": sorted(calibrated),
        "coverage": round(len(targets) / total, 3) if total else 0,
        "dry_run": dry,
    }
    if skipped_unsafe_model:
        result["blocked_reason"] = (
            "범용 모델 또는 홀드아웃 검증을 통과하지 않은 모델의 초안은 자동 승인하지 않습니다. "
            "직접 검수해 승인 라벨을 만든 뒤 전용 모델을 학습하세요.")
    elif skipped_uncalibrated:
        result["blocked_reason"] = (
            "클래스별 자동 승인 임계값이 아직 검증되지 않았습니다. "
            "QA 분석 후 정밀도 95% 권장 임계값을 적용하세요.")
    if not dry and targets:
        result["train"] = train.maybe_start_training(pid)
    return result


def _acceptance_params(body: dict) -> tuple[float, float, int | None]:
    try:
        target = float(body.get("target_error_rate", 0.05))
        confidence = float(body.get("confidence", 0.95))
        max_defects = (None if body.get("max_defects") is None
                       else int(body["max_defects"]))
    except (TypeError, ValueError):
        raise HTTPException(400, "검수 통계 파라미터 형식이 잘못됐습니다")
    if (not math.isfinite(target) or not 0 < target < 1
            or not math.isfinite(confidence) or not 0 < confidence < 1
            or (max_defects is not None and max_defects < 0)):
        raise HTTPException(400, "오류율·신뢰도는 0~1, 허용 불량은 0 이상이어야 합니다")
    return target, confidence, max_defects


def _acceptance_token(pid: int, status: str, ids: list[int], target: float,
                      confidence: float, max_defects) -> str:
    raw = json.dumps([pid, status, ids, target, confidence, max_defects], separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


@router.post("/api/projects/{pid}/acceptance-plan")
def acceptance_plan(pid: int, body: dict | None = None):
    """리뷰 대기 배치를 몇 장 검사하면 되는지 계산하고 표본을 뽑아준다."""
    from server import sampling

    b = body or {}
    status = b.get("status", "prelabeled")
    valid_status(status)
    target, confidence, max_defects = _acceptance_params(b)
    conn = get_db()
    if not conn.execute("SELECT id FROM projects WHERE id=?", (pid,)).fetchone():
        conn.close()
        raise HTTPException(404, "프로젝트 없음")
    ids = [r["id"] for r in conn.execute(
        "SELECT id FROM images WHERE project_id=? AND status=? ORDER BY id", (pid, status))]
    conn.close()
    p = sampling.plan(len(ids), target, confidence, max_defects)
    p["sample_image_ids"] = sampling.pick_sample(ids, p["sample_size"])
    p["status"] = status
    p["lot_token"] = _acceptance_token(
        pid, status, ids, target, confidence, p["max_defects"])
    return p


@router.post("/api/projects/{pid}/acceptance-result")
def acceptance_result(pid: int, body: dict):
    """검사 결과로 배치 승인/반려를 판정하고, 승인 시 일괄 승인까지 수행."""
    from server import sampling

    status = valid_status(body.get("status", "prelabeled"))
    target, confidence, parsed_max = _acceptance_params(body)
    if parsed_max is None:
        raise HTTPException(400, "max_defects가 필요합니다")
    max_defects = parsed_max
    conn = get_db()
    ids = [r["id"] for r in conn.execute(
        "SELECT id FROM images WHERE project_id=? AND status=? ORDER BY id", (pid, status))]
    token = _acceptance_token(pid, status, ids, target, confidence, max_defects)
    if not body.get("lot_token") or body["lot_token"] != token:
        conn.close()
        raise HTTPException(409, "검수 계획 이후 배치가 변경됐습니다 — 새 계획을 만드세요")
    plan = sampling.plan(len(ids), target, confidence, max_defects)
    sample_size = int(body["sample_size"])
    defects = int(body["defects"])
    if sample_size != plan["sample_size"] or not 0 <= defects <= sample_size:
        conn.close()
        raise HTTPException(400, "표본 크기 또는 불량 수가 검수 계획과 맞지 않습니다")
    v = sampling.verdict(sample_size, defects, plan["max_defects"], target, confidence)
    if v["accepted"] and body.get("apply", True):
        # 검사한 로트의 정확한 id만 승인한다. 해시 확인 직후 새 항목이 들어와도
        # 그 항목은 다음 검수 대상으로 남아야 한다.
        conn.executemany("UPDATE images SET status='approved',review_source='sample' WHERE id=?",
                         [(i,) for i in ids])
        n = len(ids)
        conn.commit()
        v["approved_images"] = n
        v["train"] = train.maybe_start_training(pid, debounce=True)
    conn.close()
    return v


@router.post("/api/projects/{pid}/qa")
def run_qa(pid: int, background: bool = False):
    from server import qa

    # 대규모(수천 장+)는 백그라운드 심판 잡으로
    if background:
        return qa.start_judge(pid)
    return qa.analyze(pid)


@router.get("/api/projects/{pid}/qa/status")
def qa_status(pid: int):
    from server import qa

    return qa.job_status(pid)  # jobs가 메모리→디스크 폴백을 이미 담당


@router.get("/api/images/{iid}/suggestions")
def suggestions(iid: int, min_conf: float = 0.4):
    """활성 모델 예측 중 기존 라벨과 겹치지 않는 것 = 누락 의심 제안."""
    from server import qa
    from server.qa import _match

    conn = get_db()
    im = conn.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone()
    if not im:
        conn.close()
        raise HTTPException(404, "이미지 없음")
    proj = conn.execute("SELECT * FROM projects WHERE id=?", (im["project_id"],)).fetchone()
    labels = [row_to_dict(a) for a in conn.execute(
        "SELECT * FROM annotations WHERE image_id=?", (iid,))]
    conn.close()

    student = train.active_model(im["project_id"])
    if not student:
        raise HTTPException(400, "활성 전용 모델 없음")
    ontology = [{**c, "threshold": min_conf} for c in json.loads(proj["ontology"])]
    preds = ml.detect_student(Image.open(image_path(iid)).convert("RGB"), student, ontology)
    _matched, spurious, missing = _match(preds, labels)
    # 겹치는 건 새 객체가 아니라 같은 객체를 다르게 잡은 것 — 반영하면 중복 라벨이 된다
    new_objects = qa.filter_new_objects(spurious, labels)
    return {
        # 모델은 찾았는데 라벨에 없음 → 추가 제안
        "missing_labels": new_objects,
        # 기존 라벨과 겹쳐서 제외된 수 (박스가 어긋난 것이지 누락은 아님)
        "overlapping_skipped": len(spurious) - len(new_objects),
        # 라벨에 있는데 모델이 못 찾음 → 오라벨 의심(참고용)
        "model_missed": [{"class_name": a["class_name"], "bbox": a["bbox"]} for a in missing],
    }


@router.post("/api/images/{iid}/apply-suggestions")
def apply_suggestions(iid: int, body: dict):
    """제안된 박스들을 실제 라벨로 추가 (라벨 세탁 원클릭)."""
    conn = get_db()
    n = 0
    for s in body["boxes"]:
        conn.execute(
            "INSERT INTO annotations (image_id, class_name, bbox, confidence, source, meta) "
            "VALUES (?,?,?,?,?,?)",
            (iid, s["class_name"], json.dumps(s["bbox"]), s.get("confidence"),
             "model", json.dumps({"applied_from": "suggestion"})))
        n += 1
    conn.commit()
    conn.close()
    return {"ok": True, "added": n}


@router.get("/api/projects/{pid}/next-to-label")
def next_to_label(pid: int, n: int = 20):
    """다음에 라벨할 가치가 높은 이미지 추천.

    점수 = 불확실성(임계값 근처 예측 비율) + 검출 희소성 + 미라벨 우선.
    모델이 헷갈리는 이미지를 먼저 사람에게 보내 라벨 예산 효율을 높인다.
    """
    conn = get_db()
    rows = conn.execute(
        "SELECT i.*, "
        "(SELECT COUNT(*) FROM annotations a WHERE a.image_id=i.id) AS ann_count, "
        "(SELECT AVG(a.confidence) FROM annotations a WHERE a.image_id=i.id) AS avg_conf, "
        "(SELECT MIN(a.confidence) FROM annotations a WHERE a.image_id=i.id) AS min_conf "
        "FROM images i WHERE i.project_id=? AND i.status IN ('unlabeled','prelabeled')",
        (pid,)).fetchall()
    conn.close()

    scored = []
    for r in rows:
        d = dict(r)
        score = 0.0
        if d["ann_count"] == 0:
            score += 1.0  # 라벨 없는 이미지는 정보량 미지 — 우선
        if d["min_conf"] is not None:
            # 0.5 근처가 가장 불확실 (모델이 갈팡질팡)
            score += 1.5 * (1 - abs(d["min_conf"] - 0.5) * 2)
        if d["avg_conf"] is not None and d["avg_conf"] < 0.6:
            score += 0.5
        if d["qa_score"]:
            score += min(d["qa_score"] / 5, 1.0)  # 심판 의심도 반영
        scored.append({"image_id": d["id"], "file_name": d["file_name"],
                       "score": round(score, 3), "ann_count": d["ann_count"],
                       "min_conf": d["min_conf"], "status": d["status"]})
    scored.sort(key=lambda s: -s["score"])
    return {"total_candidates": len(scored), "recommended": scored[:n]}
