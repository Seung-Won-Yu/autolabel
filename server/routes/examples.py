"""예시 검색 — 고쳐 승인한 박스로 다음 사진의 후보를 찾는다."""
import json
from contextlib import closing

from PIL import Image
from fastapi import APIRouter, HTTPException

from server import adaptive, dinov3, examples, feedback, lookahead, ml, review, train
from server.db import get_db, row_to_dict
from server.storage import image_path, row_image_path

router = APIRouter()


@router.post("/api/projects/{pid}/images/{iid}/prepare")
def prepare_next(pid: int, iid: int, engine: str):
    if engine not in ("shape", "dinov3"):
        raise HTTPException(400, "지원하지 않는 준비 방식입니다")
    with closing(get_db()) as conn:
        row = conn.execute("SELECT * FROM images WHERE project_id=? AND id=?", (pid, iid)).fetchone()
    if not row:
        raise HTTPException(404, "사진 없음")
    if (row["status"] not in ("unlabeled", "prelabeled") or not review.eligible_image(row)
            or (engine == "dinov3" and not dinov3.available())):
        return {"ready": False}
    try:
        return {"ready": lookahead.prepare(pid, iid, row_image_path(row), engine)}
    except (OSError, ValueError, RuntimeError, Image.DecompressionBombError):
        return {"ready": False}


@router.get("/api/images/{iid}/transfer")
def transfer(iid: int, reference_id: int | None = None, mode: str = "auto", prefetch: bool = False,
             recheck: bool = False):
    """프로젝트 누적 또는 기존 단일 예시. 수락 전에는 저장하지 않는다."""
    with ml.measure_loads() as loads:
        result = _transfer(iid, reference_id, mode, prefetch, recheck)
    return {**result, "model_load_ms": loads}


def _transfer(iid: int, reference_id: int | None, mode: str, prefetch: bool, recheck: bool):
    personalized = mode in ("adaptive", "feedback", "contrast")
    if mode not in ("auto", "shape", "single", "shape_one", "dinov3") and not personalized:
        raise HTTPException(400, "지원하지 않는 예시 검색 방식입니다")
    if personalized and reference_id is not None:
        raise HTTPException(400, "프로젝트 맞춤은 단일 예시를 지정할 수 없습니다")
    if mode == "dinov3" and reference_id is not None:
        raise HTTPException(400, "DINOv3는 프로젝트 누적 예시로만 검색합니다")

    def inputs(conn):
        target = conn.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone()
        if not target:
            raise HTTPException(404, "이미지 없음")
        if (reference_id == iid or target["status"] not in ("unlabeled", "prelabeled")
                or not review.eligible_image(target)):
            raise HTTPException(409, "검수 전인 다른 학습용 사진에서만 검색할 수 있습니다")
        prompts = {}
        accepted = {}
        if personalized:
            ontology = conn.execute("SELECT ontology FROM projects WHERE id=?",
                                    (target["project_id"],)).fetchone()[0]
            prompts = {c["name"]: c.get("prompt") or c["name"] for c in json.loads(ontology)}
            size = examples.MAX_IMAGES + adaptive.WINDOW
            groups = review.project_examples(conn, target["project_id"], size, size*examples.MAX_BOXES)
            accepted = {row["id"]: review.accepted_for_scoring(conn, row, prompts)
                        for row, _ in groups[:adaptive.WINDOW]}
        elif reference_id is not None:
            source = conn.execute("SELECT * FROM images WHERE id=? AND project_id=?",
                                  (reference_id, target["project_id"])).fetchone()
            example = review.reference(conn, reference_id) if source else None
            if not example:
                raise HTTPException(409, "사용할 수 있는 승인 예시가 없습니다")
            groups = [(source, [example])]
        else:
            limit = {"single": (1, 1), "shape_one": (1, examples.MAX_BOXES)}.get(
                mode, (examples.MAX_IMAGES, examples.MAX_BOXES))
            groups = review.project_examples(conn, target["project_id"], *limit)
        evidence = None
        if mode == "contrast":
            evidence = tuple([(row_image_path(row), boxes) for row, boxes in items]
                             for items in review.contrast_examples(conn, target["project_id"], prompts))
        return (row_image_path(target), [(row_image_path(row), boxes) for row, boxes in groups],
                target["project_id"], prompts, accepted,
                feedback.history(conn, target["project_id"], prompts, mode) if mode in ("feedback", "contrast") else [],
                evidence)

    with closing(get_db()) as conn:
        path, groups, pid, prompts, accepted, outcomes, evidence = inputs(conn)
    routing = None
    if not groups:
        return {"examples": [], "detections": [], "missing": 0, "images": 0}
    hit = None

    def take(engine):
        nonlocal hit
        value = lookahead.take(pid, iid, path, engine)
        if value is not None:
            hit = engine
        return value

    options = {}
    if prefetch:
        readers = {"shape": lambda: take("shape"), "dinov3": lambda: take("dinov3")}
        options["prepared"] = readers if personalized else readers.get(mode, readers["shape"])
    if mode in ("feedback", "contrast"):
        available = {"shape", "base"}
        if dinov3.available():
            available.add("dino")
        if adaptive.example_sam.available():
            available.update(("text", "refine"))
        options["policy"] = feedback.decide(outcomes, prompts, available, recheck)
    try:
        with Image.open(path) as image:
            target = image.convert("RGB")
        single = reference_id is not None or mode == "single"
        if single:
            ref_path, (example,) = groups[0]
            with Image.open(ref_path) as raw:
                dets = ml.transfer_boxes(raw.convert("RGB"), target, example)
            used, missing = [{**example, "engine": "yoloe"}], 0
        elif personalized:
            dets, used, missing, routing = adaptive.search(target, groups, prompts, pid, accepted, **options)
            routing["context"] = feedback.context(prompts)
            if mode == "contrast" and not dets:
                report = dict(positives=0, negatives=0, suppressed=0)
                routing["contrast"] = report
                sources = review.limit_examples(groups[:examples.MAX_IMAGES], examples.MAX_BOXES)
                try:
                    extra_dets, extra, lost = dinov3.search(
                        target, sources, prepared=readers["dinov3"] if prefetch else None,
                        evidence=evidence, report=report)
                    dets = examples.merge(extra_dets, [])[:5]
                    used.extend(extra)
                    missing = max(missing, lost)
                except Exception:
                    routing["failed"] = sorted(set(routing["failed"]) | {"DINOv3"})
        elif mode == "dinov3":
            dets, used, missing = dinov3.search(target, groups, **options)
        else:
            dets, used, missing = examples.search(target, groups, mode, **options)
    except ml.ModelsDisabled as exc:
        raise HTTPException(503, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(422, "예시 또는 대상 사진을 열지 못했습니다") from exc
    except Exception as exc:
        if mode == "dinov3":
            raise HTTPException(503, "DINOv3 검색 실패 · 가중치와 timm 설치 버전을 확인하세요") from exc
        raise HTTPException(503, "예시 검색 실패 · YOLOE 가중치와 설치 버전을 확인하세요") from exc
    with closing(get_db()) as conn:
        if inputs(conn) != (path, groups, pid, prompts, accepted, outcomes, evidence):
            raise HTTPException(409, "검색 중 예시가 변경됐습니다")
        labels = [row_to_dict(a) for a in conn.execute(
            "SELECT class_name,bbox FROM annotations WHERE image_id=?", (iid,))]
    fresh = examples.merge(dets, labels)
    return {"example": used[0] if used else None, "examples": used, "prefetch_hit": hit,
            "images": min(len(groups), examples.MAX_IMAGES), "missing": missing, "routing": routing,
            "detections": fresh[:5] if single else fresh}


@router.post("/api/images/{iid}/exemplar")
def exemplar(iid: int, body: dict):
    """예시 박스 1개 → 같은 이미지에서 유사 객체 전부 검출.

    전용 모델이 있으면 그 후보를 예시 유사도로 거르는 경로가 훨씬 정확하다
    (특징맵 피크 방식은 미세 객체에서 무력). 없으면 피크 탐색으로 폴백.
    """
    import numpy as np

    pil = Image.open(image_path(iid)).convert("RGB")
    image = np.array(pil)
    cls = body.get("class_name", "")

    conn = get_db()
    im = conn.execute("SELECT project_id FROM images WHERE id=?", (iid,)).fetchone()
    proj = conn.execute("SELECT * FROM projects WHERE id=?", (im["project_id"],)).fetchone()
    conn.close()
    student = train.active_model(im["project_id"])

    mode = "peak"
    if student and body.get("use_model", True):
        ontology = [{**c, "threshold": 0.15} for c in json.loads(proj["ontology"])]
        cands = ml.detect_student(pil, student, ontology)
        # 예시 자신과 겹치는 후보는 제외 (이미 아는 것)
        dets = ml.exemplar_rerank(image, body["bbox"], cands,
                                  sim_thr=float(body.get("sim_thr", 0.55)))
        mode = "model+exemplar"
        if not dets:  # 모델이 아무것도 못 주면 피크 탐색으로 폴백
            dets = ml.exemplar_detect(image, body["bbox"],
                                      topk=int(body.get("topk", 20)),
                                      sim_thr=float(body.get("sim_thr", 0.6)))
            mode = "peak(fallback)"
    else:
        dets = ml.exemplar_detect(
            image, body["bbox"],
            topk=int(body.get("topk", 20)),
            sim_thr=float(body.get("sim_thr", 0.6)))

    for d in dets:
        if mode.startswith("peak"):
            d["class_name"] = cls
        elif cls:
            d["class_name"] = cls  # 사용자가 지정한 클래스로 통일
    return {"detections": dets, "mode": mode}
