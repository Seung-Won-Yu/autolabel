"""초안 — SAM 임베딩, 오토라벨, 프롬프트 실험, 문맥 심판."""
import json
import threading

from PIL import Image
from fastapi import APIRouter, HTTPException

from server import ensemble, foundation, jobs, ml, vlm
from server.db import get_db
from server.drafts import autolabel_options, detect_auto, draft_engine, run_batch
from server.storage import image_path, row_image_path
from server.validation import scoped_image_ids

router = APIRouter()


@router.get("/api/images/{iid}/embed")
def embed(iid: int):
    # 모델이 꺼져 있으면 503으로 분명히 알린다. 프론트는 임베딩 실패를 조용히
    # 넘기므로(SAM 클릭만 비활성) 라벨링 자체는 계속된다.
    if ml.NO_MODELS:
        raise HTTPException(503, "모델 로딩이 꺼져 있습니다 (AUTOLABEL_NO_MODELS=1)")
    return ml.embed_image(image_path(iid).read_bytes())


@router.post("/api/images/{iid}/autolabel")
def autolabel_one(iid: int, body: dict | None = None):
    """단일 이미지 오토라벨 (프리뷰용). 결과는 저장하지 않고 반환만."""
    body = body or {}
    conn = get_db()
    img = conn.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone()
    if not img:
        conn.close()
        raise HTTPException(404, "이미지 없음")
    proj = conn.execute("SELECT * FROM projects WHERE id=?", (img["project_id"],)).fetchone()
    ontology = body.get("ontology") or json.loads(proj["ontology"])
    if not ontology:
        conn.close()
        raise HTTPException(400, "온톨로지가 비어 있음")
    class_routes = foundation.useful_routes(
        foundation.build_profile(conn, img["project_id"], ontology))
    conn.close()
    profile, candidate_conf = autolabel_options(body)
    requested = draft_engine(body)
    image = Image.open(image_path(iid)).convert("RGB")
    dets, engine = detect_auto(img["project_id"], image, ontology,
                                requested, profile, candidate_conf,
                                class_routes=class_routes)
    for d in dets:
        d["meta"] = {**(d.get("meta") or {}), "engine": engine,
                     "profile": profile, "ontology": ontology}
    if body.get("masks", True):
        rles = ml.boxes_to_masks(image, [d["bbox"] for d in dets])
        for d, r in zip(dets, rles):
            d["segmentation"] = r
    return {"detections": dets, "engine": engine, "profile": profile,
            "agreement_counts": ensemble.agreement_counts(dets)}


@router.post("/api/projects/{pid}/autolabel")
def autolabel_batch(pid: int, body: dict):
    """배치 오토라벨 — 백그라운드 스레드 (MVP)."""
    if jobs.get("autolabel", pid).get("status") == "running":
        raise HTTPException(409, "이미 실행 중인 잡 있음")
    conn = get_db()
    proj = conn.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    if not proj:
        conn.close()
        raise HTTPException(404, "프로젝트 없음")
    try:
        profile, candidate_conf = autolabel_options(body)
        engine = draft_engine(body)
        if engine not in ("auto", "sam3"):
            raise HTTPException(400, "일괄 초안의 engine은 auto 또는 sam3여야 합니다")
    except Exception:
        conn.close()
        raise
    ontology = body.get("ontology") or json.loads(proj["ontology"])
    # 기본 대상은 리뷰 전 이미지만. 승인 이미지를 포함하면 사람이 검토한 라벨을
    # 무검토 검출로 교체하면서 status는 approved로 남아, 오염된 라벨이 승인
    # 데이터로 둔갑해 학습셋에 들어간다. 재실행이 필요하면 image_ids로 명시.
    if "image_ids" in body:
        try:
            ids = scoped_image_ids(conn, pid, body["image_ids"])
        except Exception:
            conn.close()
            raise
    else:
        ids = [r["id"] for r in conn.execute(
            "SELECT id FROM images WHERE project_id=? "
            "AND status IN ('unlabeled','prelabeled')", (pid,))]
    conn.close()
    if not ids:
        return {"status": "completed", "done": 0, "total": 0,
                "advice": "라벨할 이미지가 없습니다 — 리뷰 전(unlabeled/prelabeled) "
                          "이미지가 없습니다. 승인·거부된 라벨은 덮어쓰지 않습니다."}
    ok, st = jobs.try_start(
        "autolabel", pid, done=0, total=len(ids), profile=profile)
    if not ok:
        raise HTTPException(409, "이미 실행 중인 잡 있음")
    threading.Thread(
        target=run_batch,
        args=(pid, ids, ontology, body.get("masks", True), profile, candidate_conf, engine),
        daemon=True).start()
    return st


@router.get("/api/projects/{pid}/autolabel/status")
def autolabel_status(pid: int):
    # jobs가 메모리 캐시 → 디스크 순으로 본다 — 서버 재시작 후에도 중단
    # (interrupted)을 알리고, 기록이 없으면 진짜 미실행(idle)이다.
    return jobs.get("autolabel", pid)


@router.get("/api/projects/{pid}/foundation-profile")
def foundation_profile(pid: int):
    """승인된 교차 시험 표본으로 계산한 클래스별 SAM3/GDINO 선택 근거."""
    conn = get_db()
    project = conn.execute("SELECT ontology FROM projects WHERE id=?", (pid,)).fetchone()
    if not project:
        conn.close()
        raise HTTPException(404, "프로젝트 없음")
    result = foundation.build_profile(conn, pid, json.loads(project["ontology"]))
    conn.close()
    return result


MAX_LAB_PROMPTS = 8  # 표본 5장 기준 이 이상은 대기가 너무 길어진다


def unique_prompts(raw: list, limit: int = MAX_LAB_PROMPTS) -> list[str]:
    """후보 프롬프트 정리 — 공백 제거·중복 제거·상한. 입력 순서는 유지.

    같은 프롬프트를 두 번 돌리는 건 추론 시간 낭비고, 결과표에 똑같은 줄이
    두 개 뜨면 어느 쪽을 고르라는 건지 알 수 없다.
    """
    seen = dict.fromkeys(p.strip() for p in raw if isinstance(p, str) and p.strip())
    return list(seen)[:limit]


@router.post("/api/projects/{pid}/prompt-lab")
def prompt_lab(pid: int, body: dict):
    """후보 프롬프트들을 표본 이미지에 돌려 비교한다.

    제로샷 품질은 프롬프트가 좌우하는데, 지금까지는 프롬프트를 바꿔 전체를
    다시 돌려보는 것 말고 비교할 방법이 없었다. 몇 장만으로 후보를 견주면
    전체 배치 전에 고를 수 있다.
    """
    prompts = unique_prompts(body.get("prompts", []))
    if not prompts:
        raise HTTPException(400, "비교할 프롬프트가 없음")
    conn = get_db()
    proj = conn.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    if not proj:
        conn.close()
        raise HTTPException(404, "프로젝트 없음")
    onto = json.loads(proj["ontology"])
    cls = body.get("class_name") or (onto[0]["name"] if onto else "object")
    thr = float(body.get("threshold", 0.25))
    n = max(1, min(int(body.get("n_images", 5)), 20))
    # 라벨이 이미 있는 이미지를 우선 표본으로 — 정답과 대조할 수 있다
    rows = conn.execute(
        "SELECT i.*, (SELECT COUNT(*) FROM annotations a WHERE a.image_id=i.id) AS ann_count "
        "FROM images i WHERE i.project_id=? ORDER BY ann_count DESC, i.id LIMIT ?",
        (pid, n)).fetchall()
    conn.close()
    if not rows:
        raise HTTPException(400, "이미지가 없음")

    images = [(r, Image.open(row_image_path(r)).convert("RGB")) for r in rows
              if row_image_path(r).exists()]
    results = []
    for p in prompts:
        one = [{"name": cls, "prompt": p, "threshold": thr}]
        hit = found = 0
        confs = []
        for _row, img in images:
            dets = ml.detect(img, one)
            found += len(dets)
            hit += 1 if dets else 0
            confs += [d["confidence"] for d in dets]
        results.append({
            "prompt": p,
            "images_with_detection": hit,
            "detections": found,
            "avg_confidence": round(sum(confs) / len(confs), 3) if confs else 0.0,
            # 장당 박스가 지나치게 많으면 과검출 — 개수만 보고 고르면 속는다
            "per_image": round(found / max(len(images), 1), 2),
        })
    # 커버리지 우선, 같으면 확신도. 과검출은 per_image로 사용자가 판단한다
    results.sort(key=lambda r: (-r["images_with_detection"], -r["avg_confidence"]))
    return {"class_name": cls, "sampled_images": len(images),
            "threshold": thr, "results": results, "best": results[0]["prompt"]}


@router.post("/api/projects/{pid}/vlm-judge")
def vlm_judge(pid: int, body: dict | None = None):
    """VLM 문맥 심판 시작 — 리뷰 대기(prelabeled) 이미지의 박스를 rubric으로 판정.

    같은 rubric으로 판정된 박스는 캐시를 재사용하므로 재실행 비용이 없다.
    image_ids로 대상을 좁힐 수 있다.
    """
    conn = get_db()
    proj = conn.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    if not proj:
        conn.close()
        raise HTTPException(404, "프로젝트 없음")
    rubric = (proj["rubric"] or "").strip() if "rubric" in proj.keys() else ""
    if not rubric:
        conn.close()
        raise HTTPException(400, "판정 기준(rubric)을 먼저 작성하세요")
    if body is not None and "image_ids" in body:
        try:
            ids = scoped_image_ids(conn, pid, body["image_ids"])
        except Exception:
            conn.close()
            raise
    else:
        ids = [r["id"] for r in conn.execute(
            "SELECT id FROM images WHERE project_id=? AND status='prelabeled'", (pid,))]
    conn.close()
    if not ids:
        return {"status": "completed", "done": 0, "total": 0,
                "advice": "판정할 이미지가 없습니다 — 리뷰 대기(prelabeled) 이미지가 없습니다"}
    st = vlm.start_judge(pid, rubric, ids)
    if st.get("status") == "failed":
        raise HTTPException(503, st["error"])
    return st


@router.get("/api/projects/{pid}/vlm-judge/status")
def vlm_judge_status(pid: int):
    return vlm.job_status(pid)
