"""라벨 초안 만들기 — 엔진 선택, 일괄 실행, 결과 판정.

전용 모델이 있으면 먼저 쓰고, 없으면 파운데이션 모델로 간다. 추론 자체는
foundation·ml이, HTTP 요청은 routes.drafts가 맡는다.
"""
import json
import math

from PIL import Image
from fastapi import HTTPException

from server import ensemble, foundation, jobs, ml, parts, tiling, train
from server.db import get_db, row_to_dict
from server.storage import image_path

AUTOLABEL_PROFILES = {"balanced", "recall"}


def autolabel_options(body: dict | None) -> tuple[str, float]:
    """오토라벨 프로필 검증.

    balanced는 온톨로지 임계값 그대로, recall은 전용 모델에 낮은 후보 임계값과
    증강 추론을 적용한다. 후보 임계값은 자동 승인 기준과 별개다.
    """
    body = body or {}
    profile = body.get("profile", "balanced")
    if profile not in AUTOLABEL_PROFILES:
        raise HTTPException(400, f"profile은 {', '.join(sorted(AUTOLABEL_PROFILES))} 중 하나여야 합니다")
    try:
        candidate_conf = float(body.get("candidate_conf", 0.10))
    except (TypeError, ValueError):
        raise HTTPException(400, "candidate_conf는 0~1 사이 숫자여야 합니다")
    if not math.isfinite(candidate_conf) or not 0 < candidate_conf < 1:
        raise HTTPException(400, "candidate_conf는 0~1 사이 숫자여야 합니다")
    return profile, candidate_conf


def draft_engine(body: dict | None) -> str:
    """초안 엔진 — 'sam3'은 사용자가 SAM 3만 쓰기로 고른 경우다."""
    engine = (body or {}).get("engine", "auto")
    if engine == "sam3" and not ml.sam3_available():
        # 조용히 다른 모델로 바꾸면 'SAM 3만'이라는 선택이 거짓이 된다.
        raise HTTPException(400, "SAM 3 가중치(models/sam3.pt)가 없습니다")
    return engine


def detect_auto(pid: int, image: Image.Image, ontology: list, engine: str = "auto",
                 profile: str = "balanced", candidate_conf: float = 0.10,
                 class_routes: dict[str, str] | None = None):
    """엔진 라우팅: 활성 학생 모델 우선, 없으면 파운데이션.

    온톨로지에 '부모.자식' 표기가 있으면 part 캐스케이드까지 수행한다.
    반환: (검출, 사용 엔진)
    """
    parent_onto, parts_by_parent = parts.parse_ontology(ontology)
    # 고해상도 이미지는 타일링으로 작은 객체 회수율을 올린다 (SAHI 패턴)
    use_tiles = tiling.should_tile(image)
    student = train.active_model(pid) if engine in ("auto", "student") else None
    if student:
        recall = profile == "recall"
        student_ontology = ([{**c, "threshold": min(float(c.get("threshold", 0.35)),
                                                     candidate_conf)} for c in ontology]
                            if recall else ontology)
        detect_student = lambda im: ml.detect_student(  # noqa: E731
            im, student, student_ontology, augment=recall)
        dets = (tiling.detect_tiled(image, detect_student)
                if use_tiles else detect_student(image))
        used = f"student(mAP50 {student['map50']})" + ("+tiled" if use_tiles else "")
        if recall:
            used += f"+recall(conf {candidate_conf:g},TTA)"
        # 학생 모델이 part까지 학습했으면 캐스케이드 불필요
        if parts_by_parent and not any("." in d["class_name"] for d in dets):
            dets = dets + parts.detect_with_parts(image, ontology, dets)
            used += "+parts"
        for det in dets:
            det["meta"] = {**(det.get("meta") or {}), "model_id": student["id"]}
        return dets, used

    # 파운데이션 추론·장애 폴백·클래스별 경로 선택은 한 모듈에서 관리한다.
    # main은 학생 모델/part/저장 파이프라인만 조정한다.
    if engine == "auto":
        engine = foundation.settled_engine(class_routes or {})
    onto_use = parent_onto or ontology
    dets, used = foundation.detect(
        image, onto_use, engine=engine, class_routes=class_routes)
    if parts_by_parent:
        dets = dets + parts.detect_with_parts(image, ontology, dets)
        used += "+parts"
    return dets, used


def batch_verdict(job: dict, total: int, ontology: list[str] | None = None) -> dict:
    """배치 결과를 읽고 다음에 뭘 해야 하는지 정한다.

    제로샷이 특수 도메인에서 거의 못 잡는 건 정상이다(README 참조). 문제는
    그때 앱이 아무 말도 안 해서, 사용자가 빈 캔버스를 보며 도구가 고장난
    줄 안다는 것이다. 검출률을 근거로 다음 수를 지정해준다.
    """
    hit, found = job.get("hit", 0), job.get("found", 0)
    class_counts = job.get("class_counts") or {}
    large_boxes = job.get("large_boxes", 0)
    ontology = ontology or []
    rate = hit / max(total, 1)
    diagnostics = {
        "class_counts": class_counts,
        "missing_classes": [name for name in ontology if not class_counts.get(name)],
        "large_boxes": large_boxes,
        "agreement_counts": job.get("agreement_counts") or {},
        "engine_plan": job.get("engine_plan") or {},
    }
    agreement = diagnostics["agreement_counts"]
    ensemble_total = sum(agreement.values())
    consensus = agreement.get("consensus", 0)
    solo = agreement.get("sam3_only", 0) + agreement.get("gdino_only", 0)
    hidden = job.get("hidden", 0)
    ensemble_advice = (f" 비교한 사진에서 두 모델이 함께 찾은 박스는 {consensus}개, "
                       f"한 모델만 찾은 박스는 {solo}개입니다."
                       + (f" 이 중 {hidden}개는 초안에 넣지 않고 비교에만 씁니다." if hidden else "")
                       if ensemble_total else "")
    plan = diagnostics["engine_plan"]
    both = plan.get("both_engine_images", 0)
    # 왜 일부만 두 엔진을 돌렸는지 사용자에게 그대로 알린다 — 숨은 자동 전환이
    # 아니라 정해진 예산이라는 것이 읽혀야 한다.
    plan_advice = (f" {total}장 중 {both}장은 비교용으로 두 모델을 모두 돌렸습니다"
                   f"(앞 {plan.get('seed_target', 0)}장 + 이후 "
                   f"{plan.get('explore_every', 0)}장마다 1장)."
                   if both and both < total else "")
    if hit == 0:
        return {"verdict": "empty", **diagnostics, "advice":
                "한 장도 못 찾았습니다. 검출 프롬프트를 영어로 바꾸거나 "
                "'프롬프트 실험'으로 후보를 비교해 보세요. 그래도 안 되면 직접 "
                "몇 장 그린 뒤 전용 모델을 학습시키는 편이 빠릅니다."
                + (f" 비교용으로 돌린 Grounding DINO는 {hidden}개를 찾았습니다. 직접 그려 "
                   f"{foundation.MIN_REVIEWED_IMAGES}장을 승인하면 더 맞는 모델로 바꿉니다."
                   if hidden else "")}

    # '무언가를 찾은 비율'은 정확도가 아니다. 실제 철강 표면 테스트에서는
    # 22/30장 검출로 종전 판정은 good이었지만, 정답과 클래스+IoU50가 맞은
    # 박스는 7/55뿐이었다. 정답 라벨 없이도 드러나는 붕괴 신호를 함께 본다.
    warnings = []
    enough_to_compare = found >= max(10, len(ontology) * 2)
    if enough_to_compare and diagnostics["missing_classes"]:
        names = ", ".join(diagnostics["missing_classes"][:4])
        suffix = " 외" if len(diagnostics["missing_classes"]) > 4 else ""
        warnings.append(f"한 번도 나온 적 없는 클래스: {names}{suffix}")
    if found >= 10 and large_boxes / max(found, 1) >= 0.15:
        warnings.append(f"화면의 80% 이상을 덮는 큰 박스 {large_boxes}개")
    if enough_to_compare and len(class_counts) >= 1 and len(ontology) >= 2:
        dominant_name, dominant_count = max(class_counts.items(), key=lambda item: item[1])
        if dominant_count / max(sum(class_counts.values()), 1) >= 0.75:
            warnings.append(f"{dominant_name} 한 클래스에 예측이 과도하게 몰림")
    # 합의가 낮다고 초안이 나쁜 것은 아니다. 서명 8장은 SAM3가 전부 맞혔는데
    # GDINO가 엉뚱한 곳을 잡아 합의가 2/13이었다. 경고 대신 확인만 권한다.
    if ensemble_total >= 10 and consensus / ensemble_total < 0.25:
        ensemble_advice += " 두 모델의 의견이 많이 달랐으니 처음 몇 장은 꼼꼼히 확인하세요."

    if rate >= 0.7 and not warnings:
        return {"verdict": "good", **diagnostics,
                "advice": f"{total}장 중 {hit}장에서 검출 · 박스 {found}개."
                          f"{plan_advice}{ensemble_advice} 리뷰를 시작하세요."}

    if warnings:
        return {"verdict": "partial", **diagnostics, "warnings": warnings,
                "advice": f"{total}장 중 {hit}장에서 {found}개를 찾았지만 품질 경고가 있습니다: "
                          f"{' · '.join(warnings)}. 검출률만으로 정확하다고 보지 말고, "
                          "클래스별 대표 이미지를 먼저 확인한 뒤 프롬프트를 조정하거나 "
                          f"직접 라벨로 전용 모델을 학습하세요.{plan_advice}{ensemble_advice}"}
    # 중간 커버리지는 단정하지 않는다 — 대상이 없는 이미지가 섞인 데이터셋에선
    # 낮은 검출률이 정답이다 (실측: 개 9장+비개 6장에서 9/15 검출 = 만점인데
    # "제로샷 약함"으로 오판해 프롬프트 실험·수동 라벨로 오도했다)
    return {"verdict": "partial", "advice":
            f"{total}장 중 {hit}장에서 검출({found}개). 못 찾은 {total - hit}장에 실제로 "
            "대상이 없다면 정상입니다 — 빈 이미지 몇 장을 열어 누락인지 확인하세요. "
            "누락이 많으면 '프롬프트 실험'으로 표현을 고르거나, 직접 라벨 수십 장으로 "
            f"전용 모델을 학습시키면 급격히 좋아집니다.{plan_advice}{ensemble_advice}", **diagnostics}


def box_area_ratio(bbox: list[float], image: Image.Image) -> float:
    """DB 표준 bbox([x, y, width, height])가 이미지에서 차지하는 비율."""
    _x, _y, width, height = bbox
    return max(0, width) * max(0, height) / max(image.width * image.height, 1)


def run_batch(pid: int, image_ids: list[int], ontology: list[dict], masks: bool,
               profile: str = "balanced", candidate_conf: float = 0.10,
               engine: str = "auto"):
    found = hit = saved = suppressed = large_boxes = replaced = hidden = 0
    class_counts: dict[str, int] = {}
    agreement_totals = {"consensus": 0, "sam3_only": 0, "gdino_only": 0}
    has_student = train.active_model(pid) is not None
    conn = get_db()
    learned_profile = foundation.build_profile(conn, pid, ontology)
    class_routes = foundation.useful_routes(learned_profile)
    # 전용 모델이 있으면 파운데이션을 안 쓰고, SAM3가 없으면 고를 것이 없다.
    # 둘 다 아닐 때만 seed/재탐색 스케줄이 의미를 갖는다.
    # 사용자가 SAM 3만 고르면 전용 모델과 교차 검출을 모두 건너뛴다.
    fixed_engine = ("sam3" if engine == "sam3" else
                    "auto" if has_student else
                    None if ml.sam3_available() else "foundation")
    settled = foundation.settled_engine(class_routes)
    seeded = 0 if fixed_engine else learned_profile["comparison_images"]
    both_runs = 0

    def _engine_plan(both: int) -> dict:
        """이번 배치가 엔진을 어떻게 배분했는지 — UI가 그대로 보여준다."""
        return {"mode": fixed_engine or settled, "both_engine_images": both,
                "seeded_before": seeded, "seed_target": ensemble.SEED_IMAGES,
                "explore_every": ensemble.EXPLORE_EVERY}

    try:
        for n, iid in enumerate(image_ids, 1):
            image = Image.open(image_path(iid)).convert("RGB")
            engine_mode = fixed_engine or ensemble.batch_engine(
                n - 1, settled, seeded)
            dets, used_engine = detect_auto(
                pid, image, ontology, engine=engine_mode,
                profile=profile, candidate_conf=candidate_conf,
                class_routes=class_routes if engine_mode == "routed" else None)
            # 사람이 후보를 삭제하거나 박스를 고쳐도 원본 예측은 감사 테이블에
            # 남는다. 승인이 끝난 표본부터 다음 배치의 클래스별 경로에 반영된다.
            foundation.replace_audit(conn, pid, iid, dets, used_engine, ontology)
            both_runs += used_engine.startswith("ensemble(")
            replaced += engine == "sam3" and not used_engine.startswith("sam3")
            raw_agreement = ensemble.agreement_counts(dets)
            for key, value in raw_agreement.items():
                agreement_totals[key] += value
            # 부위는 부모 박스를 따라간다. 걸러내면 순번이 밀리므로 부모를 직접 잇는다.
            parents = {id(d): dets[d["_parent_index"]] for d in dets if "_parent_index" in d}
            visible = foundation.shown(dets, class_routes)
            alive = {id(d) for d in visible}
            visible = [d for d in visible if id(d) not in parents or id(parents[id(d)]) in alive]
            hidden += len(dets) - len(visible)
            dets = visible
            detected_count = len(dets)
            # 재실행은 낡은 모델 초안만 교체한다. 사람이 직접 만들거나 고친
            # 같은 클래스 박스는 정답으로 보고, 겹치는 새 초안을 추가하지 않는다.
            trusted = [row_to_dict(r) for r in conn.execute(
                "SELECT * FROM annotations WHERE image_id=? AND source!='model'", (iid,))]
            dets, n_suppressed = tiling.suppress_trusted_overlaps(dets, trusted)
            suppressed += n_suppressed
            for det in dets:
                name = det["class_name"]
                class_counts[name] = class_counts.get(name, 0) + 1
                large_boxes += int(box_area_ratio(det["bbox"], image) >= 0.80)
            rles = ml.boxes_to_masks(image, [d["bbox"] for d in dets]) if masks else []
            conn.execute(
                "DELETE FROM annotations WHERE image_id=? AND source='model'", (iid,))
            # 부모 먼저 저장하고 그 id를 part에 연결 (계층 라벨)
            saved_ids: dict[int, int] = {}
            for i, d in enumerate(dets):
                cur = conn.execute(
                    "INSERT INTO annotations (image_id, class_name, bbox, segmentation, "
                    "confidence, parent_annotation_id, source, meta) VALUES (?,?,?,?,?,?,?,?)",
                    (iid, d["class_name"], json.dumps(d["bbox"]),
                     json.dumps(rles[i]) if i < len(rles) else None,
                     d["confidence"],
                     saved_ids.get(id(parents.get(id(d)))),
                     "model",
                     json.dumps({**(d.get("meta") or {}), "engine": used_engine,
                                 "profile": profile, "ontology": ontology})))
                saved_ids[id(d)] = cur.lastrowid
            # 명시 재실행으로 승인 이미지를 골랐더라도 새 모델 초안을 승인 상태로
            # 남기면 학습 정답으로 즉시 오염된다. 처리한 이미지는 항상 다시 검수한다.
            conn.execute("DELETE FROM image_reviews WHERE image_id=?", (iid,))
            conn.execute("UPDATE images SET status='prelabeled',review_source=NULL WHERE id=?", (iid,))
            conn.commit()
            found += detected_count
            hit += 1 if detected_count else 0
            saved += len(dets)
            jobs.update("autolabel", pid, done=n, total=len(image_ids),
                        found=found, saved=saved, hit=hit,
                        class_counts=class_counts, large_boxes=large_boxes,
                        agreement_counts=agreement_totals, hidden=hidden,
                        engine_plan=_engine_plan(both_runs),
                        suppressed_human_overlap=suppressed)
        verdict = batch_verdict(
            {"found": found, "hit": hit, "class_counts": class_counts,
             "large_boxes": large_boxes, "agreement_counts": agreement_totals, "hidden": hidden,
             "engine_plan": _engine_plan(both_runs)},
            len(image_ids), [item["name"] for item in ontology])
        if suppressed:
            verdict["advice"] += f" 사람 라벨과 겹친 중복 {suppressed}개는 저장하지 않았습니다."
        if replaced:
            verdict["advice"] += f" SAM 3가 실패한 {replaced}장은 Grounding DINO로 대신 찾았습니다."
        jobs.update("autolabel", pid, status="completed", profile=profile,
                    found=found, saved=saved, hit=hit,
                    foundation_profile=foundation.build_profile(conn, pid, ontology),
                    suppressed_human_overlap=suppressed, **verdict)
    except Exception as e:  # 잡 실패를 상태로 노출
        jobs.update("autolabel", pid, status="failed", error=str(e))
    finally:
        conn.close()
