"""전용 모델 — 학습, 가져오기, 적용."""
import json
import os
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import FileResponse

from server import train
from server.db import get_db, row_to_dict
from server.model_bundle import (
    MAX_MODEL_BYTES,
    model_metric,
    model_quality,
    project_model_classes,
    quality_from_model,
    safe_bundle_files,
    store_model,
    validate_model_classes,
)
from server.storage import DATA_ROOT

router = APIRouter()


@router.post("/api/projects/{pid}/models/import")
def import_model(pid: int, body: dict):
    """Colab 번들 또는 외부 .pt를 검증·보관한다. 등록과 적용은 별도 결정이다."""
    raw_path = body.get("path") if isinstance(body, dict) else None
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise HTTPException(400, "모델 경로가 필요합니다")
    path = Path(raw_path).expanduser()
    if not path.is_file():
        raise HTTPException(400, f"모델 파일 없음: {path}")
    if path.stat().st_size > MAX_MODEL_BYTES:
        raise HTTPException(400, "모델 파일이 512MB 제한을 넘습니다")
    source_name = Path(body.get("_source_name") or path.name).name
    expected_names, _project_name = project_model_classes(pid)

    if path.suffix.lower() == ".zip":
        manifest, model_member = safe_bundle_files(path)
        names = validate_model_classes(expected_names, manifest["classes"])
        class_metrics = manifest["class_metrics"]
        if class_metrics is not None and not set(class_metrics).issubset(names):
            raise HTTPException(400, "class_metrics에 프로젝트에 없는 클래스가 있습니다")
        metrics = manifest["metrics"]
        split_counts = manifest["split_counts"]
        train_images = manifest["approved_images"]
        arch = manifest["architecture"]
        stored_path = store_model(pid, model_member, bundle=path)
        bundle_meta = {"schema_version": manifest["schema_version"],
                       "epochs_requested": manifest["epochs_requested"],
                       "source_bundle": source_name}
    elif path.suffix.lower() == ".pt":
        names = body.get("names")
        if not names:
            try:
                from ultralytics import YOLO

                m = YOLO(str(path))
                names = [m.names[i] for i in sorted(m.names)]
            except Exception as e:
                raise HTTPException(400, f"클래스명 자동 추출 실패 — names를 넘겨주세요 ({e})")
        names = validate_model_classes(expected_names, names)
        metrics = {
            "val_map50": model_metric(body.get("map50"), "map50"),
            "val_map50_95": model_metric(body.get("map50_95"), "map50_95"),
            "test_map50": model_metric(body.get("test_map50"), "test_map50"),
            "test_map50_95": model_metric(body.get("test_map50_95"), "test_map50_95"),
        }
        class_metrics = None
        try:
            train_images = int(body.get("train_images", 0))
        except (TypeError, ValueError):
            raise HTTPException(400, "train_images는 0 이상 정수여야 합니다")
        if train_images < 0:
            raise HTTPException(400, "train_images는 0 이상 정수여야 합니다")
        split_counts = {"train": train_images, "val": 0, "test": 0}
        arch = body.get("arch", "external")
        stored_path = store_model(pid, path)
        bundle_meta = {"source_file": source_name}
    else:
        raise HTTPException(400, "지원 형식은 Colab 모델 번들(.zip) 또는 YOLO 모델(.pt)입니다")

    quality_status, quality_reason = model_quality(
        metrics, split_counts, class_metrics, names)
    activate = bool(body.get("activate", False))
    if activate and quality_status in {"failed", "unverified"} and not body.get("force"):
        raise HTTPException(409, f"모델 품질 검증을 통과하지 못해 적용할 수 없습니다: {quality_reason}")
    meta = {
        "arch": arch,
        "names": names,
        "imported": True,
        "quality_status": quality_status,
        "quality_reason": quality_reason,
        "metrics": metrics,
        "class_metrics": class_metrics,
        "split_counts": split_counts,
        **bundle_meta,
    }
    conn = get_db()
    if activate:
        conn.execute("UPDATE models SET active=0 WHERE project_id=?", (pid,))
    cur = conn.execute(
        "INSERT INTO models (project_id, path, map50, test_map50, train_images, active, meta) "
        "VALUES (?,?,?,?,?,?,?)",
        (pid, str(stored_path), metrics["val_map50"], metrics["test_map50"], train_images,
         int(activate), json.dumps(meta, ensure_ascii=False)))
    mid = cur.lastrowid
    conn.commit()
    conn.close()
    return {"ok": True, "id": mid, "names": names, "active": activate,
            "quality_status": quality_status, "quality_reason": quality_reason,
            "metrics": metrics, "class_metrics": class_metrics,
            "split_counts": split_counts, "path": str(stored_path)}


@router.post("/api/projects/{pid}/models/import-upload")
async def import_model_upload(pid: int, file: UploadFile):
    """브라우저 파일 선택으로 받은 모델을 임시 보관한 뒤 기존 검증 경로로 넘긴다."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".zip", ".pt"}:
        raise HTTPException(400, "지원 형식은 Colab 모델 번들(.zip) 또는 YOLO 모델(.pt)입니다")
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".model-upload-", suffix=suffix, dir=DATA_ROOT)
    total = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_MODEL_BYTES:
                    raise HTTPException(400, "모델 파일이 512MB 제한을 넘습니다")
                out.write(chunk)
        if total == 0:
            raise HTTPException(400, "모델 파일이 비어 있습니다")
        return import_model(pid, {"path": tmp_name, "_source_name": file.filename})
    finally:
        await file.close()
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


@router.get("/api/projects/{pid}/model")
def download_model(pid: int):
    m = train.active_model(pid)
    if not m:
        raise HTTPException(404, "활성 전용 모델 없음")
    # 강제 적용한 외부 .pt는 성능표가 없을 수 있다. None을 소수점 형식으로
    # 만들다 다운로드가 500이 되지 않도록 상태를 정직하게 파일명에 남긴다.
    score = m.get("map50")
    metric = f"map{score:.3f}" if isinstance(score, (int, float)) else "unverified"
    return FileResponse(m["path"], filename=f"model_p{pid}_{metric}.pt")


@router.get("/api/projects/{pid}/models")
def list_models(pid: int):
    conn = get_db()
    rows = [row_to_dict(r) for r in conn.execute(
        "SELECT * FROM models WHERE project_id=? ORDER BY id DESC", (pid,))]
    conn.close()
    return rows


@router.post("/api/projects/{pid}/models/{mid}/activate")
def activate_model(pid: int, mid: int, force: bool = False):
    """이전 모델로 롤백 (성능 회귀 시)."""
    conn = get_db()
    # 대상 확인이 먼저다. 없는 id로 들어오면 전부 비활성화만 되고 아무것도
    # 활성화되지 않아, ok를 받고도 전용 모델이 사라진다 (오토라벨이 조용히 강등).
    target = conn.execute(
        "SELECT * FROM models WHERE id=? AND project_id=?", (mid, pid)).fetchone()
    if not target:
        conn.close()
        raise HTTPException(404, f"모델 {mid}이 프로젝트 {pid}에 없음")
    model = row_to_dict(target)
    quality = quality_from_model(model)
    if quality in {"failed", "unverified"} and not force:
        conn.close()
        reason = (model.get("meta") or {}).get("quality_reason") or "성능표가 없습니다"
        raise HTTPException(409, f"모델 품질 검증을 통과하지 못해 적용할 수 없습니다: {reason}")
    conn.execute("UPDATE models SET active=0 WHERE project_id=?", (pid,))
    conn.execute("UPDATE models SET active=1 WHERE id=?", (mid,))
    conn.commit()
    conn.close()
    return {"ok": True, "active_model_id": mid}


@router.post("/api/projects/{pid}/train")
def trigger_train(pid: int):
    return train.maybe_start_training(pid, force=True)


@router.get("/api/projects/{pid}/train/status")
def train_status(pid: int):
    return {"job": train.job_status(pid), "active_model": train.active_model(pid)}


@router.get("/api/projects/{pid}/train/readiness")
def train_readiness(pid: int):
    result = train.training_readiness(pid)
    if result is None:
        raise HTTPException(404, f"프로젝트 {pid} 없음")
    return result
