"""외부에서 학습한 모델 묶음의 검사, 성능 판정, 저장.

묶음은 신뢰하지 않는 입력이다. 압축 구조와 크기, 클래스, 성능표를 모두
통과한 뒤에만 models 폴더에 넣는다.
"""
import hashlib
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from fastapi import HTTPException

from server import train
from server.db import get_db
from server.storage import MODELS_DIR

MODEL_BUNDLE_SCHEMA = 1

MODEL_QUALITY_FLOOR = 0.30

MODEL_CLASS_QUALITY_FLOOR = 0.10

MIN_CLASS_TEST_INSTANCES = 2

MAX_MODEL_BYTES = 512 * 1024 * 1024

MAX_MANIFEST_BYTES = 256 * 1024

MAX_BUNDLE_MEMBERS = 20


def model_metric(value, field: str) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise HTTPException(400, f"{field}는 0~1 사이 숫자여야 합니다")
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise HTTPException(400, f"{field}는 0~1 사이 숫자여야 합니다")
    return result


def _model_class_metrics(value) -> dict | None:
    """검증 번들의 클래스별 홀드아웃 지표를 작은 안전한 계약으로 정규화한다."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise HTTPException(400, "class_metrics는 클래스별 성능 객체여야 합니다")
    cleaned = {}
    for name, row in value.items():
        if not isinstance(name, str) or not 0 < len(name) <= 120 or not isinstance(row, dict):
            raise HTTPException(400, "class_metrics 형식이 올바르지 않습니다")
        instances = row.get("test_instances")
        if isinstance(instances, bool) or not isinstance(instances, int) or instances < 0:
            raise HTTPException(400, f"class_metrics.{name}.test_instances는 0 이상 정수여야 합니다")
        cleaned[name] = {
            "test_map50": model_metric(row.get("test_map50"),
                                          f"class_metrics.{name}.test_map50"),
            "test_map50_95": model_metric(row.get("test_map50_95"),
                                             f"class_metrics.{name}.test_map50_95"),
            "test_instances": instances,
        }
    return cleaned


def model_quality(metrics: dict, split_counts: dict, class_metrics: dict | None = None,
                   classes: list[str] | None = None) -> tuple[str, str]:
    """학습 성공과 전문 검증을 분리한다. 낮은 점수는 절대 자동 적용하지 않는다."""
    val_map50 = model_metric(metrics.get("val_map50"), "val_map50")
    test_map50 = model_metric(metrics.get("test_map50"), "test_map50")
    test_images = int(split_counts.get("test", 0) or 0)
    if test_images >= train.MIN_TEST and test_map50 is not None:
        if test_map50 < MODEL_QUALITY_FLOOR:
            return "failed", f"홀드아웃 mAP50 {test_map50:.3f}가 품질 하한 {MODEL_QUALITY_FLOOR:.2f} 미만입니다"
        if class_metrics is not None and classes:
            weak = [(name, class_metrics[name]["test_map50"])
                    for name in classes if name in class_metrics
                    and class_metrics[name]["test_instances"] >= MIN_CLASS_TEST_INSTANCES
                    and class_metrics[name]["test_map50"] is not None
                    and class_metrics[name]["test_map50"] < MODEL_CLASS_QUALITY_FLOOR]
            if weak:
                detail = ", ".join(f"{name} {score:.3f}" for name, score in weak)
                return "failed", (f"취약 클래스 홀드아웃 mAP50이 {MODEL_CLASS_QUALITY_FLOOR:.2f} 미만입니다: "
                                  f"{detail}")
            unsupported = [name for name in classes if name not in class_metrics
                           or class_metrics[name]["test_instances"] < MIN_CLASS_TEST_INSTANCES
                           or class_metrics[name]["test_map50"] is None]
            if unsupported:
                return "unverified", ("클래스별 홀드아웃 근거가 부족합니다: "
                                      + ", ".join(unsupported))
        return "verified", f"독립 홀드아웃 {test_images}장에서 품질 하한을 통과했습니다"
    if val_map50 is None:
        return "unverified", "성능표가 없어 적용 전 검증이 필요합니다"
    if val_map50 < MODEL_QUALITY_FLOOR:
        return "failed", f"validation mAP50 {val_map50:.3f}가 품질 하한 {MODEL_QUALITY_FLOOR:.2f} 미만입니다"
    return "provisional", "validation은 통과했지만 충분한 독립 홀드아웃이 없어 실험 모델입니다"


def project_model_classes(pid: int) -> tuple[list[str], str]:
    conn = get_db()
    row = conn.execute("SELECT name, ontology FROM projects WHERE id=?", (pid,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, "프로젝트 없음")
    ontology = json.loads(row["ontology"] or "[]")
    names = [c.get("name") for c in ontology
             if isinstance(c, dict) and isinstance(c.get("name"), str) and c["name"]]
    return names, row["name"]


def validate_model_classes(expected: list[str], actual) -> list[str]:
    if not isinstance(actual, list) or not actual or not all(
            isinstance(name, str) and 0 < len(name) <= 120 for name in actual):
        raise HTTPException(400, "모델 클래스명 목록이 올바르지 않습니다")
    if actual != expected:
        raise HTTPException(400, "모델 클래스 순서가 프로젝트와 다릅니다 — "
                            f"프로젝트 {expected}, 모델 {actual}")
    return actual


def quality_from_model(model: dict) -> str:
    meta = model.get("meta") or {}
    if meta.get("quality_status"):
        return meta["quality_status"]
    score = model.get("test_map50")
    if score is not None:
        return "verified" if score >= MODEL_QUALITY_FLOOR else "failed"
    score = model.get("map50")
    if score is not None:
        return "provisional" if score >= MODEL_QUALITY_FLOOR else "failed"
    return "unverified"


def safe_bundle_files(path: Path) -> tuple[dict, str]:
    """번들 메타와 모델 멤버를 검증한다. 디스크에 풀지 않아 zip-slip을 없앤다."""
    try:
        with zipfile.ZipFile(path) as z:
            infos = [info for info in z.infolist() if not info.is_dir()]
            if not infos or len(infos) > MAX_BUNDLE_MEMBERS:
                raise HTTPException(400, f"모델 번들은 파일 {MAX_BUNDLE_MEMBERS}개 이하여야 합니다")
            total = 0
            for info in infos:
                normalized = info.filename.replace("\\", "/")
                member = PurePosixPath(normalized)
                unix_mode = (info.external_attr >> 16) & 0o170000
                if (not normalized or "\x00" in normalized or member.is_absolute()
                        or ".." in member.parts or (member.parts and ":" in member.parts[0])
                        or unix_mode == 0o120000):
                    raise HTTPException(400, f"안전하지 않은 번들 경로입니다: {info.filename}")
                total += info.file_size
                if info.file_size > MAX_MODEL_BYTES or total > MAX_MODEL_BYTES + MAX_MANIFEST_BYTES:
                    raise HTTPException(400, "모델 번들의 압축 해제 크기가 제한을 넘습니다")
            manifests = [i for i in infos if PurePosixPath(i.filename).name == "autolabel-model.json"]
            models = [i for i in infos if PurePosixPath(i.filename).suffix.lower() == ".pt"]
            if len(manifests) != 1 or len(models) != 1:
                raise HTTPException(400, "번들에는 best.pt와 autolabel-model.json이 각각 하나 필요합니다")
            if manifests[0].file_size > MAX_MANIFEST_BYTES:
                raise HTTPException(400, "모델 성능표가 너무 큽니다")
            try:
                manifest = json.loads(z.read(manifests[0]).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise HTTPException(400, "autolabel-model.json 형식이 올바르지 않습니다")
    except zipfile.BadZipFile:
        raise HTTPException(400, "손상된 모델 번들입니다")
    if not isinstance(manifest, dict) or manifest.get("schema_version") != MODEL_BUNDLE_SCHEMA:
        raise HTTPException(400, f"지원하는 모델 번들 schema_version은 {MODEL_BUNDLE_SCHEMA}입니다")
    counts = manifest.get("split_counts")
    if not isinstance(counts, dict):
        raise HTTPException(400, "split_counts가 필요합니다")
    split_counts = {}
    for split in ("train", "val", "test"):
        value = counts.get(split)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise HTTPException(400, f"split_counts.{split}은 0 이상 정수여야 합니다")
        split_counts[split] = value
    approved = manifest.get("approved_images")
    if isinstance(approved, bool) or not isinstance(approved, int) or approved <= 0:
        raise HTTPException(400, "approved_images는 1 이상 정수여야 합니다")
    if approved != sum(split_counts.values()):
        raise HTTPException(400, "approved_images와 train/val/test 합계가 다릅니다")
    metrics = manifest.get("metrics")
    if not isinstance(metrics, dict):
        raise HTTPException(400, "metrics가 필요합니다")
    clean_metrics = {key: model_metric(metrics.get(key), key) for key in (
        "val_map50", "val_map50_95", "test_map50", "test_map50_95")}
    clean_class_metrics = _model_class_metrics(manifest.get("class_metrics"))
    architecture = manifest.get("architecture")
    if not isinstance(architecture, str) or not 0 < len(architecture) <= 80:
        raise HTTPException(400, "architecture가 올바르지 않습니다")
    epochs = manifest.get("epochs_requested")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= 500:
        raise HTTPException(400, "epochs_requested는 1~500 사이 정수여야 합니다")
    clean = {
        "schema_version": MODEL_BUNDLE_SCHEMA,
        "classes": manifest.get("classes"),
        "architecture": architecture,
        "approved_images": approved,
        "split_counts": split_counts,
        "epochs_requested": epochs,
        "metrics": clean_metrics,
        "class_metrics": clean_class_metrics,
    }
    return clean, models[0].filename


def store_model(pid: int, source, *, bundle: Path | None = None) -> Path:
    """사용자 다운로드 경로에 의존하지 않도록 모델을 앱 관리 디렉터리에 복사한다."""
    target_dir = MODELS_DIR / str(pid)
    target_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".model-", suffix=".part", dir=target_dir)
    digest = hashlib.sha256()
    total = 0
    try:
        with os.fdopen(fd, "wb") as out:
            if bundle is None:
                stream_ctx = open(source, "rb")
            else:
                archive = zipfile.ZipFile(bundle)
                stream_ctx = archive.open(source)
            try:
                while True:
                    chunk = stream_ctx.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_MODEL_BYTES:
                        raise HTTPException(400, "모델 파일이 512MB 제한을 넘습니다")
                    digest.update(chunk)
                    out.write(chunk)
            finally:
                stream_ctx.close()
                if bundle is not None:
                    archive.close()
        if total == 0:
            raise HTTPException(400, "모델 파일이 비어 있습니다")
        destination = target_dir / f"{digest.hexdigest()[:20]}.pt"
        if destination.exists():
            os.unlink(tmp_name)
        else:
            os.replace(tmp_name, destination)
        return destination
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
