"""내려받기 — 라벨, 학습 데이터셋, Colab 노트북."""
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from server import train
from server.db import get_db, row_to_dict
from server.model_bundle import MODEL_BUNDLE_SCHEMA
from server.storage import row_image_path

router = APIRouter()


def _attachment(filename: str) -> str:
    """다운로드 파일명을 Content-Disposition 헤더로 안전하게 만든다.

    HTTP 헤더는 latin-1만 담을 수 있어 한글 프로젝트명을 그대로 넣으면
    UnicodeEncodeError로 500이 난다 — 한글 이름 프로젝트는 익스포트가 통째로
    막혔다. RFC 6266대로 ASCII 대체본과 UTF-8 원본을 함께 보낸다.
    """
    from urllib.parse import quote

    ascii_name = filename.encode("ascii", "replace").decode("ascii").replace("?", "_")
    return f"attachment; filename={ascii_name}; filename*=UTF-8''{quote(filename)}"


def _exportable_images(conn, pid: int, include_rejected: bool):
    """익스포트 대상 이미지.

    거부(rejected)는 "이 데이터는 쓰지 말라"는 표시다. 그런데 익스포트가
    상태를 보지 않아 거부한 이미지가 학습셋에 그대로 실려 나갔다.
    되살릴 필요가 있으면 include_rejected=1로 명시해야 한다.
    """
    if include_rejected:
        return conn.execute("SELECT * FROM images WHERE project_id=?", (pid,)).fetchall()
    return conn.execute(
        "SELECT * FROM images WHERE project_id=? AND status!='rejected'", (pid,)).fetchall()


@router.get("/api/projects/{pid}/export.zip")
def export_zip(pid: int, fmt: str = "yolo", include_rejected: bool = False):
    from starlette.background import BackgroundTask

    conn = get_db()
    proj = conn.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    ontology = json.loads(proj["ontology"])
    names = [c["name"] for c in ontology]
    cls_id = {n: i for i, n in enumerate(names)}
    images = _exportable_images(conn, pid, include_rejected)

    # zip을 RAM(BytesIO)에 통째로 만들면 메모리가 데이터셋 크기만큼 치솟는다 —
    # 이미지 항목은 DEFLATE로 거의 안 줄어들어 수만 장이면 수십 GB다 (OOM).
    # 디스크 임시파일에 쓰고 전송이 끝나면 지운다. 이미지는 이미 압축본이라
    # STORED로 넣어 CPU도 아낀다.
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    missing = 0  # 원본이 사라진 이미지 — 헤더로 알린다 (조용한 빈 zip 방지)
    skipped = 0  # 온톨로지에 없는 클래스의 라벨 — 오라벨 대신 제외하고 알린다
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        if fmt == "yolo":
            z.writestr("data.yaml",
                       f"path: .\ntrain: images\nval: images\nnames: {json.dumps(names)}\n")
            for im in images:
                fname = f"{im['id']}_{im['file_name']}"
                src = row_image_path(im)
                if not src.exists():
                    missing += 1
                    continue
                z.write(src, f"images/{fname}", compress_type=zipfile.ZIP_STORED)
                lines = []
                for a in conn.execute(
                        "SELECT * FROM annotations WHERE image_id=?", (im["id"],)):
                    d = row_to_dict(a)
                    if d["class_name"] not in cls_id:
                        skipped += 1
                        continue
                    x, y, w, h = d["bbox"]
                    lines.append(
                        f"{cls_id[d['class_name']]} "
                        f"{(x + w / 2) / im['width']:.6f} {(y + h / 2) / im['height']:.6f} "
                        f"{w / im['width']:.6f} {h / im['height']:.6f}")
                z.writestr(f"labels/{Path(fname).stem}.txt", "\n".join(lines))
        else:  # coco
            coco = export(pid, fmt="coco", include_rejected=include_rejected)
            skipped = coco.pop("skipped_unknown_class", 0)  # 표준 COCO 키가 아니라 뺀다
            # 여러 폴더를 한 프로젝트로 임포트하면 동명 파일이 생긴다. zip 안에서
            # 덮어쓰이지 않게 id를 붙이고, json의 file_name도 같이 맞춘다.
            for entry in coco.get("images", []):
                entry["file_name"] = f"{entry['id']}_{entry['file_name']}"
            z.writestr("annotations.json", json.dumps(coco, ensure_ascii=False))
            for im in images:
                src = row_image_path(im)
                if src.exists():
                    z.write(src, f"images/{im['id']}_{im['file_name']}",
                            compress_type=zipfile.ZIP_STORED)
                else:
                    missing += 1
    conn.close()
    tmp.close()
    return FileResponse(
        tmp.name, media_type="application/zip",
        headers={"Content-Disposition": _attachment(f"{proj['name']}_{fmt}.zip"),
                 "X-Images-Exported": str(len(images) - missing),
                 "X-Images-Missing": str(missing),
                 "X-Annotations-Skipped": str(skipped)},
        background=BackgroundTask(os.unlink, tmp.name))


@router.get("/api/projects/{pid}/export")
def export(pid: int, fmt: str = "coco", include_rejected: bool = False):
    conn = get_db()
    proj = conn.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    ontology = json.loads(proj["ontology"])
    cat_id = {c["name"]: i + 1 for i, c in enumerate(ontology)}
    images = _exportable_images(conn, pid, include_rejected)

    # 온톨로지에 없는 클래스(이름 변경·삭제 뒤 남은 옛 라벨)는 건너뛴다.
    # 예전엔 yolo가 class 0으로, coco가 category_id 0으로 조용히 오라벨해
    # 이 파일로 학습한 외부 모델이 엉뚱한 클래스를 배웠다.
    if fmt == "coco":
        out = {
            "images": [], "annotations": [],
            "categories": [{"id": i + 1, "name": c["name"]} for i, c in enumerate(ontology)],
            "skipped_unknown_class": 0,
        }
        aid = 0
        for im in images:
            out["images"].append({
                "id": im["id"], "file_name": im["file_name"],
                "width": im["width"], "height": im["height"]})
            for a in conn.execute(
                    "SELECT * FROM annotations WHERE image_id=?", (im["id"],)):
                d = row_to_dict(a)
                if d["class_name"] not in cat_id:
                    out["skipped_unknown_class"] += 1
                    continue
                aid += 1
                out["annotations"].append({
                    "id": aid, "image_id": im["id"],
                    "category_id": cat_id[d["class_name"]],
                    "bbox": d["bbox"], "area": d["bbox"][2] * d["bbox"][3],
                    "segmentation": d.get("segmentation"), "iscrowd": 0,
                    "score": d.get("confidence"), "source": d["source"]})
        conn.close()
        return out

    if fmt == "yolo":
        files = {}
        for im in images:
            lines = []
            for a in conn.execute(
                    "SELECT * FROM annotations WHERE image_id=?", (im["id"],)):
                d = row_to_dict(a)
                if d["class_name"] not in cat_id:
                    continue
                x, y, w, h = d["bbox"]
                lines.append(
                    f"{cat_id[d['class_name']] - 1} "
                    f"{(x + w / 2) / im['width']:.6f} {(y + h / 2) / im['height']:.6f} "
                    f"{w / im['width']:.6f} {h / im['height']:.6f}")
            files[Path(im["file_name"]).stem + ".txt"] = "\n".join(lines)
        conn.close()
        return files

    conn.close()
    raise HTTPException(400, "fmt는 coco 또는 yolo")


@router.get("/api/projects/{pid}/training-dataset.zip")
def training_dataset_zip(pid: int):
    """Colab/외부 학습 전용 데이터셋.

    일반 익스포트는 전달·백업 용도라 리뷰 전 이미지도 포함할 수 있다. 학습
    레인에서는 승인 완료 이미지에 한정하고, 로컬 학습과 동일한 고정
    train/val/test 분할을 써야 사람 검수가 끝나지 않은 초안과 평가 누출이
    모델에 들어가지 않는다.
    """
    from starlette.background import BackgroundTask

    conn = get_db()
    proj = conn.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    if not proj:
        conn.close()
        raise HTTPException(404, "프로젝트 없음")
    approved = conn.execute(
        "SELECT COUNT(*) c FROM images WHERE project_id=? AND status='approved'",
        (pid,)).fetchone()["c"]
    ontology = json.loads(proj["ontology"])
    conn.close()
    if not ontology:
        raise HTTPException(400, "학습 전에 클래스를 하나 이상 정의하세요")
    if not approved:
        raise HTTPException(400, "승인된 학습 이미지가 없습니다")

    temp_root = Path(tempfile.mkdtemp(prefix=f"autolabel-p{pid}-train-"))
    dataset = temp_root / "dataset"
    archive = temp_root / "approved-training.zip"
    try:
        train._export_yolo_dataset(pid, dataset)
        # 워커에서는 절대경로가 편하지만 다운로드 패키지는 다른 머신에서
        # 풀리므로 이동 가능한 상대경로여야 한다. 분할 경로는 그대로 보존한다.
        yaml_path = dataset / "data.yaml"
        yaml_text = yaml_path.read_text()
        yaml_path.write_text("path: .\n" + "\n".join(yaml_text.splitlines()[1:]) + "\n")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(dataset.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(dataset))
    except Exception:
        shutil.rmtree(temp_root, ignore_errors=True)
        raise

    split_counts = {
        split: len(list((dataset / "images" / split).glob("*")))
        for split in ("train", "val", "test")
    }
    return FileResponse(
        archive, media_type="application/zip",
        headers={
            "Content-Disposition": _attachment(f"{proj['name']}_approved_training.zip"),
            "X-Approved-Images": str(sum(split_counts.values())),
            "X-Train-Images": str(split_counts["train"]),
            "X-Val-Images": str(split_counts["val"]),
            "X-Test-Images": str(split_counts["test"]),
        },
        background=BackgroundTask(shutil.rmtree, temp_root, True))


@router.get("/api/projects/{pid}/colab-notebook")
def colab_notebook(pid: int, arch: str | None = None, epochs: int | None = None):
    """대규모 학습용 Colab 노트북 생성 — 로컬 MPS로 감당 안 될 때의 탈출구.

    노트북은 (1) 도구에서 받은 zip 업로드 → (2) GPU 학습 → (3) best.pt 다운로드
    → (4) 도구에 모델 임포트 안내까지 담는다.
    """
    from fastapi.responses import Response

    conn = get_db()
    proj = conn.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    if not proj:
        conn.close()
        raise HTTPException(404, "프로젝트 없음")
    n_approved = conn.execute(
        "SELECT COUNT(*) c FROM images WHERE project_id=? AND status='approved'",
        (pid,)).fetchone()["c"]
    conn.close()
    names = [c["name"] for c in json.loads(proj["ontology"])]
    from server.train_worker import pick_arch

    allowed_arch = {"yolo11n", "yolo11s", "yolo11m"}
    if arch is not None and arch not in allowed_arch:
        raise HTTPException(400, f"arch는 {', '.join(sorted(allowed_arch))} 중 하나여야 합니다")
    readiness = train.training_readiness(pid)
    selected_epochs = epochs if epochs is not None else readiness["expected_epochs"]
    if not 1 <= selected_epochs <= 500:
        raise HTTPException(400, "epochs는 1~500 사이여야 합니다")
    selected_arch = pick_arch(n_approved, arch)
    split_counts = readiness["split_counts"]
    readiness_note = ("전문 평가 가능" if readiness["professional_ready"]
                      else "실험 모델 — 독립 홀드아웃이 충분해질 때까지 자동 적용하지 않음")

    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            f"# {proj['name']} — 클라우드 학습\n\n",
            f"승인 라벨 **{n_approved}장** · 클래스 {', '.join(names)}\n\n",
            f"예상 분할 **{split_counts['train']}/{split_counts['val']}/{split_counts['test']}** "
            f"(train/val/test) · **{readiness_note}**\n\n",
            "1. 런타임 → 런타임 유형 변경 → **T4 GPU**\n",
            "2. 아래 셀 순서대로 실행 (2번째 셀에서 도구의 `승인 학습 데이터.zip` 업로드)\n",
            "3. 마지막 셀에서 `autolabel-model.zip` 다운로드 → 도구의 **Colab 결과 가져오기**에 경로 입력\n\n",
            "이 패키지는 승인 완료 데이터만 포함하며 train/val/test를 분리합니다.\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": ["!nvidia-smi -L\n", "%pip install -q ultralytics"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": ["from google.colab import files\n",
                    "up = files.upload()   # 도구에서 받은 승인 학습 데이터.zip 선택\n",
                    "import zipfile, glob\n",
                    "zipfile.ZipFile(list(up)[0]).extractall('ds')\n",
                    "print(glob.glob('ds/*'))"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": [
            "# data.yaml의 경로를 Colab 기준으로 교정\n",
            "import yaml, pathlib\n",
            "p = pathlib.Path('ds/data.yaml')\n",
            "d = yaml.safe_load(p.read_text())\n",
            "d['path'] = str(pathlib.Path('ds').resolve())\n",
            "p.write_text(yaml.safe_dump(d))\n",
            "print(d)"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": [
            "from ultralytics import YOLO\n",
            f"model = YOLO('{selected_arch}.pt')\n",
            f"model.train(data='ds/data.yaml', epochs={selected_epochs}, imgsz=640, batch=16,\n",
            "            patience=20, device=0, project='out', name='train', workers=2)"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": [
            "import json, shutil\n",
            "best_path = pathlib.Path(model.trainer.best)  # Ultralytics 버전별 저장 루트에 안전\n",
            "m = YOLO(str(best_path))\n",
            "val_res = m.val(data='ds/data.yaml', split='val', device=0, workers=2)\n",
            "test_images = list(pathlib.Path('ds/images/test').glob('*'))\n",
            "test_res = m.val(data='ds/data.yaml', split='test', device=0, workers=2) if test_images else None\n",
            "metrics = {'val_map50': float(val_res.box.map50), "
            "'val_map50_95': float(val_res.box.map), "
            "'test_map50': float(test_res.box.map50) if test_res else None, "
            "'test_map50_95': float(test_res.box.map) if test_res else None}\n",
            "class_metrics = None\n",
            "if test_res:\n",
            "    class_metrics = {}\n",
            "    for idx, map50, map50_95, instances in zip(test_res.box.ap_class_index, "
            "test_res.box.ap50, test_res.box.ap, test_res.nt_per_class):\n",
            "        class_metrics[m.names[int(idx)]] = {'test_map50': float(map50), "
            "'test_map50_95': float(map50_95), 'test_instances': int(instances)}\n",
            f"manifest = {{'schema_version': {MODEL_BUNDLE_SCHEMA}, "
            f"'classes': {json.dumps(names, ensure_ascii=False)}, "
            f"'architecture': '{selected_arch}', 'approved_images': {n_approved}, "
            f"'split_counts': {json.dumps(split_counts)}, 'epochs_requested': {selected_epochs}, "
            "'metrics': metrics, 'class_metrics': class_metrics}\n",
            "bundle = pathlib.Path('autolabel-model')\n",
            "if bundle.exists(): shutil.rmtree(bundle)\n",
            "bundle.mkdir()\n",
            "shutil.copy2(best_path, bundle / 'best.pt')\n",
            "(bundle / 'autolabel-model.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))\n",
            "shutil.make_archive('autolabel-model', 'zip', root_dir=bundle)\n",
            "print('AUTOLABEL_RESULT', json.dumps(manifest, ensure_ascii=False))\n",
            "print('BUNDLE_READY', pathlib.Path('autolabel-model.zip').resolve())"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": [
            "from google.colab import files\n",
            "files.download('autolabel-model.zip')"]},
        {"cell_type": "markdown", "metadata": {}, "source": [
            "## 도구로 되돌리기\n\n",
            "받은 `autolabel-model.zip` 경로를 오토라벨 도구의 **Colab 결과 가져오기**에 입력하세요. ",
            "도구가 클래스·분할·성능을 검증해 먼저 후보로 등록하고, 통과한 모델만 별도 적용합니다.\n"]},
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU",
          "colab": {"provenance": []},
          "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 0}
    return Response(
        content=json.dumps(nb, ensure_ascii=False, indent=1),
        media_type="application/x-ipynb+json",
        headers={"Content-Disposition":
                 _attachment(f"{proj['name']}_colab_train.ipynb")})
